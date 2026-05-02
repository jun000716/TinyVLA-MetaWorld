"""
Evaluation script for TinyVLA on Meta-World MT50.

Loads a trained checkpoint, rolls it out in live Meta-World simulation,
and reports per-task and per-difficulty success rates.

Usage:
    python eval_metaworld.py \
        --model_path  ./output/tinyvla_metaworld_mt50_llava_pythia_lora/checkpoint-10000 \
        --model_base  /home/jun/TinyVLA/pretrained/Llava-Pythia-1.3B \
        --stats_dir   ./output/tinyvla_metaworld_mt50_llava_pythia_lora \
        --num_rollouts 10 \
        --difficulty all
"""

import os, sys, argparse, pickle
import numpy as np
import torch
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))

from llava_pythia.conversation import conv_templates
from llava_pythia.model.builder import load_pretrained_model
from llava_pythia.mm_utils import tokenizer_image_token, get_model_name_from_path
from llava_pythia.constants import (IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN,
                                    DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN)
from llava_pythia.model.language_model.pythia.llava_pythia import LlavaPythiaConfig

import metaworld
import metaworld.policies as policies   # scripted policies NOT used for eval; only env setup

from collect_metaworld_data import (DIFFICULTY, TASK_DESCRIPTIONS,
                                    apply_camera_patch, make_env)

# ──────────────────────────────────────────────────────────────────────────────
DIFFICULTY_ORDER = ['easy', 'medium', 'hard', 'very_hard']
ACTION_REPEAT    = 2
MAX_STEPS        = 500   # env steps per rollout


# ──────────────────────────────────────────────────────────────────────────────
class MetaWorldPolicy:
    """Wraps a trained TinyVLA checkpoint for Meta-World rollouts."""

    def __init__(self, model_path: str, model_base: str, enable_lora: bool,
                 stats_path: str, action_head: str = 'droid_diffusion'):
        self.action_head = action_head
        model_name = get_model_name_from_path(model_path)
        base        = model_base if enable_lora else None

        self.tokenizer, self.model, self.image_processor, _ = \
            load_pretrained_model(model_path, base, model_name, False, False)

        self.config = LlavaPythiaConfig.from_pretrained(
            '/'.join(model_path.split('/')[:-1]), trust_remote_code=True)

        with open(stats_path, 'rb') as f:
            stats = pickle.load(f)
        self.stats = stats

        # action denormalization
        if action_head == 'droid_diffusion':
            self._post = lambda a: ((a + 1) / 2) * \
                (stats['action_max'] - stats['action_min']) + stats['action_min']
        else:  # act
            self._post = lambda a: a * stats['action_std'] + stats['action_mean']

        self.model.eval()
        self.chunk_size = self.config.chunk_size

    # ── image utilities ───────────────────────────────────────────────────────
    def _expand2square(self, imgs):
        """Pad image batch to square using image_mean background."""
        bg = tuple(float(x) for x in self.image_processor.image_mean)
        B, C, H, W = imgs.shape
        M = max(H, W)
        out = np.full((B, M, M, C), bg, dtype=np.float32)
        if H == W:
            out = imgs.permute(0, 2, 3, 1).cpu().numpy()
        elif H > W:
            off = (M - W) // 2
            out[:, :H, off:off+W] = imgs.permute(0, 2, 3, 1).cpu().numpy()
        else:
            off = (M - H) // 2
            out[:, off:off+H, :W] = imgs.permute(0, 2, 3, 1).cpu().numpy()
        return torch.tensor(out, dtype=imgs.dtype, device=imgs.device)

    def _preprocess_image(self, frame_uint8: np.ndarray):
        """frame_uint8: (H, W, 3) uint8 → image tensor ready for the model."""
        img = torch.from_numpy(frame_uint8 / 255.0).float()   # (H, W, 3)
        img = img.permute(2, 0, 1).unsqueeze(0)               # (1, C, H, W)
        img = self._expand2square(img)
        tensor = self.image_processor.preprocess(
            img, return_tensors='pt',
            do_normalize=True, do_rescale=False, do_center_crop=False
        )['pixel_values']
        return tensor.to(self.model.device, dtype=self.model.dtype)

    # ── batch builder ─────────────────────────────────────────────────────────
    def _build_batch(self, frame: np.ndarray, qpos: np.ndarray, raw_lang: str):
        conv = conv_templates['pythia'].copy()
        inp  = raw_lang
        if self.config.mm_use_im_start_end:
            inp = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + inp
        else:
            inp = DEFAULT_IMAGE_TOKEN + '\n' + inp
        conv.append_message(conv.roles[0], inp)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt() + " <|endoftext|>"

        input_ids = tokenizer_image_token(
            prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
        ).unsqueeze(0).to(self.model.device)

        img_tensor = self._preprocess_image(frame)     # (1, C, 336, 336)
        state      = torch.from_numpy(qpos).float() \
                         .unsqueeze(0).to(self.model.device, dtype=self.model.dtype)

        # normalize state the same way the training dataset did
        state = (state - torch.from_numpy(self.stats['qpos_mean']).to(state)) \
                /  torch.from_numpy(self.stats['qpos_std']).to(state)

        return dict(
            input_ids      = input_ids,
            attention_mask = input_ids.ne(self.tokenizer.pad_token_id),
            images         = img_tensor,
            images_r       = img_tensor,   # single cam → duplicate (same as training)
            states         = state,
        )

    # ── inference ─────────────────────────────────────────────────────────────
    @torch.inference_mode()
    def predict(self, frame: np.ndarray, qpos: np.ndarray, raw_lang: str):
        """Returns action chunk: np.ndarray (chunk_size, action_dim) denormalized."""
        batch  = self._build_batch(frame, qpos, raw_lang)
        chunks = self.model(**batch, eval=True)           # (1, chunk_size, action_dim)
        return self._post(chunks.squeeze(0).cpu().float().numpy())


# ──────────────────────────────────────────────────────────────────────────────
def rollout(env, policy: MetaWorldPolicy, task, raw_lang: str,
            max_steps: int = MAX_STEPS, action_repeat: int = ACTION_REPEAT):
    """
    Run one episode with temporal aggregation (online chunk re-querying).
    Returns True if the task was solved at any point during the episode.
    """
    env.set_task(task)
    apply_camera_patch(env)
    obs, _ = env.reset()
    apply_camera_patch(env)

    chunk_size  = policy.chunk_size
    action_dim  = policy.config.action_dim
    # temporal aggregation buffer: running weighted average of overlapping chunks
    all_time_actions = np.zeros((max_steps, max_steps + chunk_size, action_dim), dtype=np.float32)

    env_step = 0
    success  = False

    for t in range(max_steps // action_repeat):
        frame = env.render()                              # (H, W, 3) uint8
        qpos  = env.data.qpos[:7].astype(np.float32)

        # query policy every step (temporal aggregation)
        chunk = policy.predict(frame, qpos, raw_lang)    # (chunk_size, action_dim)
        all_time_actions[t, t:t + chunk_size] = chunk

        # weighted average over all past predictions for this timestep
        populated = all_time_actions[:t+1, t]            # (t+1, action_dim)
        k = 0.01
        w = np.exp(-k * np.arange(len(populated))[::-1])
        w /= w.sum()
        action = (populated * w[:, None]).sum(axis=0)    # (action_dim,)
        action = np.clip(action, -1.0, 1.0)

        # apply with action repeat
        for _ in range(action_repeat):
            obs, _r, terminated, truncated, info = env.step(action)
            env_step += 1
            if info.get('success', 0) > 0:
                success = True
            if terminated or truncated or env_step >= max_steps:
                break

        if success or terminated or truncated:
            break

    return success


# ──────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path',   required=True,
                        help='Path to trained checkpoint directory')
    parser.add_argument('--model_base',   required=True,
                        help='Path to base pretrained VLM (for LoRA merge)')
    parser.add_argument('--stats_dir',    required=True,
                        help='Directory containing dataset_stats.pkl (usually same as model output dir)')
    parser.add_argument('--num_rollouts', type=int, default=10,
                        help='Number of rollouts per task')
    parser.add_argument('--difficulty',   default='all',
                        choices=['easy', 'medium', 'hard', 'very_hard', 'all'])
    parser.add_argument('--enable_lora',  action='store_true', default=True)
    parser.add_argument('--seed',         type=int, default=0)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    stats_path = os.path.join(args.stats_dir, 'dataset_stats.pkl')
    assert os.path.isfile(stats_path), f"dataset_stats.pkl not found at {stats_path}"

    print('Loading trained policy...')
    policy = MetaWorldPolicy(
        model_path  = args.model_path,
        model_base  = args.model_base,
        enable_lora = args.enable_lora,
        stats_path  = stats_path,
    )
    print('Policy loaded.\n')

    print('Building MT50 benchmark...')
    mt50 = metaworld.MT50(seed=args.seed)
    task_pool = defaultdict(list)
    for t in mt50.train_tasks:
        task_pool[t.env_name].append(t)

    difficulties = DIFFICULTY_ORDER if args.difficulty == 'all' else [args.difficulty]

    results = {}   # task_name -> success_rate

    for diff in difficulties:
        print(f'\n{"="*60}')
        print(f'  {diff.upper()}')
        print(f'{"="*60}')
        diff_successes = []

        for task_name in DIFFICULTY[diff]:
            if task_name not in mt50.train_classes:
                continue

            raw_lang = TASK_DESCRIPTIONS.get(task_name,
                           task_name.replace('-v3','').replace('-',' '))
            env = make_env(mt50.train_classes[task_name])
            tasks = task_pool[task_name]

            n_success = 0
            for i in range(args.num_rollouts):
                task = tasks[i % len(tasks)]
                ok   = rollout(env, policy, task, raw_lang)
                n_success += int(ok)

            env.close()
            sr = n_success / args.num_rollouts * 100
            results[task_name] = sr
            diff_successes.append(sr)
            print(f'  {task_name:<40s}  {n_success:2d}/{args.num_rollouts}  ({sr:5.1f}%)')

        avg = np.mean(diff_successes) if diff_successes else 0.0
        print(f'  {"─"*55}')
        print(f'  {diff.upper()} average: {avg:.1f}%')

    # ── summary table ──────────────────────────────────────────────────────────
    print('\n' + '='*60)
    print('SUMMARY')
    print('='*60)
    for diff in difficulties:
        task_srs = [results[t] for t in DIFFICULTY[diff] if t in results]
        if task_srs:
            print(f'  {diff:<12s}  avg={np.mean(task_srs):5.1f}%  '
                  f'min={np.min(task_srs):5.1f}%  max={np.max(task_srs):5.1f}%')

    overall = list(results.values())
    if overall:
        print(f'  {"MT50 overall":<12s}  avg={np.mean(overall):5.1f}%')


if __name__ == '__main__':
    main()
