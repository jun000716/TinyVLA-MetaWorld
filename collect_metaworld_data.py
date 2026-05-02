"""
Data collection for TinyVLA using Meta-World MT50 scripted policies.

HDF5 schema per episode:
  root/
    action          (T, 4)          [dx, dy, dz, gripper] in [-1, 1]
    language_raw    (1,)            task instruction string
    observations/
      images/
        top         (T, 480, 480, 3) RGB from corner2 camera (patched to [0.75, 0.075, 0.7])
      qpos          (T, 7)          Sawyer arm joint positions
      qvel          (T, 7)          Sawyer arm joint velocities

action_dim=4, state_dim=7 (matches HuggingFace TinyVLA-droid_diffusion_metaworld config)
action_repeat=2: each policy action is applied twice to the env; one frame recorded per policy step.

Step budgets from paper:
  easy      500 K env-steps across 28 tasks  =>  ~36 demos / task
  medium      1 M env-steps across 10 tasks  => ~200 demos / task
  hard        2 M env-steps across  6 tasks  => ~667 demos / task
  very_hard   3 M env-steps across  5 tasks  => 1200 demos / task

Usage:
  python collect_metaworld_data.py --output_dir /path/to/data [--difficulty easy]
"""

import os
import argparse
import numpy as np
import h5py
import metaworld
import metaworld.policies as policies
from collections import defaultdict

# ──────────────────────────── difficulty grouping ────────────────────────────
DIFFICULTY = {
    'easy': [
        'button-press-v3', 'button-press-topdown-v3', 'button-press-topdown-wall-v3',
        'button-press-wall-v3', 'coffee-button-v3', 'dial-turn-v3', 'door-close-v3',
        'door-lock-v3', 'door-open-v3', 'door-unlock-v3', 'drawer-close-v3',
        'drawer-open-v3', 'faucet-close-v3', 'faucet-open-v3', 'handle-press-v3',
        'handle-press-side-v3', 'handle-pull-v3', 'handle-pull-side-v3', 'lever-pull-v3',
        'plate-slide-v3', 'plate-slide-back-v3', 'plate-slide-back-side-v3',
        'plate-slide-side-v3', 'reach-v3', 'reach-wall-v3',
        'window-close-v3', 'window-open-v3', 'peg-unplug-side-v3',
    ],
    'medium': [
        'basketball-v3', 'bin-picking-v3', 'box-close-v3', 'coffee-pull-v3',
        'coffee-push-v3', 'hammer-v3', 'peg-insert-side-v3', 'push-wall-v3',
        'soccer-v3', 'sweep-v3', 'sweep-into-v3',
    ],
    'hard': [
        'assembly-v3', 'hand-insert-v3', 'pick-out-of-hole-v3',
        'pick-place-v3', 'push-v3', 'push-back-v3',
    ],
    'very_hard': [
        'shelf-place-v3', 'disassemble-v3', 'stick-pull-v3',
        'stick-push-v3', 'pick-place-wall-v3',
    ],
}

# env-step budgets (from paper), used to compute target demos per task
STEP_BUDGET = {
    'easy':      500_000,
    'medium':  1_000_000,
    'hard':    2_000_000,
    'very_hard': 3_000_000,
}

MAX_EPISODE_STEPS = 500   # Meta-World max_path_length
ACTION_REPEAT     = 2     # each policy action applied twice to env

# ──────────────────────────── language instructions ──────────────────────────
TASK_DESCRIPTIONS = {
    'button-press-v3':               'press the button',
    'button-press-topdown-v3':       'press the button from above',
    'button-press-topdown-wall-v3':  'press the button from above past the wall',
    'button-press-wall-v3':          'press the button past the wall',
    'coffee-button-v3':              'press the coffee machine button',
    'dial-turn-v3':                  'turn the dial',
    'door-close-v3':                 'close the door',
    'door-lock-v3':                  'lock the door',
    'door-open-v3':                  'open the door',
    'door-unlock-v3':                'unlock the door',
    'drawer-close-v3':               'close the drawer',
    'drawer-open-v3':                'open the drawer',
    'faucet-close-v3':               'close the faucet',
    'faucet-open-v3':                'open the faucet',
    'handle-press-v3':               'press the handle down',
    'handle-press-side-v3':          'press the handle from the side',
    'handle-pull-v3':                'pull the handle',
    'handle-pull-side-v3':           'pull the handle from the side',
    'lever-pull-v3':                 'pull the lever',
    'plate-slide-v3':                'slide the plate forward',
    'plate-slide-back-v3':           'slide the plate backward',
    'plate-slide-back-side-v3':      'slide the plate backward to the side',
    'plate-slide-side-v3':           'slide the plate to the side',
    'reach-v3':                      'reach the target position',
    'reach-wall-v3':                 'reach the target position past the wall',
    'window-close-v3':               'close the window',
    'window-open-v3':                'open the window',
    'peg-unplug-side-v3':            'unplug the peg from the side',
    'basketball-v3':                 'put the basketball into the hoop',
    'bin-picking-v3':                'pick the object from the bin and place it at the goal',
    'box-close-v3':                  'close the box lid',
    'coffee-pull-v3':                'pull the coffee mug toward you',
    'coffee-push-v3':                'push the coffee mug away',
    'hammer-v3':                     'hammer the nail into the board',
    'peg-insert-side-v3':            'insert the peg into the hole from the side',
    'push-wall-v3':                  'push the object to the goal past the wall',
    'soccer-v3':                     'push the soccer ball into the goal',
    'sweep-v3':                      'sweep the object to the target',
    'sweep-into-v3':                 'sweep the object into the hole',
    'assembly-v3':                   'assemble the nut onto the peg',
    'hand-insert-v3':                'pick up the object and insert it',
    'pick-out-of-hole-v3':           'pick the object out of the hole',
    'pick-place-v3':                 'pick up the object and place it at the goal',
    'push-v3':                       'push the object to the goal',
    'push-back-v3':                  'push the object backward to the goal',
    'shelf-place-v3':                'place the object on the shelf',
    'disassemble-v3':                'disassemble the nut from the peg',
    'stick-pull-v3':                 'pull the object using the stick',
    'stick-push-v3':                 'push the object to the goal using the stick',
    'pick-place-wall-v3':            'pick up the object and place it at the goal past the wall',
}

# special-case policy name mapping (task base name -> CamelCase segment)
_POLICY_OVERRIDES = {
    'peg-insert-side': 'PegInsertionSide',
}


def get_policy_class(task_name: str):
    """Return the scripted policy class for a Meta-World task name (e.g. 'reach-v3')."""
    base = task_name.replace('-v3', '')
    if base in _POLICY_OVERRIDES:
        cls_name = f'Sawyer{_POLICY_OVERRIDES[base]}V3Policy'
    else:
        cls_name = 'Sawyer' + ''.join(w.capitalize() for w in base.split('-')) + 'V3Policy'
    return getattr(policies, cls_name)


def make_env(env_cls, camera_name: str = 'corner2'):
    """Create a Meta-World env with rgb_array rendering from the specified camera."""
    try:
        env = env_cls(render_mode='rgb_array', camera_name=camera_name)
    except TypeError:
        # Older API: set camera after construction
        env = env_cls(render_mode='rgb_array')
    return env


def apply_camera_patch(env):
    """Apply paper's camera position patch to corner2 (cam index 2)."""
    env.model.cam_pos[2][:] = [0.75, 0.075, 0.7]


def collect_episode(env, policy, task, max_steps: int = 500, action_repeat: int = 2):
    """
    Run one episode.  Returns (frames, qpos, qvel, actions) on success, else None.
    One frame/action is recorded per *policy* step (every action_repeat env steps).
    """
    env.set_task(task)
    apply_camera_patch(env)
    obs, _ = env.reset()
    apply_camera_patch(env)  # re-apply; some envs re-load model on reset

    frames, qpos_seq, qvel_seq, action_seq = [], [], [], []
    success = False
    env_steps = 0

    while env_steps < max_steps:
        action = np.clip(policy.get_action(obs), -1.0, 1.0).astype(np.float32)

        # record observation *before* stepping
        frame = env.render()
        frames.append(frame.copy())
        qpos_seq.append(env.data.qpos[:7].copy().astype(np.float32))
        qvel_seq.append(env.data.qvel[:7].copy().astype(np.float32))
        action_seq.append(action)

        # apply action action_repeat times
        for _ in range(action_repeat):
            obs, _reward, terminated, truncated, info = env.step(action)
            env_steps += 1
            if info.get('success', 0) > 0:
                success = True
            if terminated or truncated or env_steps >= max_steps:
                break

        if success or terminated or truncated:
            break

    if not success:
        return None

    return (
        np.array(frames,    dtype=np.uint8),
        np.array(qpos_seq,  dtype=np.float32),
        np.array(qvel_seq,  dtype=np.float32),
        np.array(action_seq, dtype=np.float32),
    )


def save_episode(output_dir: str, task_name: str, idx: int,
                 frames, qpos, qvel, actions):
    task_dir = os.path.join(output_dir, task_name)
    os.makedirs(task_dir, exist_ok=True)
    path = os.path.join(task_dir, f'episode_{idx:05d}.hdf5')

    lang = TASK_DESCRIPTIONS.get(task_name, task_name.replace('-v3', '').replace('-', ' '))
    with h5py.File(path, 'w') as f:
        f.attrs['sim'] = True
        f.create_dataset('action', data=actions)                                   # (T, 4)
        f.create_dataset('language_raw', data=np.array([lang.encode('utf-8')]))   # (1,)
        obs = f.create_group('observations')
        imgs = obs.create_group('images')
        imgs.create_dataset('top', data=frames, compression='lzf')               # (T, H, W, 3)
        obs.create_dataset('qpos', data=qpos)                                     # (T, 7)
        obs.create_dataset('qvel', data=qvel)                                     # (T, 7)
    return path


def count_existing(output_dir: str, task_name: str) -> int:
    task_dir = os.path.join(output_dir, task_name)
    if not os.path.isdir(task_dir):
        return 0
    return sum(1 for f in os.listdir(task_dir) if f.endswith('.hdf5'))


def main():
    parser = argparse.ArgumentParser(description='Collect Meta-World MT50 demonstrations for TinyVLA')
    parser.add_argument('--output_dir',  type=str,  required=True,
                        help='Root directory to store collected HDF5 files')
    parser.add_argument('--difficulty',  type=str,  default='all',
                        choices=['easy', 'medium', 'hard', 'very_hard', 'all'],
                        help='Which difficulty group to collect (default: all)')
    parser.add_argument('--max_attempts_multiplier', type=int, default=20,
                        help='Max rollout attempts = target_demos * this factor')
    parser.add_argument('--seed',        type=int,  default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)

    print('Building MT50 benchmark...')
    mt50 = metaworld.MT50(seed=args.seed)

    # group tasks by name for easy lookup
    task_pool = defaultdict(list)
    for t in mt50.train_tasks:
        task_pool[t.env_name].append(t)

    difficulties = (['easy', 'medium', 'hard', 'very_hard']
                    if args.difficulty == 'all' else [args.difficulty])

    for diff in difficulties:
        task_list = DIFFICULTY[diff]
        budget     = STEP_BUDGET[diff]
        n_tasks    = len(task_list)
        # demos per task = (total env steps / tasks) / steps per episode
        target_demos = max(10, int(budget / n_tasks / MAX_EPISODE_STEPS))

        print(f'\n{"="*64}')
        print(f'  {diff.upper()}  |  {n_tasks} tasks  |  target {target_demos} demos/task')
        print(f'{"="*64}')

        for task_name in task_list:
            if task_name not in mt50.train_classes:
                print(f'  [SKIP] {task_name} not found in MT50')
                continue

            already = count_existing(args.output_dir, task_name)
            if already >= target_demos:
                print(f'  {task_name}: {already}/{target_demos} already collected — skip')
                continue

            try:
                policy_cls = get_policy_class(task_name)
                policy     = policy_cls()
            except AttributeError as exc:
                print(f'  [SKIP] no scripted policy for {task_name}: {exc}')
                continue

            env = make_env(mt50.train_classes[task_name])
            apply_camera_patch(env)
            tasks = task_pool[task_name]
            need  = target_demos - already
            max_attempts = need * args.max_attempts_multiplier

            collected = already
            attempts  = 0
            print(f'\n  {task_name}: collecting {need} demo(s)...')

            while collected < target_demos and attempts < max_attempts:
                task = tasks[attempts % len(tasks)]
                result = collect_episode(env, policy, task, MAX_EPISODE_STEPS, ACTION_REPEAT)
                attempts += 1

                if result is not None:
                    frames, qpos, qvel, actions = result
                    save_episode(args.output_dir, task_name, collected, frames, qpos, qvel, actions)
                    collected += 1
                    if collected % 20 == 0 or collected == target_demos:
                        sr = collected / attempts * 100
                        print(f'    [{collected:4d}/{target_demos}]  attempts={attempts:5d}  '
                              f'success_rate={sr:5.1f}%  ep_len={len(actions)}')

            env.close()
            sr = collected / max(attempts, 1) * 100
            print(f'  Done: {collected}/{target_demos} demos  '
                  f'({attempts} attempts, {sr:.1f}% success rate)')

    print('\nAll collection finished.')


if __name__ == '__main__':
    main()
