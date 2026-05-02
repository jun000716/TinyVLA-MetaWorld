
##################### Setting of training data #####################################

# DATA_DIR = '/path/to/your/data_dir'

# ── Meta-World MT50 data root (set to wherever collect_metaworld_data.py writes) ──
MW_DATA_DIR = '/home/jun/TinyVLA/data/metaworld'

def _mw_cfg(task_name: str):
    """Return a TASK_CONFIGS entry for a single Meta-World task."""
    return {
        'dataset_dir': [f'{MW_DATA_DIR}/{task_name}'],
        'episode_len': 250,       # 500 env-steps / action_repeat(2) = 250 frames per episode
        'camera_names': ['top'],  # single camera rendered from corner2 (patched to [0.75,0.075,0.7])
    }

# ── All 50 MT50 tasks grouped by difficulty ─────────────────────────────────────
_MW_EASY = [
    'button-press-v3', 'button-press-topdown-v3', 'button-press-topdown-wall-v3',
    'button-press-wall-v3', 'coffee-button-v3', 'dial-turn-v3', 'door-close-v3',
    'door-lock-v3', 'door-open-v3', 'door-unlock-v3', 'drawer-close-v3',
    'drawer-open-v3', 'faucet-close-v3', 'faucet-open-v3', 'handle-press-v3',
    'handle-press-side-v3', 'handle-pull-v3', 'handle-pull-side-v3', 'lever-pull-v3',
    'plate-slide-v3', 'plate-slide-back-v3', 'plate-slide-back-side-v3',
    'plate-slide-side-v3', 'reach-v3', 'reach-wall-v3',
    'window-close-v3', 'window-open-v3', 'peg-unplug-side-v3',
]
_MW_MEDIUM = [
    'basketball-v3', 'bin-picking-v3', 'box-close-v3', 'coffee-pull-v3',
    'coffee-push-v3', 'hammer-v3', 'peg-insert-side-v3', 'push-wall-v3',
    'soccer-v3', 'sweep-v3', 'sweep-into-v3',
]
_MW_HARD = [
    'assembly-v3', 'hand-insert-v3', 'pick-out-of-hole-v3',
    'pick-place-v3', 'push-v3', 'push-back-v3',
]
_MW_VERY_HARD = [
    'shelf-place-v3', 'disassemble-v3', 'stick-pull-v3',
    'stick-push-v3', 'pick-place-wall-v3',
]
_MW_ALL = _MW_EASY + _MW_MEDIUM + _MW_HARD + _MW_VERY_HARD

TASK_CONFIGS = {
    # ── original real-robot example (kept for reference) ──────────────────────
    'example_task_config': {
        'dataset_dir': [
            "/media/rl/HDD/data/data/act/new_view/8_29_tennis",
        ],
        'episode_len': 1000,
        'camera_names': ['left', 'right', 'wrist'],
    },

    # ── Meta-World MT50 individual tasks ──────────────────────────────────────
    **{name: _mw_cfg(name) for name in _MW_ALL},

    # ── Meta-World grouped configs (train on all tasks of a difficulty at once) ─
    'metaworld_easy': {
        'dataset_dir': [f'{MW_DATA_DIR}/{t}' for t in _MW_EASY],
        'episode_len': 250,
        'camera_names': ['top'],
    },
    'metaworld_medium': {
        'dataset_dir': [f'{MW_DATA_DIR}/{t}' for t in _MW_MEDIUM],
        'episode_len': 250,
        'camera_names': ['top'],
    },
    'metaworld_hard': {
        'dataset_dir': [f'{MW_DATA_DIR}/{t}' for t in _MW_HARD],
        'episode_len': 250,
        'camera_names': ['top'],
    },
    'metaworld_very_hard': {
        'dataset_dir': [f'{MW_DATA_DIR}/{t}' for t in _MW_VERY_HARD],
        'episode_len': 250,
        'camera_names': ['top'],
    },
    'metaworld_mt50': {
        'dataset_dir': [f'{MW_DATA_DIR}/{t}' for t in _MW_ALL],
        'episode_len': 250,
        'camera_names': ['top'],
    },
}
####################################################################################

#!!!!!!!!!!!!!!!!!!!!!!Followings are copied from aloha which are not used!!!!!!!!!!!!!!!!!!!!!!
### ALOHA fixed constants
DT = 0.02

FPS = 50

JOINT_NAMES = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
START_ARM_POSE = [0, -0.96, 1.16, 0, -0.3, 0, 0.02239, -0.02239,  0, -0.96, 1.16, 0, -0.3, 0, 0.02239, -0.02239]

# Left finger position limits (qpos[7]), right_finger = -1 * left_finger
MASTER_GRIPPER_POSITION_OPEN = 0.02417
MASTER_GRIPPER_POSITION_CLOSE = 0.01244
PUPPET_GRIPPER_POSITION_OPEN = 0.05800
PUPPET_GRIPPER_POSITION_CLOSE = 0.01844

# Gripper joint limits (qpos[6])
MASTER_GRIPPER_JOINT_OPEN = 0.3083
MASTER_GRIPPER_JOINT_CLOSE = -0.6842
PUPPET_GRIPPER_JOINT_OPEN = 1.4910
PUPPET_GRIPPER_JOINT_CLOSE = -0.6213

############################ Helper functions ############################

MASTER_GRIPPER_POSITION_NORMALIZE_FN = lambda x: (x - MASTER_GRIPPER_POSITION_CLOSE) / (MASTER_GRIPPER_POSITION_OPEN - MASTER_GRIPPER_POSITION_CLOSE)
PUPPET_GRIPPER_POSITION_NORMALIZE_FN = lambda x: (x - PUPPET_GRIPPER_POSITION_CLOSE) / (PUPPET_GRIPPER_POSITION_OPEN - PUPPET_GRIPPER_POSITION_CLOSE)
MASTER_GRIPPER_POSITION_UNNORMALIZE_FN = lambda x: x * (MASTER_GRIPPER_POSITION_OPEN - MASTER_GRIPPER_POSITION_CLOSE) + MASTER_GRIPPER_POSITION_CLOSE
PUPPET_GRIPPER_POSITION_UNNORMALIZE_FN = lambda x: x * (PUPPET_GRIPPER_POSITION_OPEN - PUPPET_GRIPPER_POSITION_CLOSE) + PUPPET_GRIPPER_POSITION_CLOSE
MASTER2PUPPET_POSITION_FN = lambda x: PUPPET_GRIPPER_POSITION_UNNORMALIZE_FN(MASTER_GRIPPER_POSITION_NORMALIZE_FN(x))

MASTER_GRIPPER_JOINT_NORMALIZE_FN = lambda x: (x - MASTER_GRIPPER_JOINT_CLOSE) / (MASTER_GRIPPER_JOINT_OPEN - MASTER_GRIPPER_JOINT_CLOSE)
PUPPET_GRIPPER_JOINT_NORMALIZE_FN = lambda x: (x - PUPPET_GRIPPER_JOINT_CLOSE) / (PUPPET_GRIPPER_JOINT_OPEN - PUPPET_GRIPPER_JOINT_CLOSE)
MASTER_GRIPPER_JOINT_UNNORMALIZE_FN = lambda x: x * (MASTER_GRIPPER_JOINT_OPEN - MASTER_GRIPPER_JOINT_CLOSE) + MASTER_GRIPPER_JOINT_CLOSE
PUPPET_GRIPPER_JOINT_UNNORMALIZE_FN = lambda x: x * (PUPPET_GRIPPER_JOINT_OPEN - PUPPET_GRIPPER_JOINT_CLOSE) + PUPPET_GRIPPER_JOINT_CLOSE
MASTER2PUPPET_JOINT_FN = lambda x: PUPPET_GRIPPER_JOINT_UNNORMALIZE_FN(MASTER_GRIPPER_JOINT_NORMALIZE_FN(x))

MASTER_GRIPPER_VELOCITY_NORMALIZE_FN = lambda x: x / (MASTER_GRIPPER_POSITION_OPEN - MASTER_GRIPPER_POSITION_CLOSE)
PUPPET_GRIPPER_VELOCITY_NORMALIZE_FN = lambda x: x / (PUPPET_GRIPPER_POSITION_OPEN - PUPPET_GRIPPER_POSITION_CLOSE)

MASTER_POS2JOINT = lambda x: MASTER_GRIPPER_POSITION_NORMALIZE_FN(x) * (MASTER_GRIPPER_JOINT_OPEN - MASTER_GRIPPER_JOINT_CLOSE) + MASTER_GRIPPER_JOINT_CLOSE
MASTER_JOINT2POS = lambda x: MASTER_GRIPPER_POSITION_UNNORMALIZE_FN((x - MASTER_GRIPPER_JOINT_CLOSE) / (MASTER_GRIPPER_JOINT_OPEN - MASTER_GRIPPER_JOINT_CLOSE))
PUPPET_POS2JOINT = lambda x: PUPPET_GRIPPER_POSITION_NORMALIZE_FN(x) * (PUPPET_GRIPPER_JOINT_OPEN - PUPPET_GRIPPER_JOINT_CLOSE) + PUPPET_GRIPPER_JOINT_CLOSE
PUPPET_JOINT2POS = lambda x: PUPPET_GRIPPER_POSITION_UNNORMALIZE_FN((x - PUPPET_GRIPPER_JOINT_CLOSE) / (PUPPET_GRIPPER_JOINT_OPEN - PUPPET_GRIPPER_JOINT_CLOSE))

MASTER_GRIPPER_JOINT_MID = (MASTER_GRIPPER_JOINT_OPEN + MASTER_GRIPPER_JOINT_CLOSE)/2
