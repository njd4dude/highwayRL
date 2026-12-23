"""Shared settings for the highway-env project. Import this before numpy or torch."""

import os

# One math thread per process. The envs already run in parallel, and extra threads
# only compete with them: this ran PPO 14% faster at 12 envs. It must be set before
# numpy and torch load, and the env processes inherit it.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

# highway-fast-v0 simulates about 10 times faster than highway-v0 (3 lanes, 20
# cars, 5 physics frames a second instead of 4, 50 and 15), so experiments take
# minutes. Its scores don't compare with highway-v0's. Runs before 2026-12-10
# used highway-v0; each run.txt names its env, and evaluate.py uses that one.
ENV_ID = "highway-fast-v0"
SIMULATION_FREQUENCY = {"highway-v0": 15, "highway-fast-v0": 5}  # env defaults
EPISODE_SECONDS = 40  # highway-v0's "duration" (fast defaults to 30); shorter episodes crashed

# Reward changes from highway-env's defaults. By default, normalizing pays about
# 0.7 a step just for staying alive, so always braking scored as well as any
# trained model. Without it, surviving earns little and only speed pays, so
# crashes cost more to stop the agent getting reckless. Rewards from runs under
# different settings don't compare, so evaluate.py uses each run's own by default.
ENV_CONFIG = dict(
    duration=EPISODE_SECONDS,
    normalize_reward=False,
    collision_reward=-5,
)


def observation_with_x_range(metres: float) -> dict:
    """Scale car distances by `metres` rather than the default 200, so close gaps read larger.

    Cars farther than this read as exactly that far. highway-env replaces its whole
    default `features_range`, so the other three repeat their values for 4 lanes.
    """
    return dict(
        type="Kinematics",
        features_range=dict(x=[-metres, metres], y=[-16, 16], vx=[-80, 80], vy=[-80, 80]),
    )


# --- DQN (train.py) ---
# highway-env's documented DQN settings. A slower variant (learning_rate 1e-4,
# buffer_size 50,000, target_update_interval 1,000) crashed far more: 51%
# against 20% at 40k steps. gamma is low because only the next
# few seconds of traffic matter. gradient_steps=-1 keeps one update per
# transition with parallel envs, as the single-env recipe does.
TIMESTEPS = 40_000
N_ENVS = 12  # the simulator is slow, at about 6 steps a second per env
DQN_KWARGS = dict(
    policy="MlpPolicy",
    policy_kwargs=dict(net_arch=[256, 256]),
    learning_rate=5e-4,
    buffer_size=15_000,
    learning_starts=200,
    batch_size=32,
    gamma=0.8,
    train_freq=1,
    gradient_steps=-1,
    target_update_interval=50,
)

# --- PPO (train.py --algo ppo) ---
# highway-env's documented PPO settings, except for n_steps: that's per env,
# so with 12 envs, 64 keeps the recipe's 768 steps between updates.
PPO_TIMESTEPS = 200_000
PPO_KWARGS = dict(
    policy="MlpPolicy",
    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
    n_steps=64,
    batch_size=64,
    n_epochs=10,
    learning_rate=5e-4,
    gamma=0.8,
)

# --- Decisions per second ---
def decisions_per_second() -> int:
    """How often the model chooses an action, under the current ENV_CONFIG."""
    return ENV_CONFIG.get("policy_frequency", 1)


def precrash_lead() -> int:
    """Decisions between a pre-crash start and its crash, PRECRASH_LEAD seconds at any rate."""
    return PRECRASH_LEAD * decisions_per_second()


def max_episode_steps() -> int:
    return EPISODE_SECONDS * decisions_per_second()


def decision_rate_config(decisions: int) -> dict:
    """Settings for `decisions` a second, keeping each decision's simulated time exact.

    highway-env runs simulation_frequency // policy_frequency frames a decision, so
    15 frames a second at 2 decisions would drop a frame from each, and the 40 s
    episode would only simulate 37 s. 16 fits exactly. The env's own rate is the base.
    """
    frames_per_decision = -(-SIMULATION_FREQUENCY[ENV_ID] // decisions)
    return dict(policy_frequency=decisions, simulation_frequency=frames_per_decision * decisions)


# --- Evaluation ---
EVAL_EPISODES = 48  # final score, also used by evaluate.py
# Scores replay the same starting traffic every time, so models are compared on
# the same roads. Mid-training evals use a different set, so the layouts that
# pick best_model.zip aren't the ones it's then scored on.
EVAL_SEED = 0
TRAIN_EVAL_SEED = 100_000
# Hard layouts for training (train.py --hard-layouts) are found on their own
# seeds, so training never sees the layouts it's scored on. Crashes in the first
# few steps are left out: the car starts too close to another to do anything.
HARD_SEARCH_SEED = 1_000_000
HARD_MIN_STEPS = 5
HARD_FRACTION = 0.3  # share of training episodes that start from a hard layout
# Pre-crash starts (evaluate.py --save-precrash, train.py --precrash) begin an
# episode PRECRASH_LEAD seconds before a crash the model made, by replaying its
# own actions up to there. A share is held out to test on, never trained on.
# Their videos start PRECRASH_CONTEXT decisions earlier, to show the lead-up.
PRECRASH_LEAD = 5  # seconds: 5 decisions at 1 a second, 10 at 2 (precrash_lead())
PRECRASH_HELDOUT = 0.2
PRECRASH_SPLIT_SEED = 0
PRECRASH_CONTEXT = 3
# Mid-training evals pick best_model.zip. 24 episodes misjudged checkpoints by 15
# to 20 points of crash rate, and 48 still picked badly (a 24% checkpoint once),
# so since 2026-12-14 they use 204 (17 per env, the 200-layout score's size) a
# quarter as often, for about the same eval time.
TRAIN_EVAL_EPISODES = 204
TRAIN_EVAL_STEPS = 20_000

# --- Saving ---
# Each run writes runs/<env>/<reward group>/<timestamp>_<algo>_<name>/ with
# best_model.zip (top mid-training eval), model.zip (the last step), run.txt,
# TensorBoard logs under tb/, and later eval.txt and videos/. runs/ is gitignored,
# so docs/RUN_LOG.md keeps the tracked record of what each run tested, and
# docs/EXPERIMENTS.md summarizes it.
RUNS_FOLDER = "runs"
ENV_FOLDERS = {"highway-v0": "highway_v0", "highway-fast-v0": "fast_highway"}  # under runs/
RUN_LOG_FILE = "docs/RUN_LOG.md"
EXPERIMENTS_SUMMARY_FILE = "docs/EXPERIMENTS.md"
EXPERIMENTS_ARCHIVE_FILE = "docs/EXPERIMENTS_highway_v0.md"  # highway-v0 runs, frozen
CHECKPOINT_STEPS = 20_000  # in step with the mid-training evals


def reward_group(env_config: dict) -> str:
    """Folder for runs whose rewards compare, under runs/: the env, then the reward.

    Each env has its own folder (ENV_FOLDERS), since highway-fast-v0's scores don't
    compare with highway-v0's. Inside it, reward curves only compare between runs
    with the same reward and decisions a second, so those set the group:
    norm_ if the reward is normalized (left out when it isn't, as in current runs),
    the crash penalty, then each other change. {} is
    norm_crash1, and no normalizing with a -2 crash is crash2. The observation doesn't change the reward, so it's left out.
    """
    parts = ["norm"] if env_config.get("normalize_reward", True) else []
    parts.append(f"crash{abs(env_config.get('collision_reward', -1)):g}")
    if env_config.get("high_speed_reward", 0.4) != 0.4:
        parts.append(f"speed{env_config['high_speed_reward']:g}")
    if env_config.get("right_lane_reward", 0.1) != 0.1:
        parts.append(f"right{env_config['right_lane_reward']:g}")
    if env_config.get("policy_frequency", 1) != 1:
        parts.append(f"{env_config['policy_frequency']}hz")
    return f"{ENV_FOLDERS[ENV_ID]}/{'_'.join(parts)}"


# What differs per algorithm. PPO takes far more steps, so it evals less often.
ALGORITHMS = {
    "dqn": dict(
        kwargs=DQN_KWARGS,
        timesteps=TIMESTEPS,
        eval_steps=TRAIN_EVAL_STEPS,
        checkpoint_steps=CHECKPOINT_STEPS,
        log_interval=100,  # episodes
    ),
    "ppo": dict(
        kwargs=PPO_KWARGS,
        timesteps=PPO_TIMESTEPS,
        eval_steps=10_000,
        checkpoint_steps=25_000,
        log_interval=10,  # updates
    ),
}

# --- Video recording ---
# Which scored episodes get videos, unless --record says otherwise: "some" is
# every crash plus the first few finished episodes, to see its usual driving on
# the same layouts each time. The others are "crashes", "all" and "none".
RECORD = "some"
RECORD_FINISHED = 3
WATCH_EPISODES = 3  # record_video.py --watch
VIDEO_END_HOLD_FRAMES = 30  # 2 seconds on the last frame, to read how it ended
