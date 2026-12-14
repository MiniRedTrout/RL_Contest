from pathlib import Path

import numpy as np


class Settings:
    PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

    SEED: int = 42
    N_EPISODES: int = 150_000
    MAX_STEPS: int = 500

    GAMMA: float = 1.0
    ALPHA: float = 0.10
    EPSILON_START: float = 1.0
    EPSILON_END: float = 0.02
    EPSILON_DECAY_EPISODES: int = 100_000

    N_THETA_BINS: int = 15
    N_OMEGA1_BINS: int = 15
    N_OMEGA2_BINS: int = 15
    OMEGA1_LIMIT: float = 4 * np.pi
    OMEGA2_LIMIT: float = 9 * np.pi

    MODEL_PATH: Path = PROJECT_ROOT / "models" / "acrobot_double_q.npz"


settings = Settings()
