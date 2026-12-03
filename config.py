"""Default configuration for the vehicle-routing DQN benchmark."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
CITY_COUNTS = (10, 20, 50)
SEEDS = (42, 123, 2024)
DATASET_SEED = 2025
TEST_MAPS_PER_SIZE = 100

DEFAULT_EPISODES = 25
REPLAY_CAPACITY = 5_000
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_END = 0.05
TARGET_UPDATE_INTERVAL = 100
LEARNING_STARTS = 64
HIDDEN_SIZE = 64
MAX_EPISODE_STEPS_FACTOR = 3

DATASET_DIR = ROOT_DIR / "results" / "datasets"
MODEL_DIR = ROOT_DIR / "results" / "models"
LOG_DIR = ROOT_DIR / "results" / "logs"
REPORT_DIR = ROOT_DIR / "results" / "report_assets"
