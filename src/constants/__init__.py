from pathlib import Path


# PROJECT PATHS
# Root directory of the project.
ROOT_DIR = Path(__file__).resolve().parent.parent

# Configuration directory.
CONFIG_DIR = ROOT_DIR / "config"

# Configuration file path.
CONFIG_FILE_PATH = CONFIG_DIR / "schema.yaml"

# Root artifact directory name.
ARTIFACTS_DIR_NAME = "artifacts"

# DATASET CONSTANTS
# Dataset class names.
DEEPFAKE_CLASS_NAME = "deepfake"
ORIGINAL_CLASS_NAME = "original"

# Dataset split directory names.
TRAIN_DIRECTORY_NAME = "train"
VALIDATION_DIRECTORY_NAME = "validation"
TEST_DIRECTORY_NAME = "test"

# Dataset metadata file.
DATASET_SUMMARY_FILE_NAME = "dataset_summary.json"

# SUPPORTED FILE TYPES
SUPPORTED_VIDEO_EXTENSIONS = [
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".mpeg",
    ".mpg",
    ".wmv",
    ".flv",
    ".webm",
]

# MATHEMATICAL CONSTANTS
# Base value used in sinusoidal positional encoding.
PE_BASE_VALUE = 10000.0
