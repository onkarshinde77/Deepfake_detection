from pathlib import Path


# Root directory of the project.
ROOT_DIR = Path(__file__).resolve().parent.parent

# Configuration directory.
CONFIG_DIR = ROOT_DIR / "config"

# Configuration file path.
CONFIG_FILE_PATH = CONFIG_DIR / "schema.yaml"

# Artifact root directory name.
ARTIFACTS_DIR_NAME = "artifacts"

# Dataset class names.
DEEPFAKE_CLASS_NAME = "deepfake"
ORIGINAL_CLASS_NAME = "original"

# Supported video extensions.
SUPPORTED_VIDEO_EXTENSIONS = [
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".mpeg",
    ".mpg",
    ".wmv",
    ".flv",
    ".webm"
]

# Dataset split names.
TRAIN_DIRECTORY_NAME = "train"
VALIDATION_DIRECTORY_NAME = "validation"
TEST_DIRECTORY_NAME = "test"

# Metadata file names.
DATASET_SUMMARY_FILE_NAME = "dataset_summary.json"