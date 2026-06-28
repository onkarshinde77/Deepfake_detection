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

# ============================================================================
# TRANSFORMER ARCHITECTURE CONSTANTS
# ============================================================================

# Feature Extraction
BACKBONE_MODEL_NAME = "efficientnet_b4"
BACKBONE_OUTPUT_FEATURES = 1792  # EfficientNet-B4 output dimension

# Transformer Architecture
TRANSFORMER_EMBEDDING_DIM = 1792           # Embedding dimension (from EfficientNet-B4)
TRANSFORMER_NUM_HEADS = 8                  # Number of attention heads
TRANSFORMER_NUM_LAYERS = 6                 # Number of transformer encoder layers
TRANSFORMER_EXPANSION_FACTOR = 4           # FFN expansion factor
TRANSFORMER_DROPOUT = 0.1                  # Dropout probability
TRANSFORMER_MAX_SEQ_LENGTH = 5000          # Maximum sequence length for positional encoding

# Sequence Configuration
SEQUENCE_LENGTH = 32                       # Number of frames per video
BATCH_SIZE = 8                             # Training batch size

# Image Input
IMAGE_SIZE = 224                           # Input image size (resized)
IMAGE_CHANNELS = 3                         # RGB channels
FACE_IMAGE_HEIGHT = 380                    # Face image height
FACE_IMAGE_WIDTH = 380                     # Face image width

# Classifier Head Architecture
CLASSIFIER_HIDDEN_DIM_1 = 512              # First hidden layer dimension
CLASSIFIER_HIDDEN_DIM_2 = 128              # Second hidden layer dimension
CLASSIFIER_OUTPUT_DIM = 1                  # Output dimension (binary classification)
NUMBER_OF_CLASSES = 2                      # Number of classes (deepfake vs original)

# Positional Encoding
PE_BASE_VALUE = 10000.0                    # Base value for positional encoding (used in sin/cos calculation)