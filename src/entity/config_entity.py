from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataIngestionConfig:
    artifact_directory: Path # Root directory where Data Ingestion artifacts will be stored.
    dataset_directory: Path  # Dataset root directory. 
    deepfake_directory: Path # Deepfake video directory.
    original_directory: Path # Original video directory.
    dataset_summary_file_path: Path # Dataset summary JSON file path.
    
# Data Ingestion Config
@dataclass(frozen=True)
class DataIngestionConfig:
    artifact_directory: Path
    dataset_directory: Path
    deepfake_directory: Path
    original_directory: Path
    dataset_summary_file_path: Path

# Video Validation Config
@dataclass(frozen=True)
class VideoValidationConfig:
    artifact_directory: Path             # Root directory for Video Validation artifacts.
    validated_dataset_directory: Path    # Directory containing validated videos.
    validated_deepfake_directory: Path   # Valid deepfake video directory.
    validated_original_directory: Path   # Valid original video directory.
    validation_report_file_path: Path    # Validation report file path.
    minimum_frame_count: int             # Minimum number of frames required in a video.
    minimum_fps: int                     # Minimum FPS required in a video.
    remove_corrupted_video: bool         # Whether to remove corrupted videos.
    
