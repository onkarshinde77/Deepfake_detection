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
    minimum_width: int                   # Minimum video width required in a video.
    minimum_height: int                  # Minimum video height required in a video.
    remove_corrupted_video: bool         # Whether to remove corrupted videos.
    
@dataclass(frozen=True)
class FrameExtractionConfig:
    artifact_directory: Path            # Root directory for Frame Extraction artifacts.
    extracted_frame_directory: Path     # Root directory containing extracted frames.
    deepfake_frame_directory: Path      # Directory containing deepfake frames.
    original_frame_directory: Path      # Directory containing original frames.
    frames_per_video: int               # Number of frames to extract from each video.
    image_extension: str                # Extracted frame image extension.
    image_name_prefix: str              # Extracted frame file name prefix.
    frame_sampling_method: str          # Frame sampling strategy.
    
    
@dataclass(frozen=True)
class FaceDetectionConfig:
    artifact_directory: Path         # Root directory for Face Detection artifacts.
    detected_face_directory: Path    # Root directory containing detected faces.
    deepfake_face_directory: Path    # Directory containing detected deepfake faces.
    original_face_directory: Path    # Directory containing detected original faces.
    detector_model: str              # Face detector model.
    minimum_face_confidence: float   # Minimum confidence required for face detection.
    save_frame_without_face: bool    # Whether to save frames without detected faces.
    select_largest_face: bool        # Whether to keep only the largest detected face.
    

@dataclass(frozen=True)
class DatasetCreationConfig:
    artifact_directory: Path        # Root directory for Dataset Creation artifacts.
    dataset_directory: Path         # Root dataset directory.
    train_directory: Path           # Training dataset directory.
    validation_directory: Path      # Validation dataset directory.
    test_directory: Path            # Testing dataset directory.
    train_split_ratio: float        # Training split ratio.
    validation_split_ratio: float   # Validation split ratio.
    test_split_ratio: float         # Random seed for dataset splitting.
    random_seed: int                # Testing split ratio.
    shuffle_dataset: bool           # Whether to shuffle videos before splitting.
    
    