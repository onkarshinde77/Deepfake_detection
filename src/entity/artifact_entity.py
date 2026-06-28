from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataIngestionArtifact:
    artifact_directory: Path    # Root directory containing all Data Ingestion artifacts.
    dataset_directory: Path     # Root directory of the dataset.
    deepfake_directory: Path    # Directory containing deepfake videos.
    original_directory: Path    # Directory containing original videos.
    total_deepfake_videos: int  # Total number of deepfake videos.
    total_original_videos: int  # Total number of original videos.
    total_dataset_videos: int   # Total number of videos in the dataset.
    dataset_summary_file_path: Path    # Dataset summary JSON file path.
    
# Data Ingestion Artifact
@dataclass(frozen=True)
class DataIngestionArtifact:
    artifact_directory: Path
    dataset_directory: Path
    deepfake_directory: Path
    original_directory: Path
    total_deepfake_videos: int
    total_original_videos: int
    total_dataset_videos: int
    dataset_summary_file_path: Path

# Video Validation Artifact
@dataclass(frozen=True)
class VideoValidationArtifact:
    artifact_directory: Path            # Root directory containing Video Validation artifacts.
    validated_dataset_directory: Path   # Root directory containing validated dataset.
    validated_deepfake_directory: Path  # Directory containing validated deepfake videos.
    validated_original_directory: Path  # Directory containing validated original videos.
    validation_report_file_path: Path   # Validation report JSON file.
    valid_deepfake_videos: int          # Total valid deepfake videos.
    valid_original_videos: int          # Total valid original videos.
    invalid_deepfake_videos: int        # Total invalid deepfake videos.
    invalid_original_videos: int        # Total invalid original videos.
    total_valid_videos: int             # Total validated videos.
    total_invalid_videos: int           # Total invalid videos.

@dataclass(frozen=True)
class FrameExtractionArtifact:
    artifact_directory: Path            # Root directory containing Frame Extraction artifacts.
    extracted_frame_directory: Path     # Root directory containing all extracted frames.
    deepfake_frame_directory: Path      # Directory containing extracted deepfake frames.
    original_frame_directory: Path      # Directory containing extracted original frames.
    
@dataclass(frozen=True)
class FaceDetectionArtifact:
    artifact_directory: Path         # Root directory containing Face Detection artifacts.
    detected_face_directory: Path    # Root directory containing detected faces.
    deepfake_face_directory: Path    # Directory containing detected deepfake faces.
    original_face_directory: Path    # Directory containing detected original faces.
    

@dataclass(frozen=True)
class DatasetCreationArtifact:
    artifact_directory: Path        # Root directory containing Dataset Creation artifacts.
    dataset_directory: Path         # Root dataset directory.
    train_directory: Path           # Training dataset directory.
    validation_directory: Path      # Validation dataset directory.
    test_directory: Path            # Testing dataset directory.
    
    