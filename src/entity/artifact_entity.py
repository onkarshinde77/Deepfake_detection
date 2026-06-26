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