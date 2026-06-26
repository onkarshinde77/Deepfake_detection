from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataIngestionConfig:
    artifact_directory: Path # Root directory where Data Ingestion artifacts will be stored.
    dataset_directory: Path  # Dataset root directory. 
    deepfake_directory: Path # Deepfake video directory.
    original_directory: Path # Original video directory.
    dataset_summary_file_path: Path # Dataset summary JSON file path.