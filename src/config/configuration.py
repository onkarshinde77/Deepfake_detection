from pathlib import Path
import yaml

from src.constants import CONFIG_FILE_PATH
from src.entity.config_entity import DataIngestionConfig


class ConfigurationManager:
    def __init__(self, config_file_path: Path = CONFIG_FILE_PATH):
        # Load project configuration.
        self.configuration = self.read_yaml_file(config_file_path)

    # Read YAML configuration file.
    def read_yaml_file(self, file_path: Path) -> dict:

        if not file_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {file_path}")

        with open(file_path, "r", encoding="utf-8") as yaml_file:
            configuration = yaml.safe_load(yaml_file)

        if configuration is None:
            raise ValueError("Configuration file is empty.")

        return configuration

    # Return Data Ingestion configuration.
    def get_data_ingestion_config(self) -> DataIngestionConfig:

        config = self.configuration["data_ingestion"]

        dataset_directory = Path(config["dataset_directory"])

        deepfake_directory = dataset_directory / "deepfake"

        original_directory = dataset_directory / "original"

        artifact_directory = Path(config["artifact_directory"])

        dataset_summary_file_path = artifact_directory / config["dataset_summary_file_name"]

        return DataIngestionConfig(
            artifact_directory=artifact_directory,
            dataset_directory=dataset_directory,
            deepfake_directory=deepfake_directory,
            original_directory=original_directory,
            dataset_summary_file_path=dataset_summary_file_path
        )