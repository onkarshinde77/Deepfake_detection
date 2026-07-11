import json
import sys
from pathlib import Path

from src.logger.logger import logging
from src.exception.exception import CustomException
from src.constants import SUPPORTED_VIDEO_EXTENSIONS
from src.entity.config_entity import DataIngestionConfig
from src.entity.artifact_entity import DataIngestionArtifact


class DataIngestion:

    def __init__(self, data_ingestion_config: DataIngestionConfig):
        # Store Data Ingestion configuration.
        self.data_ingestion_config = data_ingestion_config

    # Create artifact directory.
    def create_artifact_directory(self):

        self.data_ingestion_config.artifact_directory.mkdir(
            parents=True,
            exist_ok=True
        )

    # Check whether ingestion artifact already exists.
    def is_artifact_present(self) -> bool:
        return self.data_ingestion_config.dataset_summary_file_path.exists()

    # Load dataset summary from existing artifact.
    def load_dataset_summary(self) -> dict:

        with open(
            self.data_ingestion_config.dataset_summary_file_path,
            "r", encoding="utf-8"
        ) as json_file:
            return json.load(json_file)


    # Check whether dataset directories exist.
    def validate_dataset_directory(self):

        if not self.data_ingestion_config.dataset_directory.exists():
            raise FileNotFoundError(
                f"Dataset directory not found : {self.data_ingestion_config.dataset_directory}"
            )

        if not self.data_ingestion_config.deepfake_directory.exists():
            raise FileNotFoundError(
                f"Deepfake directory not found : {self.data_ingestion_config.deepfake_directory}"
            )

        if not self.data_ingestion_config.original_directory.exists():
            raise FileNotFoundError(
                f"Original directory not found : {self.data_ingestion_config.original_directory}"
            )


    # Count supported videos inside a directory.
    def count_videos(self, directory_path: Path) -> int:
        total_videos = 0
        for video_path in directory_path.iterdir():
            if video_path.is_file():
                if video_path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
                    total_videos += 1

        return total_videos


    # Save dataset summary as JSON.
    def save_dataset_summary(self,
        total_deepfake_videos: int,
        total_original_videos: int,
        total_dataset_videos: int
    ):

        dataset_summary = {
            "dataset_directory": str(self.data_ingestion_config.dataset_directory),
            "deepfake_directory": str(self.data_ingestion_config.deepfake_directory),
            "original_directory": str(self.data_ingestion_config.original_directory),
            "total_deepfake_videos": total_deepfake_videos,
            "total_original_videos": total_original_videos,
            "total_dataset_videos": total_dataset_videos
        }

        with open(
            self.data_ingestion_config.dataset_summary_file_path,
            "w",encoding="utf-8") as json_file:

            json.dump(
                dataset_summary,
                json_file,
                indent=4
            )

    # Execute complete Data Ingestion pipeline.
    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        try:
            logging.info("Data Ingestion started.")

            if self.is_artifact_present():
                logging.info(
                    "Data ingestion artifact already exists. Skipping data ingestion step."
                )
                summary = self.load_dataset_summary()
                return DataIngestionArtifact(
                    artifact_directory=self.data_ingestion_config.artifact_directory,
                    dataset_directory=self.data_ingestion_config.dataset_directory,
                    deepfake_directory=self.data_ingestion_config.deepfake_directory,
                    original_directory=self.data_ingestion_config.original_directory,
                    total_deepfake_videos=summary.get("total_deepfake_videos", 0),
                    total_original_videos=summary.get("total_original_videos", 0),
                    total_dataset_videos=summary.get("total_dataset_videos", 0),
                    dataset_summary_file_path=self.data_ingestion_config.dataset_summary_file_path
                )

            self.create_artifact_directory()
            self.validate_dataset_directory()

            total_deepfake_videos = self.count_videos(
                self.data_ingestion_config.deepfake_directory
            )

            total_original_videos = self.count_videos(
                self.data_ingestion_config.original_directory
            )

            total_dataset_videos = (
                total_deepfake_videos +
                total_original_videos
            )

            self.save_dataset_summary(
                total_deepfake_videos,
                total_original_videos,
                total_dataset_videos
            )

            logging.info(f"Deepfake Videos : {total_deepfake_videos}")
            logging.info(f"Original Videos : {total_original_videos}")
            logging.info(f"Total Videos : {total_dataset_videos}")
            logging.info("Data Ingestion completed.")

            return DataIngestionArtifact(
                artifact_directory=self.data_ingestion_config.artifact_directory,
                dataset_directory=self.data_ingestion_config.dataset_directory,
                deepfake_directory=self.data_ingestion_config.deepfake_directory,
                original_directory=self.data_ingestion_config.original_directory,
                total_deepfake_videos=total_deepfake_videos,
                total_original_videos=total_original_videos,
                total_dataset_videos=total_dataset_videos,
                dataset_summary_file_path=self.data_ingestion_config.dataset_summary_file_path
            )
            
        except Exception as error:
            raise CustomException(error, sys)