import random
import shutil
import sys
from pathlib import Path
from tqdm import tqdm

from src.logger.logger import logging
from src.exception.exception import CustomException
from src.entity.config_entity import DatasetCreationConfig
from src.entity.artifact_entity import (
    FaceDetectionArtifact,
    DatasetCreationArtifact
)

class DatasetCreation:

    def __init__(
        self,
        dataset_creation_config: DatasetCreationConfig,
        face_detection_artifact: FaceDetectionArtifact
    ):
        self.dataset_creation_config = dataset_creation_config
        self.face_detection_artifact = face_detection_artifact

    # Create artifact directories.
    def create_artifact_directories(self):
        self.dataset_creation_config.artifact_directory.mkdir(parents=True,exist_ok=True)
        self.dataset_creation_config.dataset_directory.mkdir(parents=True,exist_ok=True)
        self.dataset_creation_config.train_directory.mkdir(parents=True,exist_ok=True)
        self.dataset_creation_config.validation_directory.mkdir(parents=True,exist_ok=True)
        self.dataset_creation_config.test_directory.mkdir(parents=True,exist_ok=True)

    # Check whether dataset artifacts already exist.
    def is_directory_populated(self, directory: Path) -> bool:
        if not directory.exists():
            return False

        return any(item.is_file() for item in directory.rglob("*"))

    def is_artifact_present(self) -> bool:
        required_directories = [
            self.dataset_creation_config.train_directory / self.dataset_creation_config.deepfake_class_name,
            self.dataset_creation_config.validation_directory / self.dataset_creation_config.deepfake_class_name,
            self.dataset_creation_config.test_directory / self.dataset_creation_config.deepfake_class_name,
            self.dataset_creation_config.train_directory / self.dataset_creation_config.original_class_name,
            self.dataset_creation_config.validation_directory / self.dataset_creation_config.original_class_name,
            self.dataset_creation_config.test_directory / self.dataset_creation_config.original_class_name,
        ]

        return all(self.is_directory_populated(directory) for directory in required_directories)

    # Return all video directories.
    def get_video_directories(self,class_directory: Path) -> list[Path]:
        video_directory_list = []
        for video_directory in sorted(class_directory.iterdir()):
            if video_directory.is_dir():
                video_directory_list.append(video_directory)
        return video_directory_list

    # Split videos into train, validation and test.
    def split_video_directories(self,video_directory_list: list[Path]):
        logging.info(f"###### Starting split video directory : {video_directory_list} #######")
        if self.dataset_creation_config.shuffle_dataset:
            # random.seed() : "Whenever you generate random numbers, always start from this fixed starting point."
            random.seed(self.dataset_creation_config.random_seed)
            random.shuffle(video_directory_list)

        total_videos = len(video_directory_list)
        logging.info(f"###### Totoal Video : {total_videos} #######")

        train_end_index = int(total_videos * self.dataset_creation_config.train_split_ratio )
        validation_end_index = (train_end_index + int(total_videos * self.dataset_creation_config.validation_split_ratio))
        train_videos = video_directory_list[:train_end_index]
        validation_videos = video_directory_list[train_end_index:validation_end_index]
        test_videos = video_directory_list[validation_end_index:]

        return (
            train_videos,
            validation_videos,
            test_videos
        )
    
    # Copy video directories to the destination directory.
    def copy_video_directories(self,video_directory_list: list[Path],destination_class_directory: Path):
        logging.info(f"###### start copying video directories : {destination_class_directory.name} #######")
        destination_class_directory.mkdir(parents=True,exist_ok=True)
        for video_directory in tqdm(video_directory_list):
            destination_video_directory = (
                destination_class_directory /
                video_directory.name
            )
            shutil.copytree(
                src=video_directory,
                dst=destination_video_directory,
                dirs_exist_ok=True
            )

    # Create dataset for one class.
    def create_dataset(self,
        source_class_directory: Path,
        train_class_directory: Path,
        validation_class_directory: Path,
        test_class_directory: Path
    ):

        video_directory_list = self.get_video_directories(source_class_directory)
        (
            train_videos,
            validation_videos,
            test_videos
        ) = self.split_video_directories(video_directory_list)

        self.copy_video_directories(
            video_directory_list=train_videos,
            destination_class_directory=train_class_directory
        )

        self.copy_video_directories(
            video_directory_list=validation_videos,
            destination_class_directory=validation_class_directory
        )

        self.copy_video_directories(
            video_directory_list=test_videos,
            destination_class_directory=test_class_directory
        )

        logging.info(
            f"{source_class_directory.name} -> "
            f"Train : {len(train_videos)}, "
            f"Validation : {len(validation_videos)}, "
            f"Test : {len(test_videos)}"
        )

        del train_videos
        del validation_videos
        del test_videos
        del video_directory_list

    # Execute complete Dataset Creation pipeline.
    def initiate_dataset_creation(self) -> DatasetCreationArtifact:
        try:
            logging.info("Dataset Creation started.")
            total_ratio = (
                self.dataset_creation_config.train_split_ratio +
                self.dataset_creation_config.validation_split_ratio +
                self.dataset_creation_config.test_split_ratio
            )

            if abs(total_ratio - 1.0) > 1e-6:
                raise ValueError("Dataset split ratios must sum to 1.0.")

            if self.is_artifact_present():
                logging.info("Dataset creation artifact already exists. Skipping dataset creation step.")
                return DatasetCreationArtifact(
                    artifact_directory=self.dataset_creation_config.artifact_directory,
                    dataset_directory=self.dataset_creation_config.dataset_directory,
                    train_directory=self.dataset_creation_config.train_directory,
                    validation_directory=self.dataset_creation_config.validation_directory,
                    test_directory=self.dataset_creation_config.test_directory
                )

            self.create_artifact_directories()

            self.create_dataset(
                source_class_directory=self.face_detection_artifact.deepfake_face_directory,
                train_class_directory=self.dataset_creation_config.train_directory / self.dataset_creation_config.deepfake_class_name,
                validation_class_directory=self.dataset_creation_config.validation_directory / self.dataset_creation_config.deepfake_class_name,
                test_class_directory=self.dataset_creation_config.test_directory / self.dataset_creation_config.deepfake_class_name,
            )

            self.create_dataset(
                source_class_directory=self.face_detection_artifact.original_face_directory,
                train_class_directory=self.dataset_creation_config.train_directory / self.dataset_creation_config.original_class_name,
                validation_class_directory=self.dataset_creation_config.validation_directory / self.dataset_creation_config.original_class_name,
                test_class_directory=self.dataset_creation_config.test_directory / self.dataset_creation_config.original_class_name,
            )

            logging.info("Dataset Creation completed.")
            return DatasetCreationArtifact(
                artifact_directory=self.dataset_creation_config.artifact_directory,
                dataset_directory=self.dataset_creation_config.dataset_directory,
                train_directory=self.dataset_creation_config.train_directory,
                validation_directory=self.dataset_creation_config.validation_directory,
                test_directory=self.dataset_creation_config.test_directory
            )

        except Exception as error:
            raise CustomException(error, sys)