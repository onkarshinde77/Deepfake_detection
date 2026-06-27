import json
import shutil
import sys
from pathlib import Path
import cv2

from src.logger.logger import logging
from src.exception.exception import CustomException
from src.constants import SUPPORTED_VIDEO_EXTENSIONS
from src.entity.config_entity import VideoValidationConfig
from src.entity.artifact_entity import (
    DataIngestionArtifact,
    VideoValidationArtifact
)


class VideoValidation:

    def __init__(self,
        video_validation_config: VideoValidationConfig,
        data_ingestion_artifact: DataIngestionArtifact
    ):
        self.video_validation_config = video_validation_config
        self.data_ingestion_artifact = data_ingestion_artifact

    # Create required artifact directories.
    def create_artifact_directories(self):

        self.video_validation_config.artifact_directory.mkdir(
            parents=True,
            exist_ok=True
        )
        self.video_validation_config.validated_dataset_directory.mkdir(
            parents=True,
            exist_ok=True
        )
        self.video_validation_config.validated_deepfake_directory.mkdir(
            parents=True,
            exist_ok=True
        )
        self.video_validation_config.validated_original_directory.mkdir(
            parents=True,
            exist_ok=True
        )

    # Return all supported videos from a directory.
    def get_video_paths(self, video_directory: Path) -> list[Path]:
        video_path_list = []
        for video_path in sorted(video_directory.iterdir()):
            if not video_path.is_file():
                continue
            if video_path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
                continue
            video_path_list.append(video_path)
        return video_path_list


    # Validate a single video.
    def is_video_valid(self, video_path: Path) -> tuple[bool, str]:
        video_capture = cv2.VideoCapture(str(video_path))
        if not video_capture.isOpened():
            video_capture.release()
            return False, "Unable to open video."

        frame_count = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(video_capture.get(cv2.CAP_PROP_FPS))
        frame_width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_capture.release()
        if frame_count < self.video_validation_config.minimum_frame_count:
            return False, "Insufficient frame count."
        if fps < self.video_validation_config.minimum_fps:
            return False, "Invalid FPS."
        if frame_width <= 0 or frame_height <= 0:
            return False, "Invalid frame resolution."

        return True, "Valid video."
    
        # Copy a validated video to the destination directory.
    def copy_valid_video(self, source_video_path: Path, destination_directory: Path):
        destination_video_path = destination_directory / source_video_path.name
        shutil.copy2(source_video_path,destination_video_path)


    # Validate all videos inside a directory.
    def validate_video_directory(self,source_directory: Path,destination_directory: Path):
        valid_video_count = 0
        invalid_video_count = 0
        validation_report = {}
        video_path_list = self.get_video_paths(source_directory)

        for video_path in video_path_list:
            is_valid, validation_message = self.is_video_valid(video_path)
            validation_report[video_path.name] = validation_message

            if is_valid:
                self.copy_valid_video(
                    source_video_path=video_path,
                    destination_directory=destination_directory
                )
                valid_video_count += 1
                logging.info(
                    f"Valid Video : {video_path.name}"
                )

            else:

                invalid_video_count += 1

                logging.warning(
                    f"Invalid Video : {video_path.name} -> {validation_message}"
                )

        return (
            valid_video_count,
            invalid_video_count,
            validation_report
        )


    # Save validation report as JSON.
    def save_validation_report(self, validation_report: dict):

        with open(
            self.video_validation_config.validation_report_file_path,
            "w",
            encoding="utf-8"
        ) as json_file:
            json.dump(validation_report,json_file,indent=4)


    # Execute complete Video Validation pipeline.
    def initiate_video_validation(self) -> VideoValidationArtifact:
        try:
            logging.info("Video Validation started.")
            self.create_artifact_directories()

            (   valid_deepfake_videos,
                invalid_deepfake_videos,
                deepfake_validation_report
            ) = self.validate_video_directory(
                source_directory=self.data_ingestion_artifact.deepfake_directory,
                destination_directory=self.video_validation_config.validated_deepfake_directory
            )

            (
                valid_original_videos,
                invalid_original_videos,
                original_validation_report
            ) = self.validate_video_directory(
                source_directory=self.data_ingestion_artifact.original_directory,
                destination_directory=self.video_validation_config.validated_original_directory
            )

            validation_report = {
                "deepfake": deepfake_validation_report,
                "original": original_validation_report
            }

            self.save_validation_report(validation_report)

            total_valid_videos = (
                valid_deepfake_videos +
                valid_original_videos
            )

            total_invalid_videos = (
                invalid_deepfake_videos +
                invalid_original_videos
            )

            logging.info(f"Valid Deepfake Videos : {valid_deepfake_videos}")
            logging.info(f"Valid Original Videos : {valid_original_videos}")
            logging.info(f"Invalid Deepfake Videos : {invalid_deepfake_videos}")
            logging.info(f"Invalid Original Videos : {invalid_original_videos}")
            logging.info(f"Total Valid Videos : {total_valid_videos}")
            logging.info(f"Total Invalid Videos : {total_invalid_videos}")
            logging.info("Video Validation completed.")

            return VideoValidationArtifact(
                artifact_directory=self.video_validation_config.artifact_directory,
                validated_dataset_directory=self.video_validation_config.validated_dataset_directory,
                validated_deepfake_directory=self.video_validation_config.validated_deepfake_directory,
                validated_original_directory=self.video_validation_config.validated_original_directory,
                validation_report_file_path=self.video_validation_config.validation_report_file_path,
                valid_deepfake_videos=valid_deepfake_videos,
                valid_original_videos=valid_original_videos,
                invalid_deepfake_videos=invalid_deepfake_videos,
                invalid_original_videos=invalid_original_videos,
                total_valid_videos=total_valid_videos,
                total_invalid_videos=total_invalid_videos
            )

        except Exception as error:
            raise CustomException(error, sys)