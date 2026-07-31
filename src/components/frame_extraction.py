import sys
from pathlib import Path
import cv2

from src.logger.logger import logging
from src.exception.exception import CustomException
from src.entity.config_entity import FrameExtractionConfig
from src.entity.artifact_entity import (
    VideoValidationArtifact,
    FrameExtractionArtifact
)

class FrameExtraction:
    def __init__(self,
        frame_extraction_config: FrameExtractionConfig,
        video_validation_artifact: VideoValidationArtifact
    ):
        self.frame_extraction_config = frame_extraction_config
        self.video_validation_artifact = video_validation_artifact

    # Check whether frame extraction artifacts already exist.
    def is_directory_populated(self, directory: Path) -> bool:
        if not directory.exists():
            return False
        return any(item.is_file() for item in directory.rglob("*"))

    def is_artifact_present(self) -> bool:
        return (
            self.is_directory_populated(self.frame_extraction_config.deepfake_frame_directory) and
            self.is_directory_populated(self.frame_extraction_config.original_frame_directory)
        )

    # Create artifact directories.
    def create_artifact_directories(self):
        self.frame_extraction_config.artifact_directory.mkdir(parents=True,exist_ok=True)
        self.frame_extraction_config.extracted_frame_directory.mkdir(parents=True,exist_ok=True)
        self.frame_extraction_config.deepfake_frame_directory.mkdir(parents=True,exist_ok=True)
        self.frame_extraction_config.original_frame_directory.mkdir(parents=True,exist_ok=True)

    # Return all validated videos.
    def get_video_paths(self, video_directory: Path) -> list[Path]:
        video_path_list = []

        for video_path in sorted(video_directory.iterdir()):
            if video_path.is_file():
                video_path_list.append(video_path)

        return video_path_list

    # Create directory for a video's extracted frames.
    def create_video_frame_directory(self,parent_directory: Path,video_name: str) -> Path:
        video_frame_directory = parent_directory / video_name
        video_frame_directory.mkdir(parents=True,exist_ok=True)
        return video_frame_directory

    # Calculate uniformly sampled frame indices.
    def calculate_frame_indices(self,total_frames: int) -> list[int]:
        required_frames = self.frame_extraction_config.frames_per_video
        if total_frames <= required_frames:
            return list(range(total_frames))
        interval = total_frames / required_frames
        frame_indices = []
        
        for frame_number in range(required_frames):
            frame_indices.append(
                int(frame_number * interval)
            )
        return frame_indices
    
    # Extract uniformly sampled frames from a video.
    def extract_frames_from_video(self,video_path: Path,output_directory: Path) -> int:
        video_capture = cv2.VideoCapture(str(video_path))
        total_frames = int(
            video_capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )
        frame_indices = self.calculate_frame_indices(total_frames)
        extracted_frame_count = 0
        for frame_number in frame_indices:
            video_capture.set(cv2.CAP_PROP_POS_FRAMES,frame_number)
            success, frame = video_capture.read()

            if not success:
                continue

            frame_name = (
                f"{self.frame_extraction_config.image_name_prefix}_"
                f"{extracted_frame_count + 1:04d}"
                f"{self.frame_extraction_config.image_extension}"
            )

            frame_path = output_directory / frame_name
            cv2.imwrite(str(frame_path),frame)
            extracted_frame_count += 1
            del frame

        video_capture.release()
        return extracted_frame_count

    # Extract frames from all videos inside a directory.
    def extract_frames_from_directory(self,source_directory: Path,destination_directory: Path) -> int:

        total_extracted_frames = 0
        video_path_list = self.get_video_paths(source_directory)
        
        for video_path in video_path_list:
            logging.info(f"Extracting frames from : {video_path.name}")

            video_frame_directory = self.create_video_frame_directory(
                parent_directory=destination_directory,
                video_name=video_path.stem
            )
            extracted_frame_count = self.extract_frames_from_video(
                video_path=video_path,
                output_directory=video_frame_directory
            )    
            total_extracted_frames += extracted_frame_count
            logging.info(f"{extracted_frame_count} frames extracted from {video_path.name}")

        return total_extracted_frames

    # Execute complete Frame Extraction pipeline.
    def initiate_frame_extraction(self) -> FrameExtractionArtifact:
        try:
            logging.info("Frame Extraction started.")
            if self.is_artifact_present():
                logging.info("Frame extraction artifact already exists. Skipping frame extraction step.")
                frame_extraction_artifact = FrameExtractionArtifact(
                    artifact_directory=self.frame_extraction_config.artifact_directory,
                    extracted_frame_directory=self.frame_extraction_config.extracted_frame_directory,
                    deepfake_frame_directory=self.frame_extraction_config.deepfake_frame_directory,
                    original_frame_directory=self.frame_extraction_config.original_frame_directory
                )
                logging.info("Frame Extraction completed.")
                return frame_extraction_artifact
                
            self.create_artifact_directories()
            
            deepfake_frame_count = self.extract_frames_from_directory(
                source_directory=self.video_validation_artifact.validated_deepfake_directory,
                destination_directory=self.frame_extraction_config.deepfake_frame_directory
            )
            original_frame_count = self.extract_frames_from_directory(
                source_directory=self.video_validation_artifact.validated_original_directory,
                destination_directory=self.frame_extraction_config.original_frame_directory
            )
            logging.info(f"Deepfake Frames : {deepfake_frame_count}")
            logging.info(f"Original Frames : {original_frame_count}")
            logging.info(f"Total Frames : {deepfake_frame_count + original_frame_count}")
            logging.info("Frame Extraction completed.")

            return FrameExtractionArtifact(
                artifact_directory=self.frame_extraction_config.artifact_directory,
                extracted_frame_directory=self.frame_extraction_config.extracted_frame_directory,
                deepfake_frame_directory=self.frame_extraction_config.deepfake_frame_directory,
                original_frame_directory=self.frame_extraction_config.original_frame_directory
            )

        except Exception as error:
            raise CustomException(error, sys)


            