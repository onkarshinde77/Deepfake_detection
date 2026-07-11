import sys
from pathlib import Path
import torch
import cv2
from facenet_pytorch import MTCNN
from PIL import Image

from src.logger.logger import logging
from src.exception.exception import CustomException

from src.entity.config_entity import FaceDetectionConfig
from src.entity.artifact_entity import (
    FrameExtractionArtifact,
    FaceDetectionArtifact
)


class FaceDetection:
    def __init__(self,
        face_detection_config: FaceDetectionConfig,
        frame_extraction_artifact: FrameExtractionArtifact
    ):
        self.face_detection_config = face_detection_config          # Store Face Detection configuration.
        self.frame_extraction_artifact = frame_extraction_artifact  # Store Frame Extraction artifact.
        self.face_detector = MTCNN(
            keep_all=True,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )      # Initialize MTCNN face detector.

    # Create artifact directories.
    def create_artifact_directories(self):
        self.face_detection_config.artifact_directory.mkdir(parents=True,exist_ok=True)
        self.face_detection_config.detected_face_directory.mkdir(parents=True,exist_ok=True)
        self.face_detection_config.deepfake_face_directory.mkdir(parents=True,exist_ok=True)
        self.face_detection_config.original_face_directory.mkdir(parents=True,exist_ok=True)

    # Check whether a directory contains at least one file.
    def is_directory_populated(self, directory: Path) -> bool:
        if not directory.exists():
            return False

        for item in directory.rglob("*"):
            if item.is_file():
                return True

        return False

    # Check whether face detection artifact already exists.
    def is_artifact_present(self) -> bool:
        return (
            self.is_directory_populated(self.face_detection_config.detected_face_directory) and
            self.is_directory_populated(self.face_detection_config.deepfake_face_directory) and
            self.is_directory_populated(self.face_detection_config.original_face_directory)
        )

    # Return all video frame directories.
    def get_video_directories(self, frame_directory: Path) -> list[Path]:
        video_directory_list = []

        for video_directory in sorted(frame_directory.iterdir()):
            if video_directory.is_dir():
                video_directory_list.append(video_directory)

        return video_directory_list

    # Return all extracted frame paths.
    def get_frame_paths(self, video_directory: Path) -> list[Path]:
        frame_path_list = []

        for frame_path in sorted(video_directory.iterdir()):
            if frame_path.is_file():
                frame_path_list.append(frame_path)

        return frame_path_list

    # Create output directory for detected faces.
    def create_video_face_directory(self,parent_directory: Path,video_name: str) -> Path:
        video_face_directory = parent_directory / video_name
        video_face_directory.mkdir(parents=True,exist_ok=True)
        return video_face_directory

    # Detect the largest face from an image.
    def detect_face(self, image):
        bounding_boxes, probabilities = self.face_detector.detect(image)
        if bounding_boxes is None:
            return None
        valid_faces = []

        for bounding_box, probability in zip(bounding_boxes,probabilities):
            if probability < self.face_detection_config.minimum_face_confidence:
                continue
            x1, y1, x2, y2 = bounding_box
            face_area = (x2 - x1) * (y2 - y1)
            valid_faces.append((face_area,bounding_box))

        if len(valid_faces) == 0:
            return None
        if self.face_detection_config.select_largest_face:
            valid_faces.sort(key=lambda face: face[0],reverse=True
                             )
        return valid_faces[0][1]

        # Crop the detected face from an image.
    def crop_face(
        self,
        image,
        bounding_box
    ):

        x1, y1, x2, y2 = bounding_box

        x1 = max(int(x1), 0)
        y1 = max(int(y1), 0)
        x2 = max(int(x2), 0)
        y2 = max(int(y2), 0)

        return image[y1:y2, x1:x2]


    # Detect faces from all frames of one video.
    def detect_faces_from_video(self,video_frame_directory: Path,output_directory: Path):

        frame_path_list = self.get_frame_paths(video_frame_directory)
        for frame_path in frame_path_list:
            image = cv2.imread(str(frame_path))
            if image is None:
                continue
            rgb_image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_image)
            bounding_box = self.detect_face(pil_image)
            if bounding_box is None:
                if self.face_detection_config.save_frame_without_face:
                    cv2.imwrite(str(output_directory / frame_path.name),image)
                continue
            cropped_face = self.crop_face(image=image,bounding_box=bounding_box)

            cv2.imwrite(
                str(output_directory / frame_path.name),
                cropped_face
            )


    # Detect faces from every extracted video directory.
    def detect_faces_from_directory(
        self,
        source_directory: Path,
        destination_directory: Path
    ):

        video_directory_list = self.get_video_directories(source_directory)

        for video_directory in video_directory_list:
            logging.info(f"Processing {video_directory.name}")

            output_directory = self.create_video_face_directory(
                parent_directory=destination_directory,
                video_name=video_directory.name
            )
            self.detect_faces_from_video(
                video_frame_directory=video_directory,
                output_directory=output_directory
            )

    # Execute complete Face Detection pipeline.
    def initiate_face_detection(self) -> FaceDetectionArtifact:
        try:
            logging.info("Face Detection started.")

            if self.is_artifact_present():
                logging.info(
                    "Face detection artifact already exists. Skipping face detection step."
                )
                return FaceDetectionArtifact(
                    artifact_directory=self.face_detection_config.artifact_directory,
                    detected_face_directory=self.face_detection_config.detected_face_directory,
                    deepfake_face_directory=self.face_detection_config.deepfake_face_directory,
                    original_face_directory=self.face_detection_config.original_face_directory
                )

            self.create_artifact_directories()

            self.detect_faces_from_directory(
                source_directory=self.frame_extraction_artifact.deepfake_frame_directory,
                destination_directory=self.face_detection_config.deepfake_face_directory
            )
            self.detect_faces_from_directory(
                source_directory=self.frame_extraction_artifact.original_frame_directory,
                destination_directory=self.face_detection_config.original_face_directory
            )
            logging.info("Face Detection completed.")
            return FaceDetectionArtifact(
                artifact_directory=self.face_detection_config.artifact_directory,
                detected_face_directory=self.face_detection_config.detected_face_directory,
                deepfake_face_directory=self.face_detection_config.deepfake_face_directory,
                original_face_directory=self.face_detection_config.original_face_directory
            )

        except Exception as error:
            raise CustomException(error, sys)