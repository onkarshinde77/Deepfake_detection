import sys
from pathlib import Path

import cv2
from retinaface import RetinaFace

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
        self.face_detection_config = face_detection_config
        self.frame_extraction_artifact = frame_extraction_artifact
        # RetinaFace does not require an object to be instantiated;
        # detection is done via the RetinaFace.detect_faces() class method.

    # Create artifact directories.
    def create_artifact_directories(self):
        self.face_detection_config.artifact_directory.mkdir(parents=True, exist_ok=True)
        self.face_detection_config.detected_face_directory.mkdir(parents=True, exist_ok=True)
        self.face_detection_config.deepfake_face_directory.mkdir(parents=True, exist_ok=True)
        self.face_detection_config.original_face_directory.mkdir(parents=True, exist_ok=True)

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
    def get_video_directories(self, frame_directory: Path) -> list:
        video_directory_list = []
        for video_directory in sorted(frame_directory.iterdir()):
            if video_directory.is_dir():
                video_directory_list.append(video_directory)
        return video_directory_list

    # Return all extracted frame paths.
    def get_frame_paths(self, video_directory: Path) -> list:
        frame_path_list = []
        for frame_path in sorted(video_directory.iterdir()):
            if frame_path.is_file():
                frame_path_list.append(frame_path)
        return frame_path_list

    # Create output directory for detected faces.
    def create_video_face_directory(self, parent_directory: Path, video_name: str) -> Path:
        video_face_directory = parent_directory / video_name
        video_face_directory.mkdir(parents=True, exist_ok=True)
        return video_face_directory

    # Use RetinaFace to detect the best face bounding box from a BGR image.
    # Returns (x1, y1, x2, y2) of the selected face, or None if not found.
    def detect_face(self, bgr_image):
        # RetinaFace.detect_faces expects a BGR numpy array (same as cv2 format).
        detections = RetinaFace.detect_faces(bgr_image)

        # No face detected or detection failed.
        if detections is None or not isinstance(detections, dict):
            return None

        valid_faces = []
        for face_key, face_data in detections.items():
            score = face_data["score"]
            if score < self.face_detection_config.minimum_face_confidence:
                continue

            x1, y1, x2, y2 = face_data["facial_area"]
            face_area = (x2 - x1) * (y2 - y1)
            valid_faces.append((face_area, (x1, y1, x2, y2)))

        if len(valid_faces) == 0:
            return None

        # Select the largest face (main subject) or the first detected face.
        if self.face_detection_config.select_largest_face:
            valid_faces.sort(key=lambda f: f[0], reverse=True)

        return valid_faces[0][1]   # returns (x1, y1, x2, y2)

    # Crop face from image using bounding box and resize to face_output_size x face_output_size.
    def crop_and_resize_face(self, bgr_image, bounding_box):
        x1, y1, x2, y2 = bounding_box

        # Clamp coordinates to image boundaries.
        height, width = bgr_image.shape[:2]
        x1 = max(int(x1), 0)
        y1 = max(int(y1), 0)
        x2 = min(int(x2), width)
        y2 = min(int(y2), height)

        cropped_face = bgr_image[y1:y2, x1:x2]

        # Resize to the target size required by EfficientNet-B4 (380 x 380).
        output_size = self.face_detection_config.face_output_size
        resized_face = cv2.resize(
            cropped_face,
            (output_size, output_size),
            interpolation=cv2.INTER_LANCZOS4  # High quality downscaling.
        )

        return resized_face

    # Detect, crop, and save faces from all frames of one video.
    def detect_faces_from_video(self, video_frame_directory: Path, output_directory: Path):
        frame_path_list = self.get_frame_paths(video_frame_directory)
        faces_saved = 0
        faces_missed = 0

        for frame_path in frame_path_list:
            bgr_image = cv2.imread(str(frame_path))
            if bgr_image is None:
                logging.warning(f"  Could not read frame: {frame_path.name}. Skipping.")
                continue

            bounding_box = self.detect_face(bgr_image)

            if bounding_box is None:
                faces_missed += 1
                if self.face_detection_config.save_frame_without_face:
                    # Save the original frame resized to face_output_size.
                    output_size = self.face_detection_config.face_output_size
                    resized = cv2.resize(bgr_image, (output_size, output_size))
                    cv2.imwrite(str(output_directory / frame_path.name), resized)
                continue

            face_image = self.crop_and_resize_face(bgr_image, bounding_box)
            cv2.imwrite(str(output_directory / frame_path.name), face_image)
            faces_saved += 1

        return faces_saved, faces_missed

    # Detect faces from every video directory under a class directory.
    def detect_faces_from_directory(
        self,
        source_directory: Path,
        destination_directory: Path
    ):
        video_directory_list = self.get_video_directories(source_directory)
        total_videos = len(video_directory_list)

        for video_index, video_directory in enumerate(video_directory_list, 1):
            logging.info(
                f"  [{video_index}/{total_videos}] Processing video: {video_directory.name}"
            )
            output_directory = self.create_video_face_directory(
                parent_directory=destination_directory,
                video_name=video_directory.name
            )
            faces_saved, faces_missed = self.detect_faces_from_video(
                video_frame_directory=video_directory,
                output_directory=output_directory
            )
            logging.info(f"    Faces saved: {faces_saved} | Frames without face: {faces_missed}")

    # Execute complete Face Detection pipeline.
    def initiate_face_detection(self) -> FaceDetectionArtifact:
        try:
            logging.info("Face Detection started (RetinaFace detector).")
            logging.info(
                f"  Output face size: "
                f"{self.face_detection_config.face_output_size}x"
                f"{self.face_detection_config.face_output_size} px"
            )

            if self.is_artifact_present():
                logging.info(
                    "Face Detection artifact already exists. Skipping face detection step."
                )
                return FaceDetectionArtifact(
                    artifact_directory=self.face_detection_config.artifact_directory,
                    detected_face_directory=self.face_detection_config.detected_face_directory,
                    deepfake_face_directory=self.face_detection_config.deepfake_face_directory,
                    original_face_directory=self.face_detection_config.original_face_directory
                )

            self.create_artifact_directories()

            logging.info("Processing DEEPFAKE videos ...")
            self.detect_faces_from_directory(
                source_directory=self.frame_extraction_artifact.deepfake_frame_directory,
                destination_directory=self.face_detection_config.deepfake_face_directory
            )

            logging.info("Processing ORIGINAL videos ...")
            self.detect_faces_from_directory(
                source_directory=self.frame_extraction_artifact.original_frame_directory,
                destination_directory=self.face_detection_config.original_face_directory
            )
            logging.info("Face Detection completed successfully.")

            return FaceDetectionArtifact(
                artifact_directory=self.face_detection_config.artifact_directory,
                detected_face_directory=self.face_detection_config.detected_face_directory,
                deepfake_face_directory=self.face_detection_config.deepfake_face_directory,
                original_face_directory=self.face_detection_config.original_face_directory
            )

        except Exception as error:
            raise CustomException(error, sys)