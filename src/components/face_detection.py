import sys
from pathlib import Path
import cv2
import torch
from insightface.app import FaceAnalysis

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
        self.face_detection_config.downloaded_models_directory.mkdir(parents=True, exist_ok=True)
        self.app = None
        ctx_id = 0 if torch.cuda.is_available() else -1
        device_name = torch.cuda.get_device_name(0) if ctx_id == 0 else "CPU"
        logging.info(f"InsightFace detector running on: {device_name} (ctx_id={ctx_id})")

    def create_artifact_directories(self):
        self.face_detection_config.artifact_directory.mkdir(parents=True, exist_ok=True)
        self.face_detection_config.detected_face_directory.mkdir(parents=True, exist_ok=True)
        self.face_detection_config.deepfake_face_directory.mkdir(parents=True, exist_ok=True)
        self.face_detection_config.original_face_directory.mkdir(parents=True, exist_ok=True)

    def is_directory_populated(self, directory: Path) -> bool:
        if not directory.exists():
            return False
        for item in directory.rglob("*"):
            if item.is_file():
                return True
        return False

    def is_artifact_present(self) -> bool:
        return (
            self.is_directory_populated(self.face_detection_config.detected_face_directory) and
            self.is_directory_populated(self.face_detection_config.deepfake_face_directory) and
            self.is_directory_populated(self.face_detection_config.original_face_directory)
        )

    def get_video_directories(self, frame_directory: Path) -> list:
        return [
            d for d in sorted(frame_directory.iterdir()) if d.is_dir()
        ]

    def get_frame_paths(self, video_directory: Path) -> list:
        return [
            f for f in sorted(video_directory.iterdir()) if f.is_file()
        ]

    def create_video_face_directory(self, parent_directory: Path, video_name: str) -> Path:
        video_face_directory = parent_directory / video_name
        video_face_directory.mkdir(parents=True, exist_ok=True)
        return video_face_directory

    def detect_face(self, bgr_image):
        detections = self.app.get(bgr_image)
        if not detections:
            logging.debug("No faces detected in frame")
            return None
        valid_faces = []
        for face in detections:
            if face.det_score < self.face_detection_config.minimum_face_confidence:
                logging.debug(f"Face confidence {face.det_score:.2f} below threshold {self.face_detection_config.minimum_face_confidence}")
                continue
            x1, y1, x2, y2 = int(face.bbox[0]), int(face.bbox[1]), int(face.bbox[2]), int(face.bbox[3])
            face_area = (x2 - x1) * (y2 - y1)
            if face_area > 0:
                valid_faces.append((face_area, (x1, y1, x2, y2)))
        if not valid_faces:
            logging.debug("No valid faces after filtering")
            return None
        if self.face_detection_config.select_largest_face:
            valid_faces.sort(key=lambda f: f[0], reverse=True)
        selected_face = valid_faces[0][1]
        logging.debug(f"Selected face bbox: {selected_face}, area: {valid_faces[0][0]}")
        return selected_face

    def crop_and_resize_face(self, bgr_image, bounding_box):
        x1, y1, x2, y2 = bounding_box
        height, width = bgr_image.shape[:2]
        x1 = max(int(x1), 0)
        y1 = max(int(y1), 0)
        x2 = min(int(x2), width)
        y2 = min(int(y2), height)
        cropped_face = bgr_image[y1:y2, x1:x2]
        output_size = self.face_detection_config.face_output_size
        return cv2.resize(cropped_face, (output_size, output_size), interpolation=cv2.INTER_LANCZOS4)

    def resize_frame(self, bgr_image):
        output_size = self.face_detection_config.face_output_size
        # interpolation means: How should OpenCV create new pixels when changing the image size?
        # a) INTER_NEAREST b) INTER_LINEAR c) INTER_CUBIC d) INTER_LANCZOS4
        return cv2.resize(bgr_image, (output_size, output_size), interpolation=cv2.INTER_LANCZOS4)

    def detect_faces_from_video(self, video_frame_directory: Path, output_directory: Path):
        frame_path_list = self.get_frame_paths(video_frame_directory)
        faces_saved = 0
        faces_missed = 0
        missed_frames = []

        for frame_path in frame_path_list:
            bgr_image = cv2.imread(str(frame_path))
            if bgr_image is None:
                logging.warning(f"Could not read frame: {frame_path.name}. Skipping.")
                continue

            bounding_box = self.detect_face(bgr_image)

            if bounding_box is None:
                faces_missed += 1
                missed_frames.append((frame_path, bgr_image))
                continue

            face_image = self.crop_and_resize_face(bgr_image, bounding_box)
            cv2.imwrite(str(output_directory / frame_path.name), face_image)

            del face_image
            del bgr_image

            faces_saved += 1

        if faces_saved == 0 and missed_frames:
            logging.warning(
                f"No faces detected in any frame of '{video_frame_directory.name}'. "
                f"Saving {len(missed_frames)} resized original frames as fallback."
            )
            for frame_path, bgr_image in missed_frames:
                resized = self.resize_frame(bgr_image)
                cv2.imwrite(str(output_directory / frame_path.name), resized)
        elif self.face_detection_config.save_frame_without_face and missed_frames:
            for frame_path, bgr_image in missed_frames:
                resized = self.resize_frame(bgr_image)
                cv2.imwrite(str(output_directory / frame_path.name), resized)

        del missed_frames
        return faces_saved, faces_missed

    def detect_faces_from_directory(self,source_directory: Path,destination_directory: Path):
        video_directory_list = self.get_video_directories(source_directory)
        total_videos = len(video_directory_list)

        for video_index, video_directory in enumerate(video_directory_list, 1):
            logging.info(f"  [{video_index}/{total_videos}] Processing video: {video_directory.name}")
            output_directory = self.create_video_face_directory(
                parent_directory=destination_directory,
                video_name=video_directory.name
            )
            faces_saved, faces_missed = self.detect_faces_from_video(
                video_frame_directory=video_directory,
                output_directory=output_directory
            )
            logging.info(f"Faces saved: {faces_saved} | Frames without face: {faces_missed}")

    def initiate_face_detection(self) -> FaceDetectionArtifact:
        try:
            logging.info("Face Detection started (InsightFace detector).")
            logging.info(
                f"  Output face size: "
                f"{self.face_detection_config.face_output_size}x"
                f"{self.face_detection_config.face_output_size} px"
            )

            if self.is_artifact_present():
                logging.info("Face Detection artifact already exists. Skipping face detection step.")
                return FaceDetectionArtifact(
                    artifact_directory=self.face_detection_config.artifact_directory,
                    detected_face_directory=self.face_detection_config.detected_face_directory,
                    deepfake_face_directory=self.face_detection_config.deepfake_face_directory,
                    original_face_directory=self.face_detection_config.original_face_directory
                )
            # load face crop model 
            self.app = FaceAnalysis(
                name="buffalo_l",
                root=str(self.face_detection_config.downloaded_models_directory)
            )
            ctx_id = 0 if torch.cuda.is_available() else -1
            self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))
            self.create_artifact_directories()

            logging.info("Processing DEEPFAKE videos ...")
            if not self.face_detection_config.deepfake_face_directory.exists() :
                self.detect_faces_from_directory(
                    source_directory=self.frame_extraction_artifact.deepfake_frame_directory,
                    destination_directory=self.face_detection_config.deepfake_face_directory
                )
            else:
                logging.info("Face Detection artifact already exists. Skipping face detection step for deepfake.")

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




