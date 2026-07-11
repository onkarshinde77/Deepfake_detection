import json
import sys
from pathlib import Path

import cv2
import torch
from facenet_pytorch import MTCNN
from PIL import Image

from src.logger.logger import logging
from src.exception.exception import CustomException
from src.entity.config_entity import PredictionConfig
from src.entity.artifact_entity import (
    ModelTrainingArtifact,
    PredictionArtifact
)
from src.model.dataset import DeepfakeDataset


class Prediction:

    # Initialize Prediction.
    def __init__(self,
        prediction_config: PredictionConfig,
        model_training_artifact: ModelTrainingArtifact,
        model
    ):
        self.prediction_config = prediction_config
        self.model_training_artifact = model_training_artifact
        self.model = model

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.face_detector = MTCNN(
            keep_all=True,
            device=self.device
        )

        self.transform = DeepfakeDataset.create_transform()

    # Create artifact directories.
    def create_artifact_directories(self):

        self.prediction_config.artifact_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.prediction_config.extracted_frames_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.prediction_config.detected_faces_directory.mkdir(
            parents=True,
            exist_ok=True
        )

    # Load trained model.
    def load_trained_model(self):

        self.model.load_state_dict(
            torch.load(
                self.model_training_artifact.best_model_file_path,
                map_location=self.device
            )
        )

        self.model.to(self.device)
        self.model.eval()
        logging.info("Best trained model loaded successfully.")
        
        # Calculate uniformly sampled frame indices.
    def calculate_frame_indices(
        self,
        total_frames,
        required_frames
    ):

        if total_frames <= required_frames:
            return list(range(total_frames))

        interval = total_frames / required_frames

        frame_indices = []

        for frame_number in range(required_frames):

            frame_indices.append(
                int(frame_number * interval)
            )

        return frame_indices

    # Extract frames from input video.
    def extract_frames(self,video_path: Path,required_frames: int):

        video_capture = cv2.VideoCapture(str(video_path))

        total_frames = int(
            video_capture.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        frame_indices = self.calculate_frame_indices(
            total_frames=total_frames,
            required_frames=required_frames
        )

        extracted_frame_paths = []

        for frame_number, frame_index in enumerate(frame_indices):

            video_capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_index
            )

            success, frame = video_capture.read()
            if not success:
                continue

            frame_name = (f"frame_{frame_number + 1:04d}.jpg")

            frame_path = (
                self.prediction_config.extracted_frames_directory /
                frame_name
            )

            cv2.imwrite(str(frame_path),frame)

            extracted_frame_paths.append(frame_path)

        video_capture.release()
        logging.info(f"{len(extracted_frame_paths)} frames extracted.")
        
        return extracted_frame_paths
    
        # Detect the largest face from an image.
    def detect_face(self,image):
        bounding_boxes, probabilities = self.face_detector.detect(image)
        if bounding_boxes is None:
            return None

        valid_faces = []
        for bounding_box, probability in zip(bounding_boxes,probabilities):

            if probability < 0.95:
                continue

            x1, y1, x2, y2 = bounding_box
            face_area = ((x2 - x1) *(y2 - y1))
            valid_faces.append((face_area,bounding_box))

        if len(valid_faces) == 0:
            return None

        valid_faces.sort(
            key=lambda face: face[0],
            reverse=True
        )

        return valid_faces[0][1]

    # Crop detected face.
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

        return image[y1:y2,x1:x2]

    # Detect faces from extracted frames.
    def detect_faces(self,frame_path_list):

        detected_face_paths = []
        for frame_path in frame_path_list:

            image = cv2.imread(str(frame_path))
            if image is None:
                continue

            rgb_image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )
            pil_image = Image.fromarray(rgb_image)
            bounding_box = self.detect_face(pil_image)
            if bounding_box is None:
                continue

            cropped_face = self.crop_face(
                image=image,
                bounding_box=bounding_box
            )

            face_path = (
                self.prediction_config.detected_faces_directory /
                frame_path.name
            )

            cv2.imwrite(str(face_path),cropped_face)
            detected_face_paths.append(face_path)

        logging.info(f"{len(detected_face_paths)} faces detected.")

        return detected_face_paths

        # Create model input tensor.
    def create_input_tensor(self,face_path_list):
        transformed_faces = []
        for face_path in sorted(face_path_list):

            image = Image.open(face_path).convert("RGB")
            image = self.transform(image)
            transformed_faces.append(image)

        if len(transformed_faces) == 0:
            raise ValueError("No face detected from input video.")

        # sequence_length = 32
        sequence_length = self.model.sequence_length
        while len(transformed_faces) < sequence_length:
            transformed_faces.append(transformed_faces[-1].clone())

        transformed_faces = transformed_faces[:sequence_length]
        input_tensor = torch.stack(transformed_faces)
        input_tensor = input_tensor.unsqueeze(0)

        return input_tensor.to(self.device)

    # Predict video class.
    def predict(self,input_tensor):

        with torch.no_grad():
            prediction = self.model(input_tensor)
            probability = torch.softmax(prediction,dim=1)
            predicted_class = torch.argmax(probability,dim=1).item()
            prediction_probability = probability[0,predicted_class].item()

        if predicted_class == 1:
            predicted_label = "Deepfake"
        else:
            predicted_label = "Original"

        logging.info(f"Prediction : {predicted_label}")
        logging.info(f"Probability : {prediction_probability:.4f}")

        return (
            predicted_label,
            prediction_probability
        )

    # Save prediction result.
    def save_prediction(self,predicted_label,prediction_probability):

        prediction_result = {
            "prediction": predicted_label,
            "probability": round(prediction_probability,4)
        }

        with open(
            self.prediction_config.prediction_result_file_path,
            "w",encoding="utf-8") as json_file:

            json.dump(
                prediction_result,
                json_file,
                indent=4
            )
            
    # Execute complete prediction pipeline.
    def initiate_prediction(self,video_path: Path,sequence_length: int) -> PredictionArtifact:
        try:
            logging.info("Prediction started.")
            self.create_artifact_directories()
            self.load_trained_model()
            frame_path_list = self.extract_frames(
                video_path=video_path,
                required_frames=sequence_length
            )
            face_path_list = self.detect_faces(frame_path_list)
            input_tensor = self.create_input_tensor(face_path_list)
            (
                predicted_label,
                prediction_probability
            ) = self.predict(
                input_tensor
            )
            self.save_prediction(
                predicted_label=predicted_label,
                prediction_probability=prediction_probability
            )
            logging.info("Prediction completed.")

            return PredictionArtifact(
                artifact_directory=self.prediction_config.artifact_directory,
                extracted_frames_directory=self.prediction_config.extracted_frames_directory,
                detected_faces_directory=self.prediction_config.detected_faces_directory,
                prediction_result_file_path=self.prediction_config.prediction_result_file_path,
                best_model_file_path=self.model_training_artifact.best_model_file_path,
                input_video_path=video_path,
                predicted_class=predicted_label,
                prediction_probability=prediction_probability
            )

        except Exception as error:
            raise CustomException(error, sys)