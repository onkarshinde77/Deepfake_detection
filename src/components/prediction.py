import json
import sys
import base64
import io
import time
from pathlib import Path
import cv2
import torch
import torchvision.transforms as transforms
from insightface.app import FaceAnalysis
from PIL import Image

from src.logger.logger import logging
from src.exception.exception import CustomException
from src.entity.config_entity import PredictionConfig
from src.entity.artifact_entity import PredictionArtifact

class Prediction:
    def __init__(self,prediction_config: PredictionConfig,model):
        self.prediction_config = prediction_config
        self.model = model
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        
        # Create directories and load model weights once during initialization
        self.create_artifact_directories()
        self.load_trained_model()

        # Use InsightFace (buffalo_l) — matches the training face detection pipeline exactly.
        # During training, faces were cropped and resized to face_output_size using InsightFace.
        self.face_app = FaceAnalysis(
            name="buffalo_l",
            root=self.prediction_config.face_model_artifact_dir
        )
        logging.info(f"face_model_artifact_dir for prediction : {self.prediction_config.face_model_artifact_dir}")
        ctx_id = 0 if torch.cuda.is_available() else -1
        self.face_app.prepare(ctx_id=ctx_id, det_size=(640, 640))
        logging.info(f"InsightFace detector initialised (ctx_id={ctx_id}).")

        # Build the same transform used at training/validation time (dataset.py create_transform).
        # Training pipeline: ToPILImage → Resize(image_size) → ToTensor → Normalize
        # At prediction time frames are already RGB PIL images, so ToPILImage() is not needed.
        self.transform = transforms.Compose([
            transforms.Resize((
                self.prediction_config.image_size,
                self.prediction_config.image_size
            )),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        logging.info(
            f"Prediction transform: Resize({self.prediction_config.image_size}) "
            f"→ ToTensor → Normalize(ImageNet stats)."
        )

    # Create base artifact directory.
    def create_artifact_directories(self):
        self.prediction_config.artifact_directory.mkdir(parents=True,exist_ok=True)

    # Get a unique directory for each prediction (e.g., pred_01, pred_02)
    def get_next_prediction_dir(self) -> Path:
        base_dir = self.prediction_config.artifact_directory
        counter = 1
        while True:
            pred_dir = base_dir / f"pred_{counter:02d}"
            if not pred_dir.exists():
                pred_dir.mkdir(parents=True, exist_ok=True)
                return pred_dir
            counter += 1

    # Load trained model weights.
    def load_trained_model(self):
        best_model_path = self.prediction_config.best_model_file_path

        if not best_model_path.exists():
            raise FileNotFoundError(
                f"Best model file not found at: {best_model_path}. Please check the train model Path."
            )

        self.model.load_state_dict(
            torch.load(
                best_model_path,
                map_location=self.device,
                weights_only=True
            )
        )

        self.model.to(self.device)
        self.model.eval()
        logging.info(f"Best trained model loaded from: {best_model_path}")

    # Calculate uniformly sampled frame indices.
    def calculate_frame_indices(self,total_frames,required_frames):
        # required frame is 32
        if total_frames <= required_frames:
            return list(range(total_frames))

        interval = total_frames / required_frames
        frame_indices = []

        for frame_number in range(required_frames):
            frame_indices.append(int(frame_number * interval))

        return frame_indices

    # Extract frames from input video.
    def extract_frames(self, video_path: Path, required_frames: int, extracted_frames_dir: Path):
        video_capture = cv2.VideoCapture(str(video_path))
        total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))

        frame_indices = self.calculate_frame_indices(
            total_frames=total_frames,
            required_frames=required_frames
        )

        extracted_frame_paths = []
        for frame_number, frame_index in enumerate(frame_indices):

            video_capture.set(cv2.CAP_PROP_POS_FRAMES,frame_index)
            success, frame = video_capture.read()
            if not success:
                continue

            frame_name = (f"frame_{frame_number + 1:04d}.jpg")
            frame_path = (extracted_frames_dir / frame_name)

            cv2.imwrite(str(frame_path), frame)
            extracted_frame_paths.append(frame_path)

        video_capture.release()
        logging.info(f"{len(extracted_frame_paths)} frames extracted.")

        return extracted_frame_paths

    # Detect and crop the largest face from a BGR image using InsightFace.
    # Matches training pipeline: insightface buffalo_l → select_largest_face → crop+resize to face_output_size.
    def detect_and_crop_face(self, bgr_image):
        detections = self.face_app.get(bgr_image)
        if not detections:
            return None

        # Filter by minimum confidence and select largest face (matches face_detection.py).
        valid_faces = []
        for face in detections:
            if face.det_score < 0.60:   # minimum_face_confidence from schema.yaml
                continue
            x1, y1, x2, y2 = (
                int(face.bbox[0]), int(face.bbox[1]),
                int(face.bbox[2]), int(face.bbox[3])
            )
            face_area = (x2 - x1) * (y2 - y1)
            if face_area > 0:
                valid_faces.append((face_area, (x1, y1, x2, y2)))

        if not valid_faces:
            return None

        # Select the largest face (matches select_largest_face: true in schema.yaml).
        valid_faces.sort(key=lambda f: f[0], reverse=True)
        x1, y1, x2, y2 = valid_faces[0][1]

        # Clamp to image boundaries.
        height, width = bgr_image.shape[:2]
        x1 = max(x1, 0)
        y1 = max(y1, 0)
        x2 = min(x2, width)
        y2 = min(y2, height)

        cropped_face = bgr_image[y1:y2, x1:x2]

        # Resize to face_output_size × face_output_size — matches crop_and_resize_face() in face_detection.py.
        output_size = self.prediction_config.face_output_size
        resized_face = cv2.resize(
            cropped_face,
            (output_size, output_size),
            interpolation=cv2.INTER_LANCZOS4
        )

        return resized_face

    # Detect faces from extracted frames and save them.
    def detect_faces(self, frame_path_list, detected_faces_dir: Path):
        detected_face_paths = []

        for frame_path in frame_path_list:
            bgr_image = cv2.imread(str(frame_path))
            if bgr_image is None:
                continue

            face_bgr = self.detect_and_crop_face(bgr_image)
            if face_bgr is None:
                logging.debug(f"No face detected in frame: {frame_path.name}. Skipping.")
                continue

            face_path = (
                detected_faces_dir /
                frame_path.name
            )

            cv2.imwrite(str(face_path), face_bgr)
            detected_face_paths.append(face_path)

        logging.info(f"{len(detected_face_paths)} faces detected.")
        return detected_face_paths

    # Create model input tensor from detected face images.
    # Matches dataset.py read_video_frames → pad_or_sample_frames → stack.
    def create_input_tensor(self, face_path_list, sequence_length: int):
        transformed_faces = []

        for face_path in sorted(face_path_list):
            # Load as BGR (cv2), convert to RGB, then to PIL — matches dataset.py read_video_frames.
            bgr_image = cv2.imread(str(face_path))
            if bgr_image is None:
                continue
            rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_image)
            transformed = self.transform(pil_image)
            transformed_faces.append(transformed)

        if len(transformed_faces) == 0:
            raise ValueError("No face detected from input video.")

        # Pad by repeating the last frame if fewer than sequence_length frames — matches pad_or_sample_frames().
        while len(transformed_faces) < sequence_length:
            transformed_faces.append(transformed_faces[-1].clone())

        transformed_faces = transformed_faces[:sequence_length]
        input_tensor = torch.stack(transformed_faces)   # [sequence_length, C, H, W]
        input_tensor = input_tensor.unsqueeze(0)        # [1, sequence_length, C, H, W]

        return input_tensor.to(self.device)

    # Predict video class.
    # The model was trained with BCEWithLogitsLoss (output dim = 1, label: 1=deepfake, 0=original).
    def predict(self, input_tensor):

        with torch.no_grad():
            logit = self.model(input_tensor)            # shape: [1, 1]
            probability = torch.sigmoid(logit).item()  # probability of deepfake (class 1)

        if probability >= 0.5:
            predicted_label = "Deepfake"
            prediction_probability = probability
        else:
            predicted_label = "Original"
            prediction_probability = 1.0 - probability

        logging.info(f"Prediction : {predicted_label}")
        logging.info(f"Confidence : {prediction_probability:.4f}")

        return (
            predicted_label,
            prediction_probability
        )

    # Save prediction result as JSON.
    def save_prediction(self, predicted_label, prediction_probability, result_file_path: Path):

        prediction_result = {
            "prediction": predicted_label,
            "probability": round(prediction_probability, 4)
        }
        with open(result_file_path,"w", encoding="utf-8") as json_file:
            json.dump(prediction_result,json_file,indent=4)

    # Execute complete prediction pipeline.
    def initiate_prediction(self, video_path: Path) -> PredictionArtifact:
        try:
            logging.info("Prediction started.")
            sequence_length = self.prediction_config.sequence_length

            # Create unique prediction directory and subdirectories
            pred_dir = self.get_next_prediction_dir()
            extracted_frames_dir = pred_dir / "extracted_frames"
            detected_faces_dir = pred_dir / "detected_faces"
            result_file_path = pred_dir / "prediction_result.json"

            extracted_frames_dir.mkdir(parents=True, exist_ok=True)
            detected_faces_dir.mkdir(parents=True, exist_ok=True)

            frame_path_list = self.extract_frames(
                video_path=video_path,
                required_frames=sequence_length,
                extracted_frames_dir=extracted_frames_dir
            )
            face_path_list = self.detect_faces(
                frame_path_list=frame_path_list,
                detected_faces_dir=detected_faces_dir
            )
            input_tensor = self.create_input_tensor(
                face_path_list=face_path_list,
                sequence_length=sequence_length
            )

            (predicted_label,prediction_probability) = self.predict(input_tensor)

            self.save_prediction(
                predicted_label=predicted_label,
                prediction_probability=prediction_probability,
                result_file_path=result_file_path
            )
            logging.info(f"Prediction completed. Results saved in: {pred_dir}")

            return PredictionArtifact(
                artifact_directory=pred_dir,
                extracted_frames_directory=extracted_frames_dir,
                detected_faces_directory=detected_faces_dir,
                prediction_result_file_path=result_file_path,
                best_model_file_path=self.prediction_config.best_model_file_path,
                input_video_path=video_path,
                predicted_class=predicted_label,
                prediction_probability=prediction_probability
            )

        except Exception as error:
            raise CustomException(error, sys)

    # ── API-specific inference path ───────────────────────────────────────────────────────────
    # Differences from initiate_prediction():
    #   • Uses caller-supplied tmp_dir (API owns the lifecycle; cleanup is guaranteed by finally).
    #   • Calls forward_with_attention() → returns temporal attention weights for all 32 frames.
    #   • Maps attention weights → frame scores; top-5 frames get is_influential=True.
    #   • Top-5 face images are base64-encoded as JPEG thumbnails (no large-file storage).
    #   • Returns a plain dict — no PredictionArtifact, no JSON written to disk.
    #   • initiate_prediction() is completely unchanged.
    # ─────────────────────────────────────────────────────────────────────────────────────────
    def api_inference(self, video_path: Path, tmp_dir: Path) -> dict:
        try:
            t_start = time.perf_counter()
            sequence_length = self.prediction_config.sequence_length

            # Create working subdirectories inside the caller-controlled tmp_dir.
            extracted_frames_dir = tmp_dir / "frames"
            detected_faces_dir   = tmp_dir / "faces"
            extracted_frames_dir.mkdir(parents=True, exist_ok=True)
            detected_faces_dir.mkdir(parents=True, exist_ok=True)

            # ── Step 1: frame extraction ──────────────────────────────────────
            frame_path_list = self.extract_frames(
                video_path=video_path,
                required_frames=sequence_length,
                extracted_frames_dir=extracted_frames_dir,
            )
            frames_analyzed = len(frame_path_list)

            # Compute per-frame video timestamps so the UI can display them.
            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            frame_indices_raw = self.calculate_frame_indices(total_frames, sequence_length)
            # frame_indices_raw[i] is the absolute frame number that was sampled for position i.
            frame_timestamps = [
                round(idx / fps, 3) for idx in frame_indices_raw
            ]

            # ── Step 2: face detection ────────────────────────────────────────
            face_path_list = self.detect_faces(
                frame_path_list=frame_path_list,
                detected_faces_dir=detected_faces_dir,
            )
            faces_detected = len(face_path_list)

            if faces_detected == 0:
                raise ValueError(
                    "No faces were detected in the uploaded video. "
                    "Please upload a video with clearly visible faces."
                )

            # ── Step 3: build input tensor ────────────────────────────────────
            input_tensor = self.create_input_tensor(
                face_path_list=face_path_list,
                sequence_length=sequence_length,
            )

            # ── Step 4: model inference with attention ────────────────────────
            with torch.no_grad():
                logits, attn_weights = self.model.forward_with_attention(input_tensor)
                # logits:      (1, 1)
                # attn_weights:(1, seq_len, 1)
                deepfake_prob = torch.sigmoid(logits).item()   # P(deepfake)
                real_prob     = 1.0 - deepfake_prob

                # Temporal attention weights → (seq_len,) on CPU
                weights_cpu = attn_weights.squeeze().cpu().tolist()
                # Normalise to [0,1] range relative to the max weight (for display only).
                w_max = max(weights_cpu) if max(weights_cpu) > 0 else 1.0
                norm_weights = [w / w_max for w in weights_cpu]

            # ── Step 5: classification verdict ────────────────────────────────
            if deepfake_prob >= 0.5:
                prediction = "DEEPFAKE"
                confidence = deepfake_prob
            else:
                prediction = "REAL"
                confidence = real_prob

            # ── Step 6: map attention weights → per-frame scores ──────────────
            # norm_weights has one value per position in [0, sequence_length).
            # face_path_list may be shorter than sequence_length if some frames had no face;
            # we sort by filename (matches create_input_tensor sort order).
            sorted_face_paths = sorted(face_path_list)

            # Build a mapping: face_stem → position in the sorted list
            # e.g. "frame_0003" → index 2 in sorted_face_paths
            face_stem_to_pos = {p.stem: i for i, p in enumerate(sorted_face_paths)}

            # frame_path_list[i] corresponds to input position i (before padding).
            # Positions that had no detected face are skipped in face_path_list.
            frame_scores = []
            for frame_idx, frame_path in enumerate(frame_path_list):
                pos = face_stem_to_pos.get(frame_path.stem)
                score = norm_weights[pos] if pos is not None and pos < len(norm_weights) else 0.0
                # Raw deepfake-ness score: weight * deepfake_prob (scaled to 0-1)
                deepfake_frame_score = round(float(score) * deepfake_prob, 4)

                frame_scores.append({
                    "frame_index":   frame_idx,
                    "timestamp":     frame_timestamps[frame_idx] if frame_idx < len(frame_timestamps) else 0.0,
                    "score":         deepfake_frame_score,
                    "thumbnail":     None,           # filled for top-5 below
                    "is_influential": False,          # overridden for top-5 below
                })

            # ── Step 7: top-5 most influential frames (highest attention weight) ──
            # Sort by normalised attention weight descending and pick top 5.
            indexed_weights = []
            for frame_idx, frame_path in enumerate(frame_path_list):
                pos = face_stem_to_pos.get(frame_path.stem)
                w   = norm_weights[pos] if pos is not None and pos < len(norm_weights) else 0.0
                indexed_weights.append((w, frame_idx, frame_path))

            indexed_weights.sort(key=lambda t: t[0], reverse=True)
            top5 = indexed_weights[:5]
            top5_frame_indices = {fi for _, fi, _ in top5}

            THUMBNAIL_JPEG_QUALITY = 75   # good balance of size vs quality
            THUMBNAIL_MAX_PX       = 320  # max side length for thumbnail

            for _, frame_idx, face_path in top5:
                # Try to load the corresponding face crop for this frame.
                face_img = None
                if face_path.exists():
                    bgr = cv2.imread(str(face_path))
                    if bgr is not None:
                        # Resize keeping aspect ratio so payload stays small.
                        h, w = bgr.shape[:2]
                        scale = min(THUMBNAIL_MAX_PX / max(h, w), 1.0)
                        if scale < 1.0:
                            bgr = cv2.resize(
                                bgr,
                                (int(w * scale), int(h * scale)),
                                interpolation=cv2.INTER_AREA,
                            )
                        _, buf = cv2.imencode(
                            ".jpg", bgr,
                            [cv2.IMWRITE_JPEG_QUALITY, THUMBNAIL_JPEG_QUALITY]
                        )
                        face_img = "data:image/jpeg;base64," + base64.b64encode(buf).decode()

                # Patch the pre-built frame_scores entry.
                frame_scores[frame_idx]["thumbnail"]     = face_img
                frame_scores[frame_idx]["is_influential"] = True

            processing_time = round(time.perf_counter() - t_start, 3)

            logging.info(
                f"api_inference done | prediction={prediction} | "
                f"deepfake_prob={deepfake_prob:.4f} | "
                f"frames={frames_analyzed} | faces={faces_detected} | "
                f"time={processing_time}s"
            )

            return {
                "prediction":             prediction,
                "real_probability":       round(real_prob, 4),
                "deepfake_probability":   round(deepfake_prob, 4),
                "confidence":             round(confidence, 4),
                "frames_analyzed":        frames_analyzed,
                "faces_detected":         faces_detected,
                "processing_time_seconds": processing_time,
                "frame_scores":           frame_scores,
            }

        except Exception as error:
            raise CustomException(error, sys)