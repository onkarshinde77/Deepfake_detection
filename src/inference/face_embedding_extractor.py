"""
face_embedding_extractor.py
────────────────────────────────────────────────────────────────────────────────
Utility that loads the fine-tuned DeepfakeModel and generates embeddings for
cropped face images.

Usage example
─────────────
    from src.inference.face_embedding_extractor import FaceEmbeddingExtractor

    extractor = FaceEmbeddingExtractor(
        model_path="artifacts/model_training/trained_model/best_model.pth"
    )

    # Single face image (PIL or numpy)
    embedding = extractor.extract_from_path("path/to/face_crop.jpg")
    # → torch.Tensor of shape (512,)

    # Batch of face image paths
    embeddings = extractor.extract_from_paths(["face1.jpg", "face2.jpg"])
    # → torch.Tensor of shape (N, 512)

    # From a pre-loaded torch.Tensor (B, C, H, W) already normalized
    embeddings = extractor.extract_from_tensor(face_tensor)
    # → torch.Tensor of shape (B, 512)
"""

import sys
from pathlib import Path
from typing import List, Union

import torch
import torchvision.transforms as T
from PIL import Image

from src.model.deepfake_model import DeepfakeModel
from src.config.configuration import ConfigurationManager
from src.logger.logger import logging
from src.exception.exception import CustomException


# ─────────────────────────────────────────────────────────────────────────────
# Default image pre-processing transform (identical to training pipeline).
# ─────────────────────────────────────────────────────────────────────────────
def _default_transform(image_size: int = 380) -> T.Compose:
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],   # ImageNet statistics
            std=[0.229, 0.224, 0.225]
        )
    ])


class FaceEmbeddingExtractor:
    """
    Load the fine-tuned DeepfakeModel from disk and extract face embeddings.

    The embedding is the output of the Transformer encoder BEFORE the
    Classifier head, giving a rich 512-dimensional representation of
    each face crop. These embeddings can be used for:
      - Similarity / clustering analysis
      - Downstream classifiers
      - Feature visualization (t-SNE / UMAP)
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        device: str = "auto",
        image_size: int = 380
    ):
        """
        Parameters
        ──────────
        model_path : path to the saved best_model.pth (state_dict)
        device     : "auto" → uses CUDA if available, else CPU
        image_size : face crop size (must match training; default 380)
        """
        try:
            self.image_size = image_size
            self.transform = _default_transform(image_size)

            # ── Device ───────────────────────────────────────────────────────
            if device == "auto":
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self.device = torch.device(device)

            logging.info(f"FaceEmbeddingExtractor: using device {self.device}")

            # ── Build model from config ───────────────────────────────────────
            config_manager = ConfigurationManager()
            cfg = config_manager.get_model_preparation_config()

            self.model = DeepfakeModel(
                efficientnet_model_name=cfg.efficientnet_model_name,
                feature_dimension=cfg.feature_dimension,
                transformer_embedding_dimension=cfg.transformer_embedding_dimension,
                transformer_max_seq_length=cfg.transformer_max_seq_length,
                transformer_number_of_heads=cfg.transformer_number_of_heads,
                transformer_number_of_layers=cfg.transformer_number_of_layers,
                transformer_expansion_factor=cfg.transformer_expansion_factor,
                transformer_dropout=cfg.transformer_dropout,
                classifier_hidden_dim_1=cfg.classifier_hidden_dim_1,
                classifier_hidden_dim_2=cfg.classifier_hidden_dim_2,
                number_of_classes=cfg.number_of_classes
            )

            # ── Load trained weights ──────────────────────────────────────────
            model_path = Path(model_path)
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Model file not found: {model_path}\n"
                    "Run the training pipeline first to generate best_model.pth."
                )

            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()

            logging.info(
                f"FaceEmbeddingExtractor: loaded fine-tuned model from {model_path}"
            )

        except Exception as error:
            raise CustomException(error, sys)

    # ─────────────────────────────────────────────────────────────────────────
    # Extract a 512-dim embedding from a single image file path.
    # ─────────────────────────────────────────────────────────────────────────
    def extract_from_path(self, image_path: Union[str, Path]) -> torch.Tensor:
        """
        Parameters
        ──────────
        image_path : path to a face-crop image (any PIL-readable format)

        Returns
        ───────
        embedding : torch.Tensor of shape (512,) on CPU
        """
        try:
            image = Image.open(image_path).convert("RGB")
            tensor = self.transform(image).unsqueeze(0)   # (1, C, H, W)
            return self._run_embedding(tensor).squeeze(0)  # (512,)
        except Exception as error:
            raise CustomException(error, sys)

    # ─────────────────────────────────────────────────────────────────────────
    # Extract 512-dim embeddings from a list of image file paths (batched).
    # ─────────────────────────────────────────────────────────────────────────
    def extract_from_paths(
        self,
        image_paths: List[Union[str, Path]]
    ) -> torch.Tensor:
        """
        Parameters
        ──────────
        image_paths : list of face-crop image paths

        Returns
        ───────
        embeddings : torch.Tensor of shape (N, 512) on CPU
        """
        try:
            tensors = []
            for p in image_paths:
                image = Image.open(p).convert("RGB")
                tensors.append(self.transform(image))
            batch = torch.stack(tensors, dim=0)   # (N, C, H, W)
            return self._run_embedding(batch)       # (N, 512)
        except Exception as error:
            raise CustomException(error, sys)

    # ─────────────────────────────────────────────────────────────────────────
    # Extract 512-dim embeddings from a pre-loaded normalized tensor.
    # ─────────────────────────────────────────────────────────────────────────
    def extract_from_tensor(self, face_tensor: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ──────────
        face_tensor : (B, C, H, W) float tensor, already normalized

        Returns
        ───────
        embeddings : torch.Tensor of shape (B, 512) on CPU
        """
        try:
            return self._run_embedding(face_tensor)
        except Exception as error:
            raise CustomException(error, sys)

    # ─────────────────────────────────────────────────────────────────────────
    # Internal: run the backbone + transformer to get (B, 512) embeddings.
    # ─────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _run_embedding(self, face_tensor: torch.Tensor) -> torch.Tensor:
        face_tensor = face_tensor.to(self.device)
        embeddings = self.model.extract_face_embedding(face_tensor)  # (B, 512)
        return embeddings.cpu()


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke-test: python -m src.inference.face_embedding_extractor
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract face embeddings from images.")
    parser.add_argument(
        "--model",
        type=str,
        default="artifacts/model_training/trained_model/best_model.pth",
        help="Path to the trained model (best_model.pth)"
    )
    parser.add_argument(
        "--images",
        nargs="+",
        required=True,
        help="One or more paths to cropped face images"
    )
    args = parser.parse_args()

    extractor = FaceEmbeddingExtractor(model_path=args.model)
    embeddings = extractor.extract_from_paths(args.images)
    print(f"Extracted embeddings shape: {embeddings.shape}")
    print(f"Embedding vector (first face, first 10 dims): {embeddings[0, :10]}")
