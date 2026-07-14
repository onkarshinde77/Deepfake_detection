import math
import torch
import torch.nn as nn
import timm

from src.transformer.transformer import DeepfakeTransformer


class DeepfakeModel(nn.Module):
    # Initialize complete Deepfake Detection model.
    #
    # Fine-tuning strategy
    # ────────────────────
    # • EfficientNet-B4 is loaded with pretrained ImageNet weights.
    # • Early layers are frozen (require_grad = False).
    # • The last `finetune_last_percent`% of backbone parameters are unfrozen
    #   and trained with a small learning rate (backbone_lr).
    # • Linear projection (1792 → 512), Transformer, Temporal Attention, and
    #   Classifier are always trained from scratch with the main learning rate.

    def __init__(
        self,
        efficientnet_model_name: str,
        feature_dimension: int,             # EfficientNet output dim (1792)
        transformer_embedding_dimension: int,
        transformer_max_seq_length: int,
        transformer_number_of_heads: int,
        transformer_number_of_layers: int,
        transformer_expansion_factor: int,
        transformer_dropout: float,
        classifier_hidden_dim_1: int,
        classifier_hidden_dim_2: int,
        number_of_classes: int
    ):
        super().__init__()

        # ── Backbone ──────────────────────────────────────────────────────────
        # Initialize EfficientNet-B4 WITHOUT downloading weights.
        # Weights are always loaded explicitly from the artifact path
        # via load_backbone_weights() — never via timm's built-in download.
        self.backbone = timm.create_model(
            model_name=efficientnet_model_name,
            pretrained=False,
            num_classes=0
        )

        # ── Transformer ───────────────────────────────────────────────────────
        # InputEmbedding inside DeepfakeTransformer handles:
        #   feature_dimension (1792) → transformer_embedding_dimension (512)
        # This Linear projection is trained FROM SCRATCH.
        self.transformer = DeepfakeTransformer(
            input_dim=feature_dimension,
            embed_dim=transformer_embedding_dimension,
            max_seq_length=transformer_max_seq_length,
            num_heads=transformer_number_of_heads,
            num_layers=transformer_number_of_layers,
            expansion_factor=transformer_expansion_factor,
            dropout=transformer_dropout
        )

        # ── Temporal Attention ────────────────────────────────────────────────
        # Operates on transformer OUTPUT dim. Trained FROM SCRATCH.
        self.temporal_attention = nn.Sequential(
            nn.Linear(transformer_embedding_dimension, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Softmax(dim=1)
        )

        # ── Classifier ────────────────────────────────────────────────────────
        # Operates on transformer OUTPUT dim. Trained FROM SCRATCH.
        self.classifier = nn.Sequential(
            nn.Linear(transformer_embedding_dimension, classifier_hidden_dim_1),
            nn.BatchNorm1d(classifier_hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(transformer_dropout),
            nn.Linear(classifier_hidden_dim_1, classifier_hidden_dim_2),
            nn.BatchNorm1d(classifier_hidden_dim_2),
            nn.ReLU(),
            nn.Dropout(transformer_dropout),
            nn.Linear(classifier_hidden_dim_2, classifier_hidden_dim_2 // 2),
            nn.BatchNorm1d(classifier_hidden_dim_2 // 2),
            nn.ReLU(),
            nn.Dropout(transformer_dropout * 0.5),
            nn.Linear(classifier_hidden_dim_2 // 2, number_of_classes)
        )

    # Load backbone weights from a given file path.
    def load_backbone_weights(self, weight_file_path):
        state_dict = torch.load(weight_file_path, map_location="cpu")
        self.backbone.load_state_dict(state_dict)

    # ─────────────────────────────────────────────────────────────────────────
    # FREEZE ALL backbone layers.
    # Call this first so every param starts frozen.
    # ─────────────────────────────────────────────────────────────────────────
    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    # ─────────────────────────────────────────────────────────────────────────
    # UNFREEZE the last `percent`% of backbone parameters.
    #
    # Algorithm
    # ─────────
    # 1. Collect all backbone parameter tensors in forward order.
    # 2. Calculate the split index: the first N parameters stay frozen;
    #    every parameter from split_index onward is unfrozen.
    # 3. percent = 25.0 means the last 25 % of params are fine-tunable.
    #
    # Why parameter-count rather than layer-count?
    #   EfficientNet-B4's layers are not uniform in size, so "last 25 %
    #   of layers" would thaw far fewer parameters than intended.
    #   Using parameter-count gives a more accurate interpretation.
    # ─────────────────────────────────────────────────────────────────────────
    def unfreeze_last_percent(self, percent: float = 25.0):
        all_params = list(self.backbone.parameters())
        total = len(all_params)
        # number of params to keep FROZEN
        freeze_count = math.ceil(total * (1.0 - percent / 100.0))

        frozen = 0
        unfrozen = 0
        for idx, param in enumerate(all_params):
            if idx < freeze_count:
                param.requires_grad = False
                frozen += 1
            else:
                param.requires_grad = True
                unfrozen += 1

        return frozen, unfrozen

    # ─────────────────────────────────────────────────────────────────────────
    # Apply the full fine-tuning strategy in one call:
    #   1. Freeze all backbone layers.
    #   2. Unfreeze the last `percent`% of backbone parameters.
    #
    # Transformer, Temporal Attention, and Classifier always remain trainable
    # (they are random-initialized → their requires_grad is already True).
    # ─────────────────────────────────────────────────────────────────────────
    def apply_finetuning_strategy(self, finetune_last_percent: float = 25.0):
        # Step 1: freeze the entire backbone.
        self.freeze_backbone()

        # Step 2: unfreeze the tail of the backbone.
        frozen, unfrozen = self.unfreeze_last_percent(finetune_last_percent)

        return frozen, unfrozen

    # ─────────────────────────────────────────────────────────────────────────
    # Return named parameter groups for the optimizer so that:
    #   • backbone_fine_tuned  → uses a small learning rate (backbone_lr)
    #   • scratch_components   → uses the main learning rate
    #
    # Parameters
    # ──────────
    # backbone_lr  : learning rate for the unfrozen backbone tail
    # main_lr      : learning rate for Transformer, TemporalAttention,
    #                and Classifier
    # weight_decay : applied to all groups
    # ─────────────────────────────────────────────────────────────────────────
    def get_parameter_groups(
        self,
        backbone_lr: float,
        main_lr: float,
        weight_decay: float = 1e-5
    ):
        # Collect trainable backbone params (the unfrozen tail).
        backbone_params = [
            p for p in self.backbone.parameters() if p.requires_grad
        ]

        # Collect all scratch-trained component params.
        scratch_params = (
            list(self.transformer.parameters()) +
            list(self.temporal_attention.parameters()) +
            list(self.classifier.parameters())
        )

        return [
            {
                "name": "backbone_finetune",
                "params": backbone_params,
                "lr": backbone_lr,
                "weight_decay": weight_decay
            },
            {
                "name": "scratch_components",
                "params": scratch_params,
                "lr": main_lr,
                "weight_decay": weight_decay
            }
        ]

    # ─────────────────────────────────────────────────────────────────────────
    # Extract EfficientNet features from every frame.
    def extract_frame_features(self, x):
        batch_size, sequence_length, channels, height, width = x.shape
        x = x.view(batch_size * sequence_length, channels, height, width)
        x = self.backbone(x)
        x = x.view(batch_size, sequence_length, -1)
        return x

    # ─────────────────────────────────────────────────────────────────────────
    # Extract embeddings from cropped faces for downstream use.
    # Input  : single_face  (B, C, H, W)  — batch of face crops
    # Output : embeddings   (B, embed_dim) — projected Transformer embeddings
    #
    # Unlike the full forward pass, this runs each face as a sequence of
    # length 1 so it can be used at inference time when you only have a
    # single cropped face (not a full video sequence).
    # ─────────────────────────────────────────────────────────────────────────
    def extract_face_embedding(self, single_face: torch.Tensor) -> torch.Tensor:
        # single_face: (B, C, H, W) → add sequence dim → (B, 1, C, H, W)
        x = single_face.unsqueeze(1)
        features = self.extract_frame_features(x)          # (B, 1, 1792)
        transformer_out = self.transformer(features)        # (B, 1, 512)
        embedding = transformer_out.squeeze(1)              # (B, 512)
        return embedding

    # ─────────────────────────────────────────────────────────────────────────
    # Aggregate temporal features using attention.
    def aggregate_temporal_features(self, transformer_features):
        temporal_weights = self.temporal_attention(transformer_features)
        aggregated_features = torch.sum(transformer_features * temporal_weights, dim=1)
        return aggregated_features

    # Execute forward propagation.
    def forward(self, x):
        frame_features = self.extract_frame_features(x)
        # print("Frame Features:", frame_features.shape)
        transformer_features = self.transformer(frame_features)
        # print("Transformer Features:", transformer_features.shape)
        aggregated_features = self.aggregate_temporal_features(transformer_features)
        logits = self.classifier(aggregated_features)
        return logits