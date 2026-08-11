import math
import torch
import torch.nn as nn
import timm

from src.logger.logger import logging
from src.transformer.transformer import DeepfakeTransformer

class DeepfakeModel(nn.Module):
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
        classifier_output_dim:int
    ):
        super().__init__()

        # what is inside the image
        self.backbone = timm.create_model(
            model_name=efficientnet_model_name,
            pretrained=False, # i used false because of i load the Imagenet weights present in local
            num_classes=0
        )

        # how all frame are related to each other
        self.transformer = DeepfakeTransformer(
            input_dim=feature_dimension,
            embed_dim=transformer_embedding_dimension,
            max_seq_length=transformer_max_seq_length,
            num_heads=transformer_number_of_heads,
            num_layers=transformer_number_of_layers,
            expansion_factor=transformer_expansion_factor,
            dropout=transformer_dropout
        )

        # Temporal Attention
        # Operates on transformer OUTPUT dim. Trained FROM SCRATCH.
        self.temporal_attention = nn.Sequential(
            nn.Linear(transformer_embedding_dimension, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Softmax(dim=1)
        )

        # Classifier 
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
            nn.Linear(classifier_hidden_dim_2 // 2, classifier_output_dim)
        )

    # Load backbone weights from a given file path.
    def load_backbone_weights(self, weight_file_path):
        state_dict = torch.load(weight_file_path, map_location="cpu")
        self.backbone.load_state_dict(state_dict)

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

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

    # done debuge
    def apply_finetuning_strategy(self, finetune_last_percent: float = 25.0):
        # Step 1: freeze the entire backbone.
        self.freeze_backbone()
        # Step 2: unfreeze the tail of the backbone.
        frozen, unfrozen = self.unfreeze_last_percent(finetune_last_percent)
        return frozen, unfrozen
    
    def get_parameter_groups(self,backbone_lr: float,main_lr: float,weight_decay: float = 1e-5):
        # Collect trainable backbone params (the unfrozen tail).
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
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

    # Extract EfficientNet features from every frame.
    def extract_frame_features(self, x):
        batch_size, sequence_length, channels, height, width = x.shape
        x = x.view(batch_size * sequence_length, channels, height, width)
        x = self.backbone(x)
        x = x.view(batch_size, sequence_length, -1)
        return x

    def extract_face_embedding(self, single_face: torch.Tensor) -> torch.Tensor:
        # single_face: (B, C, H, W) → add sequence dim → (B, 1, C, H, W)
        x = single_face.unsqueeze(1)
        features = self.extract_frame_features(x)          # (B, 1, 1792)
        transformer_out = self.transformer(features)        # (B, 1, 512)
        embedding = transformer_out.squeeze(1)              # (B, 512)
        return embedding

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

    # Inference-only: identical computation but also returns temporal attention weights. ──
    # forward() is kept untouched so training behavior is not affected in any way.
    # Returns:
    #   logits          – same tensor forward() returns, shape (B, 1)
    #   attn_weights    – temporal attention weights, shape (B, seq_len, 1)
    #                     squeeze to (seq_len,) for a single-sample inference call.
    def forward_with_attention(self, x):
        frame_features      = self.extract_frame_features(x)          # (B, seq, 1792)
        transformer_features = self.transformer(frame_features)        # (B, seq, 512)
        attn_weights        = self.temporal_attention(transformer_features)  # (B, seq, 1)
        aggregated_features = torch.sum(transformer_features * attn_weights, dim=1)  # (B, 512)
        logits              = self.classifier(aggregated_features)     # (B, 1)
        return logits, attn_weights                                    # (B, 1), (B, seq, 1)