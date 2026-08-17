import sys
import torch
import timm

from src.exception.exception import CustomException

from torch.utils.data import DataLoader
from src.entity.config_entity import ModelPreparationConfig
from src.entity.artifact_entity import DatasetCreationArtifact, ModelPreparationArtifact
from src.model.dataset import DeepfakeDataset
from src.model.deepfake_model import DeepfakeModel


class ModelPreparation:
    # Initialize Model Preparation.
    def __init__(self,
        model_preparation_config: ModelPreparationConfig,
        dataset_creation_artifact: DatasetCreationArtifact = None
    ):
        self.model_preparation_config = model_preparation_config
        self.dataset_creation_artifact = dataset_creation_artifact

    # Create PyTorch dataset.
    def create_dataset(self, dataset_directory, training: bool):
        dataset = DeepfakeDataset(
            dataset_directory=dataset_directory, # (train,test,valid dir one by one in dataset_creation/dataset)
            image_size=self.model_preparation_config.image_size,
            sequence_length=self.model_preparation_config.sequence_length,
            deepfake_class_name=self.model_preparation_config.deepfake_class_name,
            training=training
        )
        return dataset

    # Create PyTorch DataLoader.
    def create_dataloader(self, dataset, shuffle: bool):
        dataloader = DataLoader(
            dataset=dataset,
            batch_size=self.model_preparation_config.batch_size,
            shuffle=shuffle,
            num_workers=self.model_preparation_config.number_of_workers,
            pin_memory=self.model_preparation_config.pin_memory # PyTorch allocates page-locked (pinned) memory, allowing faster transfer from CPU RAM to GPU VRAM.
        )
        return dataloader

    # Save or load EfficientNet backbone weights from artifact directory.
    # - If weight file already exists  → load from it  (no download).
    # - If weight file does not exist  → download via timm, save to artifact.
    def prepare_backbone_weights(self) -> None:
        weight_path = self.model_preparation_config.backbone_weight_file_path
        artifact_directory = self.model_preparation_config.artifact_directory
        downloaded_models_directory = self.model_preparation_config.downloaded_models_directory

        # Ensure directories exist.
        artifact_directory.mkdir(parents=True, exist_ok=True)
        downloaded_models_directory.mkdir(parents=True, exist_ok=True)

        if weight_path.exists():
            pass
        else:
            temp_backbone = timm.create_model(
                model_name=self.model_preparation_config.efficientnet_model_name,
                pretrained=True,
                num_classes=0
            )
            torch.save(temp_backbone.state_dict(), weight_path)
            del temp_backbone  # Release memory immediately.

    # Create complete DeepFake Detection model, load backbone weights,
    # and apply the EfficientNet-B4 fine-tuning strategy.
    # NOTE: Use this only during TRAINING — it loads ImageNet backbone weights
    # and applies the freeze/unfreeze strategy.
    def create_model(self) -> DeepfakeModel:
        # in this model object contains 4 step ->EfficientNetB4 + Transformer + Temporal Attention + Classifier
        model = DeepfakeModel(
            efficientnet_model_name=self.model_preparation_config.efficientnet_model_name,
            feature_dimension=self.model_preparation_config.feature_dimension,
            transformer_embedding_dimension=self.model_preparation_config.transformer_embedding_dimension,
            transformer_max_seq_length=self.model_preparation_config.transformer_max_seq_length,
            transformer_number_of_heads=self.model_preparation_config.transformer_number_of_heads,
            transformer_number_of_layers=self.model_preparation_config.transformer_number_of_layers,
            transformer_expansion_factor=self.model_preparation_config.transformer_expansion_factor,
            transformer_dropout=self.model_preparation_config.transformer_dropout,
            classifier_hidden_dim_1=self.model_preparation_config.classifier_hidden_dim_1,
            classifier_hidden_dim_2=self.model_preparation_config.classifier_hidden_dim_2,
            classifier_output_dim = self.model_preparation_config.classifier_output_dim
        )

        # Step A: Load pretrained EfficientNet-B4 weights
        weight_path = self.model_preparation_config.backbone_weight_file_path
        model.load_backbone_weights(weight_path)

        # Step B: Apply fine-tuning strategy 
        # 1. Freeze ALL backbone layers.
        # 2. Unfreeze the last `finetune_last_percent`% of backbone parameters.
        # 3. Transformer, Temporal Attention, and Classifier remain fully
        #    trainable (random-init → requires_grad=True already).
        finetune_percent = self.model_preparation_config.finetune_last_percent
        frozen_count, unfrozen_count = model.apply_finetuning_strategy(
            finetune_last_percent=finetune_percent
        )
        # total_backbone = frozen_count + unfrozen_count
        # # Count scratch-trained parameters (Transformer + Attention + Classifier).
        # # numel() means: Number of elements inside a tensor.
        # scratch_params = (
        #     sum(p.numel() for p in model.transformer.parameters()) +
        #     sum(p.numel() for p in model.temporal_attention.parameters()) +
        #     sum(p.numel() for p in model.classifier.parameters())
        # )

        # Step C: Attach efficient_backbone_lr so the optimizer builder can use it 
        # This avoids threading it through multiple function signatures.
        model.efficient_backbone_lr = self.model_preparation_config.efficient_backbone_lr # it can add itself this attribute
        return model

    # Build ONLY the model architecture for inference — NO weight loading, NO freeze strategy.
    # At inference time, Prediction.load_trained_model() loads best_model.pth which contains
    # the complete trained state dict (backbone + transformer + classifier). Loading ImageNet
    # weights here would be immediately overwritten and is therefore pure wasted work.
    def build_model_for_inference(self) -> DeepfakeModel:
        model = DeepfakeModel(
            efficientnet_model_name=self.model_preparation_config.efficientnet_model_name,
            feature_dimension=self.model_preparation_config.feature_dimension,
            transformer_embedding_dimension=self.model_preparation_config.transformer_embedding_dimension,
            transformer_max_seq_length=self.model_preparation_config.transformer_max_seq_length,
            transformer_number_of_heads=self.model_preparation_config.transformer_number_of_heads,
            transformer_number_of_layers=self.model_preparation_config.transformer_number_of_layers,
            transformer_expansion_factor=self.model_preparation_config.transformer_expansion_factor,
            transformer_dropout=self.model_preparation_config.transformer_dropout,
            classifier_hidden_dim_1=self.model_preparation_config.classifier_hidden_dim_1,
            classifier_hidden_dim_2=self.model_preparation_config.classifier_hidden_dim_2,
            classifier_output_dim=self.model_preparation_config.classifier_output_dim
        )
        return model

    # Prepare datasets, dataloaders and model.
    def prepare_model(self):
        try:
            # Step 1: Ensure backbone weights are available in artifact.
            self.prepare_backbone_weights()
            
            # Step 2: Build datasets.
            train_dataset = self.create_dataset(
                dataset_directory=self.dataset_creation_artifact.train_directory,
                training=True
            )
            validation_dataset = self.create_dataset(
                dataset_directory=self.dataset_creation_artifact.validation_directory,
                training=False
            )
            test_dataset = self.create_dataset(
                dataset_directory=self.dataset_creation_artifact.test_directory,
                training=False
            )

            # Step 3: Build dataloaders.
            train_dataloader = self.create_dataloader(
                dataset=train_dataset,
                shuffle=self.model_preparation_config.shuffle_training_data
            )
            validation_dataloader = self.create_dataloader(
                dataset=validation_dataset,
                shuffle=False
            )
            test_dataloader = self.create_dataloader(
                dataset=test_dataset,
                shuffle=False
            )

            # Step 4: Build model and load backbone weights from artifact.
            model = self.create_model()

            model_preparation_artifact = ModelPreparationArtifact(
                artifact_directory=self.model_preparation_config.artifact_directory,
                backbone_weight_file_path=self.model_preparation_config.backbone_weight_file_path
            )

            return (
                train_dataloader,
                validation_dataloader,
                test_dataloader,
                model,
                model_preparation_artifact
            )

        except Exception as error:
            raise CustomException(error, sys)