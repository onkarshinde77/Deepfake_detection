import sys

from torch.utils.data import DataLoader

from src.logger.logger import logging
from src.exception.exception import CustomException

from src.entity.config_entity import ModelPreparationConfig
from src.entity.artifact_entity import DatasetCreationArtifact

from src.model.dataset import DeepfakeDataset
from src.model.deepfake_model import DeepfakeModel


class ModelPreparation:

    # Initialize Model Preparation.
    def __init__(self,
        model_preparation_config: ModelPreparationConfig,
        dataset_creation_artifact: DatasetCreationArtifact
    ):
        self.model_preparation_config = model_preparation_config
        self.dataset_creation_artifact = dataset_creation_artifact

    # Create PyTorch dataset.
    def create_dataset(self,dataset_directory,training: bool):
        dataset = DeepfakeDataset(
            dataset_directory=dataset_directory,
            image_size=self.model_preparation_config.image_size,
            sequence_length=self.model_preparation_config.sequence_length,
            deepfake_class_name=self.model_preparation_config.deepfake_class_name,
            training=training
        )
        return dataset

    # Create PyTorch DataLoader.
    def create_dataloader(self,dataset,shuffle: bool):
        dataloader = DataLoader(
            dataset=dataset,
            batch_size=self.model_preparation_config.batch_size,
            shuffle=shuffle,
            num_workers=self.model_preparation_config.number_of_workers,
            pin_memory=self.model_preparation_config.pin_memory
        )
        return dataloader

    # Create complete DeepFake Detection model.
    def create_model(self):

        model = DeepfakeModel(
            efficientnet_model_name=self.model_preparation_config.efficientnet_model_name,
            use_pretrained_weights=self.model_preparation_config.use_pretrained_weights,
            feature_dimension=self.model_preparation_config.feature_dimension,
            transformer_embedding_dimension=self.model_preparation_config.transformer_embedding_dimension,
            transformer_max_seq_length=self.model_preparation_config.transformer_max_seq_length,
            transformer_number_of_heads=self.model_preparation_config.transformer_number_of_heads,
            transformer_number_of_layers=self.model_preparation_config.transformer_number_of_layers,
            transformer_expansion_factor=self.model_preparation_config.transformer_expansion_factor,
            transformer_dropout=self.model_preparation_config.transformer_dropout,
            classifier_hidden_dim_1=self.model_preparation_config.classifier_hidden_dim_1,
            classifier_hidden_dim_2=self.model_preparation_config.classifier_hidden_dim_2,
            number_of_classes=self.model_preparation_config.number_of_classes
        )

        return model

    # Prepare datasets, dataloaders and model.
    def prepare_model(self):
        try:

            logging.info("Model Preparation started.")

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

            model = self.create_model()

            logging.info("Model Preparation completed.")

            return (
                train_dataloader,
                validation_dataloader,
                test_dataloader,
                model
            )

        except Exception as error:
            raise CustomException(error, sys)