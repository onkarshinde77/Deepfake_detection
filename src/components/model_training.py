import json
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import autocast
from tqdm import tqdm

from src.logger.logger import logging
from src.exception.exception import CustomException
from src.entity.config_entity import ModelTrainingConfig
from src.entity.artifact_entity import ModelTrainingArtifact


class ModelTraining:
    # Initialize Model Training.
    def __init__(
        self,
        model_training_config: ModelTrainingConfig,
        train_dataloader,
        validation_dataloader,
        model
    ):
        self.model_training_config = model_training_config
        self.train_dataloader = train_dataloader
        self.validation_dataloader = validation_dataloader
        self.model = model

        self.device = self.get_device()
        self.model.to(self.device)

        self.set_random_seed()

        self.criterion = self.create_loss_function()
        self.optimizer = self.create_optimizer()
        self.scheduler = self.create_scheduler()

        self.scaler = GradScaler(
            enabled=self.model_training_config.use_mixed_precision
        )

        self.training_history = {
            "train_loss": [],
            "train_accuracy": [],
            "validation_loss": [],
            "validation_accuracy": []
        }

    # Return available training device.
    def get_device(self):

        if torch.cuda.is_available():
            logging.info("CUDA device detected.")
            return torch.device("cuda")

        logging.info("CPU device detected.")
        return torch.device("cpu")

    # Set random seed for reproducibility.
    def set_random_seed(self):

        random.seed(self.model_training_config.random_seed)
        np.random.seed(self.model_training_config.random_seed)
        torch.manual_seed(self.model_training_config.random_seed)

        if torch.cuda.is_available():

            torch.cuda.manual_seed(self.model_training_config.random_seed)
            torch.cuda.manual_seed_all(self.model_training_config.random_seed)

    # Create loss function.
    def create_loss_function(self):
        return nn.CrossEntropyLoss()

    # Create optimizer.
    def create_optimizer(self):

        return AdamW(
            params=self.model.parameters(),
            lr=self.model_training_config.learning_rate,
            weight_decay=self.model_training_config.weight_decay
        )

    # Create learning rate scheduler.
    def create_scheduler(self):

        return CosineAnnealingLR(
            optimizer=self.optimizer,
            T_max=self.model_training_config.scheduler_t_max,
            eta_min=self.model_training_config.scheduler_eta_min
        )

    # Create artifact directories.
    def create_artifact_directories(self):

        self.model_training_config.artifact_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.model_training_config.model_directory.mkdir(
            parents=True,
            exist_ok=True
        )
        # Train model for one epoch.
    def train_one_epoch(self):

        self.model.train()
        total_loss = 0.0
        total_correct_predictions = 0
        total_samples = 0

        progress_bar = tqdm(
            self.train_dataloader,
            desc="Training",
            leave=False
        )

        for video_batch, label_batch in progress_bar:

            video_batch = video_batch.to(self.device)
            label_batch = label_batch.to(self.device)
            self.optimizer.zero_grad()

            with autocast(
                enabled=self.model_training_config.use_mixed_precision
            ):

                prediction = self.model(
                    video_batch
                )

                loss = self.criterion(
                    prediction,
                    label_batch
                )

            self.scaler.scale(loss).backward()

            self.scaler.unscale_(
                self.optimizer
            )

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.model_training_config.gradient_clipping_value
            )

            self.scaler.step(
                self.optimizer
            )

            self.scaler.update()
            total_loss += loss.item()
            
            predicted_class = torch.argmax(
                prediction,
                dim=1
            )

            total_correct_predictions += (
                predicted_class == label_batch
            ).sum().item()

            total_samples += label_batch.size(0)

            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        average_loss = (
            total_loss /
            len(self.train_dataloader)
        )

        average_accuracy = (
            total_correct_predictions /
            total_samples
        )

        return (average_loss,average_accuracy)
    
        # Validate model for one epoch.
    def validate_one_epoch(self):

        self.model.eval()

        total_loss = 0.0
        total_correct_predictions = 0
        total_samples = 0

        progress_bar = tqdm(
            self.validation_dataloader,
            desc="Validation",
            leave=False
        )

        with torch.no_grad():

            for video_batch, label_batch in progress_bar:

                video_batch = video_batch.to(self.device)
                label_batch = label_batch.to(self.device)

                with autocast(
                    enabled=self.model_training_config.use_mixed_precision
                ):

                    prediction = self.model(
                        video_batch
                    )

                    loss = self.criterion(
                        prediction,
                        label_batch
                    )

                total_loss += loss.item()

                predicted_class = torch.argmax(
                    prediction,
                    dim=1
                )

                total_correct_predictions += (
                    predicted_class == label_batch
                ).sum().item()

                total_samples += label_batch.size(0)

                progress_bar.set_postfix(
                    loss=f"{loss.item():.4f}"
                )

        average_loss = (
            total_loss /
            len(self.validation_dataloader)
        )

        average_accuracy = (
            total_correct_predictions /
            total_samples
        )

        return (
            average_loss,
            average_accuracy
        )
        # Save model checkpoint.
    def save_model(self,model_file_path):

        torch.save(
            self.model.state_dict(),
            model_file_path
        )

    # Save training history.
    def save_training_history(self):

        with open(
            self.model_training_config.training_history_file_path,
            "w",encoding="utf-8") as json_file:

            json.dump(
                self.training_history,
                json_file,
                indent=4
            )

    # Check whether training should stop early.
    def check_early_stopping(
        self,
        validation_loss,
        best_validation_loss,
        patience_counter
    ):

        if validation_loss < best_validation_loss:
            return (validation_loss,0,False)

        patience_counter += 1

        if patience_counter >= self.model_training_config.early_stopping_patience:
            return (
                best_validation_loss,
                patience_counter,
                True
            )

        return (
            best_validation_loss,
            patience_counter,
            False
        )
        
    # Execute complete model training pipeline.
    def initiate_model_training(self) -> ModelTrainingArtifact:

        try:
            logging.info("Model Training started.")

            self.create_artifact_directories()
            best_validation_loss = float("inf")
            best_validation_accuracy = 0.0
            patience_counter = 0
            completed_epochs = 0

            for epoch in range(self.model_training_config.number_of_epochs):

                logging.info(
                    f"Epoch {epoch + 1}/{self.model_training_config.number_of_epochs}"
                )

                train_loss, train_accuracy = self.train_one_epoch()
                validation_loss, validation_accuracy = self.validate_one_epoch()
                self.scheduler.step()

                self.training_history["train_loss"].append(train_loss)
                self.training_history["train_accuracy"].append(train_accuracy)
                self.training_history["validation_loss"].append(validation_loss)
                self.training_history["validation_accuracy"].append(validation_accuracy)

                logging.info(
                    f"Train Loss : {train_loss:.4f} | "
                    f"Train Accuracy : {train_accuracy:.4f}"
                )

                logging.info(
                    f"Validation Loss : {validation_loss:.4f} | "
                    f"Validation Accuracy : {validation_accuracy:.4f}"
                )

                if validation_loss < best_validation_loss:

                    best_validation_loss = validation_loss
                    best_validation_accuracy = validation_accuracy

                    self.save_model(
                        self.model_training_config.best_model_file_path
                    )

                    logging.info(
                        "Best model updated."
                    )

                completed_epochs = epoch + 1

                (
                    best_validation_loss,
                    patience_counter,
                    stop_training
                ) = self.check_early_stopping(
                    validation_loss=validation_loss,
                    best_validation_loss=best_validation_loss,
                    patience_counter=patience_counter
                )

                if stop_training:

                    logging.info(
                        "Early stopping triggered."
                    )

                    break

            if not self.model_training_config.save_best_model_only:

                self.save_model(
                    self.model_training_config.last_model_file_path
                )

            self.save_training_history()

            logging.info("Model Training completed.")

            return ModelTrainingArtifact(
                artifact_directory=self.model_training_config.artifact_directory,
                model_directory=self.model_training_config.model_directory,
                best_model_file_path=self.model_training_config.best_model_file_path,
                last_model_file_path=self.model_training_config.last_model_file_path,
                training_history_file_path=self.model_training_config.training_history_file_path,
                best_validation_accuracy=best_validation_accuracy,
                best_validation_loss=best_validation_loss,
                completed_epochs=completed_epochs
            )

        except Exception as error:
            raise CustomException(error, sys)

