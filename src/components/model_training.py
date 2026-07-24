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
    def __init__(self, model_training_config: ModelTrainingConfig, train_dataloader, validation_dataloader, model):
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

    # Create optimizer with DIFFERENTIAL learning rates.
    #
    # Two parameter groups:
    #   1. backbone_finetune  → small LR (backbone_lr attached to model)
    #      These are the unfrozen tail of EfficientNet-B4 (last ~25% of params).
    #   2. scratch_components → main LR (model_training_config.transformer_learning_rate)
    #      Linear projection (1792→512), Transformer, Temporal Attention,
    #      and Classifier — all trained from scratch.
    #
    # If the model has no backbone_lr attribute (legacy checkpoint), fall back
    # to a single parameter group with the main learning rate.
    def create_optimizer(self):
        if hasattr(self.model, "efficient_backbone_lr"):
            param_groups = self.model.get_parameter_groups(
                backbone_lr=self.model.efficient_backbone_lr,
                main_lr=self.model_training_config.transformer_learning_rate,
                weight_decay=self.model_training_config.weight_decay
            )
            logging.info(
                f"Optimizer: AdamW with DIFFERENTIAL learning rates | "
                f"backbone tail LR = {self.model.backbone_lr} | "
                f"scratch components LR = {self.model_training_config.transformer_learning_rate}"
            )
        else:
            # Fallback: single group (all trainable params, same LR).
            param_groups = [
                {
                    "params": [p for p in self.model.parameters() if p.requires_grad],
                    "lr": self.model_training_config.transformer_learning_rate,
                    "weight_decay": self.model_training_config.weight_decay
                }
            ]
            logging.info(
                "Optimizer: AdamW with single learning rate "
                f"{self.model_training_config.transformer_learning_rate} (no backbone_lr found)."
            )

        return AdamW(param_groups)

    # Create learning rate scheduler.
    def create_scheduler(self):
        return CosineAnnealingLR(
            optimizer=self.optimizer,
            T_max=self.model_training_config.scheduler_t_max,
            eta_min=self.model_training_config.scheduler_eta_min
        )

    # Create artifact directories.
    def create_artifact_directories(self):
        self.model_training_config.artifact_directory.mkdir(parents=True, exist_ok=True)
        self.model_training_config.model_directory.mkdir(parents=True, exist_ok=True)
        self.model_training_config.checkpoint_directory.mkdir(parents=True, exist_ok=True)

    # ──────────────────────────────────────────────────────────────────────────
    # CHECKPOINT: Save full training state after every epoch.
    #
    # What is saved:
    #   epoch          – the epoch number just completed (0-indexed)
    #   model          – model weights (state_dict)
    #   optimizer      – optimizer state (momentum buffers, adaptive LR, etc.)
    #   scheduler      – scheduler state (last_epoch, base_lrs, …)
    #   scaler         – AMP GradScaler state (loss scale, growth interval, …)
    #   best_val_loss  – best validation loss seen so far (for early stopping)
    #   best_val_acc   – best validation accuracy seen so far
    #   patience_ctr   – current early-stopping patience counter
    #   history        – full training history up to this point
    #
    # Why all of these?
    #   If we only save model weights we cannot resume training correctly.
    #   The optimizer state contains the running averages (Adam's m/v),
    #   so without it the first resumed epoch would behave like epoch-0.
    #   The scheduler must know how many steps it has already done to
    #   continue the cosine annealing curve from the right position.
    #   The scaler must keep its dynamic loss-scale to avoid NaN gradients.
    # ──────────────────────────────────────────────────────────────────────────
    def save_checkpoint(
        self,
        epoch: int,
        best_validation_loss: float,
        best_validation_accuracy: float,
        patience_counter: int
    ):
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_validation_loss": best_validation_loss,
            "best_validation_accuracy": best_validation_accuracy,
            "patience_counter": patience_counter,
            "training_history": self.training_history,
        }

        # ── (A) Overwrite the single "latest" checkpoint used for resuming. ──
        # This file is always up-to-date with the very last completed epoch.
        # When you re-open the project next day, load_checkpoint() reads this
        # file to know which epoch was last completed and restores full state.
        torch.save(checkpoint, self.model_training_config.checkpoint_file_path)

        # ── (B) Save a separate per-epoch weights-only file. ─────────────────
        # Naming convention: model_01.pth, model_02.pth, …, model_30.pth
        # These are plain weight files (state_dict only), not full checkpoints.
        # They let you load any epoch's weights later for analysis or rollback.
        epoch_model_name = f"model_{(epoch + 1):02d}.pth"
        epoch_model_path = (
            self.model_training_config.checkpoint_directory / epoch_model_name
        )
        torch.save(self.model.state_dict(), epoch_model_path)

        logging.info(
            f"Epoch {epoch + 1} | "
            f"Resume checkpoint → {self.model_training_config.checkpoint_file_path.name} | "
            f"Weights snapshot → {epoch_model_name}"
        )

    # ──────────────────────────────────────────────────────────────────────────
    # CHECKPOINT: Load a previous checkpoint and restore full training state.
    #
    # Returns the epoch to start from, best_val_loss, best_val_acc, and
    # patience_counter so the training loop can continue seamlessly.
    # If no checkpoint exists, returns the initial values (start from epoch 0).
    # ──────────────────────────────────────────────────────────────────────────
    def load_checkpoint(self):
        checkpoint_path = self.model_training_config.checkpoint_file_path

        if not checkpoint_path.exists():
            logging.info(
                "No checkpoint found. Starting training from scratch (epoch 1)."
            )
            return 0, float("inf"), 0.0, 0   # start_epoch, best_loss, best_acc, patience

        logging.info(f"Checkpoint found at: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Restore model, optimizer, scheduler, and scaler states.
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        # Restore training history so the JSON file stays continuous.
        self.training_history = checkpoint["training_history"]

        start_epoch           = checkpoint["epoch"] + 1   # resume from NEXT epoch
        best_validation_loss  = checkpoint["best_validation_loss"]
        best_validation_acc   = checkpoint["best_validation_accuracy"]
        patience_counter      = checkpoint["patience_counter"]

        logging.info(
            f"Resumed training from epoch {start_epoch + 1} | "
            f"Best val loss so far: {best_validation_loss:.4f} | "
            f"Patience counter: {patience_counter}"
        )

        return start_epoch, best_validation_loss, best_validation_acc, patience_counter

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

        for batch_idx, (video_batch, label_batch) in enumerate(progress_bar, 1):

            video_batch = video_batch.to(self.device)
            label_batch = label_batch.to(self.device)
            self.optimizer.zero_grad()

            with autocast(enabled=self.model_training_config.use_mixed_precision):

                prediction = self.model(video_batch)
                loss = self.criterion(prediction, label_batch)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.model_training_config.gradient_clipping_value
            )

            self.scaler.step(self.optimizer)
            self.scaler.update()
            total_loss += loss.item()
            predicted_class = torch.argmax(prediction, dim=1)

            total_correct_predictions += (
                predicted_class == label_batch
            ).sum().item()

            total_samples += label_batch.size(0)
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")
            logging.info(
                f"Training batch completed: {batch_idx}/{len(self.train_dataloader)} | loss={loss.item():.4f}"
            )

        average_loss = (
            total_loss /
            len(self.train_dataloader)
        )
        average_accuracy = (
            total_correct_predictions /
            total_samples
        )

        return (average_loss, average_accuracy)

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

            for batch_idx, (video_batch, label_batch) in enumerate(progress_bar, 1):

                video_batch = video_batch.to(self.device)
                label_batch = label_batch.to(self.device)

                with autocast(
                    enabled=self.model_training_config.use_mixed_precision
                ):

                    prediction = self.model(video_batch)
                    loss = self.criterion(prediction, label_batch)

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
                logging.info(
                    f"Validation batch completed: {batch_idx}/{len(self.validation_dataloader)} | loss={loss.item():.4f}"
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

    # Save model weights only (used for best_model.pth and last_model.pth).
    def save_model(self, model_file_path):

        torch.save(
            self.model.state_dict(),
            model_file_path
        )

    # Save training history.
    def save_training_history(self):
        with open(
            self.model_training_config.training_history_file_path,
            "w", encoding="utf-8") as json_file:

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
            return (validation_loss, 0, False)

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

    # ──────────────────────────────────────────────────────────────────────────
    # Execute complete model training pipeline.
    #
    # Resume behaviour:
    #   1. load_checkpoint() is called first.
    #      - If latest_checkpoint.pth exists  → full state is restored.
    #        start_epoch will be the epoch AFTER the last completed one.
    #      - If it does not exist             → training starts from epoch 0.
    #   2. After EVERY epoch we call save_checkpoint() which overwrites
    #      latest_checkpoint.pth with the new full state.
    #   3. Separately, the best weights-only model is still saved whenever
    #      validation loss improves (best_model.pth).
    # ──────────────────────────────────────────────────────────────────────────
    def initiate_model_training(self) -> ModelTrainingArtifact:

        try:
            logging.info("Model Training started.")

            self.create_artifact_directories()

            # ── 1. Try to resume from a previous checkpoint ────────────────
            (
                start_epoch,
                best_validation_loss,
                best_validation_accuracy,
                patience_counter
            ) = self.load_checkpoint()

            completed_epochs = start_epoch   # count epochs completed in ALL runs

            total_epochs = self.model_training_config.number_of_epochs

            if start_epoch >= total_epochs:
                logging.info(
                    f"Training already completed ({start_epoch}/{total_epochs} epochs). "
                    "Nothing to do. Delete the checkpoint to retrain from scratch."
                )
            else:
                # ── 2. Training loop ────────────────────────────────────────
                for epoch in range(start_epoch, total_epochs):

                    logging.info(f"Epoch {epoch + 1}/{total_epochs}")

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

                    # ── 3. Update best model weights if improved ───────────
                    if validation_loss < best_validation_loss:

                        best_validation_loss = validation_loss
                        best_validation_accuracy = validation_accuracy

                        self.save_model(
                            self.model_training_config.best_model_file_path
                        )

                        logging.info("Best model updated.")

                    completed_epochs = epoch + 1

                    # ── 4. Early-stopping check ────────────────────────────
                    (
                        best_validation_loss,
                        patience_counter,
                        stop_training
                    ) = self.check_early_stopping(
                        validation_loss=validation_loss,
                        best_validation_loss=best_validation_loss,
                        patience_counter=patience_counter
                    )

                    # ── 5. Save full checkpoint EVERY epoch ────────────────
                    #   This must happen AFTER early-stopping so that the
                    #   patience_counter is already updated in the checkpoint.
                    self.save_checkpoint(
                        epoch=epoch,
                        best_validation_loss=best_validation_loss,
                        best_validation_accuracy=best_validation_accuracy,
                        patience_counter=patience_counter
                    )

                    logging.info(f"Epoch {epoch + 1} completed.")

                    if stop_training:
                        logging.info("Early stopping triggered.")
                        break

            # ── 6. Save last model weights and history ─────────────────────
            if not self.model_training_config.save_best_model_only:
                self.save_model(self.model_training_config.last_model_file_path)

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
