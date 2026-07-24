import json
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve
)
from tqdm import tqdm

from src.logger.logger import logging
from src.exception.exception import CustomException
from src.entity.config_entity import ModelEvaluationConfig
from src.entity.artifact_entity import (
    ModelTrainingArtifact,
    ModelEvaluationArtifact
)

class ModelEvaluation:

    # Initialize Model Evaluation.
    def __init__(
        self,
        model_evaluation_config: ModelEvaluationConfig,
        model_training_artifact: ModelTrainingArtifact,
        test_dataloader,
        model,
        device
    ):
        self.model_evaluation_config = model_evaluation_config
        self.model_training_artifact = model_training_artifact
        self.test_dataloader = test_dataloader
        self.model = model
        self.device = device

    # Create artifact directories.
    def create_artifact_directories(self):

        self.model_evaluation_config.artifact_directory.mkdir(
            parents=True,
            exist_ok=True
        )

    # Load best trained model.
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
    
        # Evaluate model on the test dataset.
    def evaluate_model(self):

        true_labels = []
        predicted_labels = []
        prediction_probabilities = []
        prediction_results = []

        progress_bar = tqdm(
            self.test_dataloader,
            desc="Evaluation",
            leave=False
        )

        with torch.no_grad():

            for batch_index, (video_batch, label_batch) in enumerate(progress_bar):

                video_batch = video_batch.to(self.device)
                label_batch = label_batch.to(self.device)

                prediction = self.model(video_batch)

                probability = torch.softmax(
                    prediction,
                    dim=1
                )

                predicted_class = torch.argmax(
                    probability,
                    dim=1
                )

                deepfake_probability = probability[:, 1]

                true_labels.extend(
                    label_batch.cpu().numpy().tolist()
                )

                predicted_labels.extend(
                    predicted_class.cpu().numpy().tolist()
                )

                prediction_probabilities.extend(
                    deepfake_probability.cpu().numpy().tolist()
                )

                for sample_index in range(label_batch.size(0)):

                    prediction_results.append({
                        "video_index": len(prediction_results),
                        "true_label": int(label_batch[sample_index].item()),
                        "predicted_label": int(predicted_class[sample_index].item()),
                        "deepfake_probability": float(deepfake_probability[sample_index].item())
                    })

        return (
            true_labels,
            predicted_labels,
            prediction_probabilities,
            prediction_results
        )
    
        # Calculate evaluation metrics.
    def calculate_evaluation_metrics(
        self,
        true_labels,
        predicted_labels,
        prediction_probabilities
    ):

        evaluation_metrics = {
            "accuracy": accuracy_score(
                true_labels,
                predicted_labels
            ),
            "precision": precision_score(
                true_labels,
                predicted_labels,
                zero_division=0
            ),
            "recall": recall_score(
                true_labels,
                predicted_labels,
                zero_division=0
            ),
            "f1_score": f1_score(
                true_labels,
                predicted_labels,
                zero_division=0
            ),
            "roc_auc": roc_auc_score(
                true_labels,
                prediction_probabilities
            )
        }

        classification_report_result = classification_report(
            true_labels,
            predicted_labels,
            digits=4,
            zero_division=0
        )

        confusion_matrix_result = confusion_matrix(
            true_labels,
            predicted_labels
        )

        false_positive_rate, true_positive_rate, _ = roc_curve(
            true_labels,
            prediction_probabilities
        )

        return (
            evaluation_metrics,
            classification_report_result,
            confusion_matrix_result,
            false_positive_rate,
            true_positive_rate
        )
    
        # Save evaluation metrics.
    def save_evaluation_metrics(self,evaluation_metrics):

        with open(
            self.model_evaluation_config.evaluation_metrics_file_path,
            "w",
            encoding="utf-8"
        ) as json_file:

            json.dump(
                evaluation_metrics,
                json_file,
                indent=4
            )

    # Save classification report.
    def save_classification_report(
        self,
        classification_report_result
    ):

        with open(
            self.model_evaluation_config.classification_report_file_path,
            "w",
            encoding="utf-8"
        ) as text_file:

            text_file.write(
                classification_report_result
            )

    # Save prediction results.
    def save_prediction_results(self,prediction_results):

        prediction_dataframe = pd.DataFrame(
            prediction_results
        )
        prediction_dataframe.to_csv(
            self.model_evaluation_config.prediction_result_file_path,
            index=False
        )

    # Save confusion matrix image.
    def save_confusion_matrix(self,confusion_matrix_result):

        plt.figure(figsize=(6,6))
        sns.heatmap(
            confusion_matrix_result,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=[
                self.model_evaluation_config.original_class_name,
                self.model_evaluation_config.deepfake_class_name ],
            yticklabels=[
                self.model_evaluation_config.original_class_name,self.model_evaluation_config.deepfake_class_name]
        )

        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.title("Confusion Matrix")
        plt.tight_layout()

        plt.savefig(
            self.model_evaluation_config.confusion_matrix_image_path
        )

        plt.close()

    # Save ROC curve image.
    def save_roc_curve(self,false_positive_rate,true_positive_rate,roc_auc):

        plt.figure(figsize=(6,6))
        plt.plot(
            false_positive_rate,
            true_positive_rate,
            label=f"AUC = {roc_auc:.4f}"
        )
        plt.plot([0,1],[0,1],linestyle="--")

        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.tight_layout()

        plt.savefig( self.model_evaluation_config.roc_curve_image_path )
        plt.close()    
        
        # Execute complete model evaluation pipeline.
    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:

        try:
            logging.info("Model Evaluation started.")
            self.create_artifact_directories()
            self.load_trained_model()
            (
                true_labels,
                predicted_labels,
                prediction_probabilities,
                prediction_results
            ) = self.evaluate_model()
            (
                evaluation_metrics,
                classification_report_result,
                confusion_matrix_result,
                false_positive_rate,
                true_positive_rate
            ) = self.calculate_evaluation_metrics(
                true_labels=true_labels,
                predicted_labels=predicted_labels,
                prediction_probabilities=prediction_probabilities
            )

            self.save_evaluation_metrics(evaluation_metrics)
            self.save_classification_report(classification_report_result)
            self.save_prediction_results(prediction_results)
            self.save_confusion_matrix(confusion_matrix_result)

            self.save_roc_curve(
                false_positive_rate=false_positive_rate,
                true_positive_rate=true_positive_rate,
                roc_auc=evaluation_metrics["roc_auc"]
            )
            logging.info("Model Evaluation completed.")

            return ModelEvaluationArtifact(
                artifact_directory=self.model_evaluation_config.artifact_directory,
                evaluation_metrics_file_path=self.model_evaluation_config.evaluation_metrics_file_path,
                classification_report_file_path=self.model_evaluation_config.classification_report_file_path,
                confusion_matrix_image_path=self.model_evaluation_config.confusion_matrix_image_path,
                roc_curve_image_path=self.model_evaluation_config.roc_curve_image_path,
                prediction_result_file_path=self.model_evaluation_config.prediction_result_file_path,
                best_model_file_path=self.model_training_artifact.best_model_file_path,
                accuracy=evaluation_metrics["accuracy"],
                precision=evaluation_metrics["precision"],
                recall=evaluation_metrics["recall"],
                f1_score=evaluation_metrics["f1_score"],
                roc_auc=evaluation_metrics["roc_auc"]
            )

        except Exception as error:
            raise CustomException(error, sys)    
