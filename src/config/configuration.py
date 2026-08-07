from pathlib import Path
import yaml

from src.constants import CONFIG_FILE_PATH
from src.entity.config_entity import DataIngestionConfig
from src.entity.config_entity import (
    DataIngestionConfig,
    VideoValidationConfig,
    FrameExtractionConfig,
    FaceDetectionConfig,
    DatasetCreationConfig,
    ModelPreparationConfig,
    ModelTrainingConfig,
    ModelEvaluationConfig,
    PredictionConfig
)


class ConfigurationManager:
    def __init__(self, config_file_path: Path = CONFIG_FILE_PATH):
        # Load project configuration.
        self.configuration = self.read_yaml_file(config_file_path)
        self.data_dir_info = self.configuration['data_info']
        self.artifact_dir_name = Path(self.data_dir_info['artifact_directory'])

    # Read YAML configuration file.
    def read_yaml_file(self, file_path: Path) -> dict:
        if not file_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {file_path}")
        with open(file_path, "r", encoding="utf-8") as yaml_file:
            configuration = yaml.safe_load(yaml_file)
        if configuration is None:
            raise ValueError("Configuration file is empty.")

        return configuration

    # Return Data Ingestion configuration.
    def get_data_ingestion_config(self) -> DataIngestionConfig:
        config = self.configuration["data_ingestion"]
        dataset_directory = Path(self.data_dir_info['dataset_directory'])
        deepfake_directory = dataset_directory / self.data_dir_info['class_name'][0]
        original_directory = dataset_directory / self.data_dir_info['class_name'][1]
        artifact_directory = Path(self.data_dir_info["artifact_directory"]) / config["artifact_directory"]
        dataset_summary_file_path = artifact_directory / config["dataset_summary_file_name"]

        return DataIngestionConfig(
            artifact_directory=artifact_directory,
            dataset_directory=dataset_directory,
            deepfake_directory=deepfake_directory,
            original_directory=original_directory,
            dataset_summary_file_path=dataset_summary_file_path
        )
        
    # Return Video Validation configuration.
    def get_video_validation_config(self) -> VideoValidationConfig:
        config = self.configuration["video_validation"]
        artifact_directory = self.artifact_dir_name / config["artifact_directory"]
        validated_dataset_directory = (artifact_directory / config["validated_dataset_directory"])
        validated_deepfake_directory = (validated_dataset_directory / self.data_dir_info['class_name'][0])
        validated_original_directory = (validated_dataset_directory / self.data_dir_info['class_name'][1])
        validation_report_file_path = (artifact_directory /config["validation_report_file_name"])

        return VideoValidationConfig(
            artifact_directory=artifact_directory,
            validated_dataset_directory=validated_dataset_directory,
            validated_deepfake_directory=validated_deepfake_directory,
            validated_original_directory=validated_original_directory,
            validation_report_file_path=validation_report_file_path,
            minimum_frame_count=config["minimum_frame_count"],
            minimum_fps=config["minimum_fps"],
            minimum_width=config["minimum_width"],
            minimum_height=config["minimum_height"],
            remove_corrupted_video=config["remove_corrupted_video"]
        )
    
    # Return Frame Extraction configuration.
    def get_frame_extraction_config(self) -> FrameExtractionConfig:

        config = self.configuration["frame_extraction"]
        artifact_directory = self.artifact_dir_name / config["artifact_directory"]
        extracted_frame_directory = (artifact_directory / config["extracted_frame_directory"])
        deepfake_frame_directory = (extracted_frame_directory / self.data_dir_info['class_name'][0])
        original_frame_directory = (extracted_frame_directory / self.data_dir_info['class_name'][1])

        return FrameExtractionConfig(
            artifact_directory=artifact_directory,
            extracted_frame_directory=extracted_frame_directory,
            deepfake_frame_directory=deepfake_frame_directory,
            original_frame_directory=original_frame_directory,
            frames_per_video=config["frames_per_video"],
            image_extension=config["image_extension"],
            image_name_prefix=config["image_name_prefix"],
            frame_sampling_method=config["frame_sampling_method"]
        )
    
    # Return Face Detection configuration.
    def get_face_detection_config(self) -> FaceDetectionConfig:

        config = self.configuration["face_detection"]
        artifact_directory = self.artifact_dir_name / config['artifact_directory']
        detected_face_directory = (artifact_directory / config["detected_face_directory"])
        deepfake_face_directory = (detected_face_directory / self.data_dir_info['class_name'][0])
        original_face_directory = (detected_face_directory / self.data_dir_info['class_name'][1])
        downloaded_models_directory=Path(config["downloaded_models_directory"])

        return FaceDetectionConfig(
            artifact_directory=artifact_directory,
            downloaded_models_directory=downloaded_models_directory,
            detected_face_directory=detected_face_directory,
            deepfake_face_directory=deepfake_face_directory,
            original_face_directory=original_face_directory,
            detector_model=config["detector_model"],
            minimum_face_confidence=config["minimum_face_confidence"],
            face_output_size=config["face_output_size"],
            save_frame_without_face=config["save_frame_without_face"],
            select_largest_face=config["select_largest_face"]
        )
    
    # Return Dataset Creation configuration.
    def get_dataset_creation_config(self) -> DatasetCreationConfig:

        config = self.configuration["dataset_creation"]
        artifact_directory = self.artifact_dir_name / config["artifact_directory"]
        dataset_directory = (artifact_directory / config["dataset_directory"])
        train_directory = (dataset_directory / config["train_directory"])
        validation_directory = (dataset_directory / config["validation_directory"])
        test_directory = ( dataset_directory / config["test_directory"])

        return DatasetCreationConfig(
            artifact_directory=artifact_directory,
            dataset_directory=dataset_directory,
            train_directory=train_directory,
            validation_directory=validation_directory,
            test_directory=test_directory,
            deepfake_class_name=self.data_dir_info['class_name'][0],
            original_class_name=self.data_dir_info['class_name'][1],
            train_split_ratio=config["train_split_ratio"],
            validation_split_ratio=config["validation_split_ratio"],
            test_split_ratio=config["test_split_ratio"],
            random_seed=config["random_seed"],
            shuffle_dataset=config["shuffle_dataset"]
        )
    
    # Return Model Preparation configuration.
    def get_model_preparation_config(self) -> ModelPreparationConfig:
        config = self.configuration["model_preparation"]
        artifact_directory = self.artifact_dir_name / config["artifact_directory"]
        downloaded_models_directory = self.artifact_dir_name / config["downloaded_models_directory"]
        backbone_weight_file_path = downloaded_models_directory / config["backbone_weight_file_name"]

        return ModelPreparationConfig(
            artifact_directory=artifact_directory,
            downloaded_models_directory=downloaded_models_directory,
            backbone_weight_file_path=backbone_weight_file_path,
            image_size=config["image_size"],
            image_channels=config["image_channels"],
            sequence_length=config["sequence_length"],
            batch_size=config["batch_size"],
            number_of_workers=config["number_of_workers"],
            pin_memory=config["pin_memory"],
            shuffle_training_data=config["shuffle_training_data"],
            efficientnet_model_name=config["efficientnet_model_name"],
            use_pretrained_weights=config["use_pretrained_weights"],
            feature_dimension=config["feature_dimension"],
            number_of_classes=config["number_of_classes"],
            transformer_embedding_dimension=config["transformer_embedding_dimension"],
            transformer_max_seq_length=config["transformer_max_seq_length"],
            transformer_number_of_heads=config["transformer_number_of_heads"],
            transformer_number_of_layers=config["transformer_number_of_layers"],
            transformer_expansion_factor=config["transformer_expansion_factor"],
            transformer_dropout=config["transformer_dropout"],
            classifier_hidden_dim_1=config["classifier_hidden_dim_1"],
            classifier_hidden_dim_2=config["classifier_hidden_dim_2"],
            classifier_output_dim=config["classifier_output_dim"],
            deepfake_class_name=config["deepfake_class_name"],
            finetune_last_percent=config["finetune_last_percent"],
            efficient_backbone_lr=config["efficient_backbone_lr"]
        )
        
    # Return Model Training configuration.
    def get_model_training_config(self) -> ModelTrainingConfig:

        config = self.configuration["model_training"]
        artifact_directory = Path(self.artifact_dir_name) / config["artifact_directory"]
        model_directory = (artifact_directory / config["model_directory"] )
        checkpoint_directory = (artifact_directory / config["checkpoint_directory"])
        checkpoint_file_path = (checkpoint_directory / config["checkpoint_file_name"])
        best_model_file_path = ( model_directory / config["best_model_name"])
        last_model_file_path = ( model_directory / config["last_model_name"])
        training_history_file_path = ( artifact_directory / config["training_history_file"] )

        return ModelTrainingConfig(
            artifact_directory=artifact_directory,
            model_directory=model_directory,
            checkpoint_directory=checkpoint_directory,
            checkpoint_file_path=checkpoint_file_path,
            best_model_file_path=best_model_file_path,
            last_model_file_path=last_model_file_path,
            training_history_file_path=training_history_file_path,
            number_of_epochs=config["number_of_epochs"],
            transformer_learning_rate=config["transformer_learning_rate"],
            weight_decay=config["weight_decay"],
            gradient_clipping_value=config["gradient_clipping_value"],
            optimizer=config["optimizer"],
            scheduler=config["scheduler"],
            scheduler_t_max=config["scheduler_t_max"],
            scheduler_eta_min=config["scheduler_eta_min"],
            early_stopping_patience=config["early_stopping_patience"],
            save_best_model_only=config["save_best_model_only"],
            use_mixed_precision=config["use_mixed_precision"],
            random_seed=config["random_seed"]
        )
    
    # Return Model Evaluation configuration.
    def get_model_evaluation_config(self) -> ModelEvaluationConfig:

        config = self.configuration["model_evaluation"]
        artifact_directory = Path(self.artifact_dir_name) / config["artifact_directory"]
        evaluation_metrics_file_path = (artifact_directory / config["evaluation_metrics_file"])
        classification_report_file_path = (artifact_directory / config["classification_report_file"])
        confusion_matrix_image_path = (artifact_directory / config["confusion_matrix_image"])
        roc_curve_image_path = (artifact_directory / config["roc_curve_image"])
        prediction_result_file_path = (artifact_directory / config["prediction_result_file"])

        return ModelEvaluationConfig(
            artifact_directory=artifact_directory,
            deepfake_class_name=self.data_dir_info['class_name'][0],
            original_class_name=self.data_dir_info['class_name'][1],
            evaluation_metrics_file_path=evaluation_metrics_file_path,
            classification_report_file_path=classification_report_file_path,
            confusion_matrix_image_path=confusion_matrix_image_path,
            roc_curve_image_path=roc_curve_image_path,
            prediction_result_file_path=prediction_result_file_path
        )
    
    # Return Prediction configuration.
    def get_prediction_config(self) -> PredictionConfig:

        config = self.configuration["prediction"]
        artifact_directory = Path(self.artifact_dir_name) / config["artifact_directory"]
        extracted_frames_directory = (artifact_directory / config["extracted_frames_directory"])
        detected_faces_directory = ( artifact_directory / config["detected_faces_directory"])
        prediction_result_file_path = (artifact_directory / config["prediction_result_file"])

        # Resolve best_model_file_path from model_training config.
        model_training_config = self.configuration["model_training"]
        model_training_artifact_dir = Path(self.artifact_dir_name) / model_training_config["artifact_directory"] # artifact_directory/model_training
        best_model_file_path = (
            model_training_artifact_dir / model_training_config["model_directory"] / model_training_config["best_model_name"]
            # artifact_directory/model_training/trained_model/best_model.pth
        )
        
        # Resolve sequence_length and image_size from model_preparation config.
        model_prep_config = self.configuration["model_preparation"]
        sequence_length = model_prep_config["sequence_length"]
        image_size = model_prep_config["image_size"]

        # Resolve face_output_size from face_detection config.
        face_detection_config = self.configuration["face_detection"]
        face_model_artifact_dir =  Path(face_detection_config["downloaded_models_directory"])
        face_output_size = face_detection_config["face_output_size"]

        return PredictionConfig(
            artifact_directory=artifact_directory,
            extracted_frames_directory=extracted_frames_directory,
            detected_faces_directory=detected_faces_directory,
            prediction_result_file_path=prediction_result_file_path,
            best_model_file_path=best_model_file_path,
            sequence_length=sequence_length,
            image_size=image_size,
            face_model_artifact_dir=face_model_artifact_dir,
            face_output_size=face_output_size
        )