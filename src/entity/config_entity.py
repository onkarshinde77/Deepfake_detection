from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataIngestionConfig:
    artifact_directory: Path            # Root directory where Data Ingestion artifacts will be stored.
    dataset_directory: Path             # Dataset root directory. 
    deepfake_directory: Path            # Deepfake video directory.
    original_directory: Path            # Original video directory.
    dataset_summary_file_path: Path     # Dataset summary JSON file path.
    
# Data Ingestion Config
@dataclass(frozen=True)
class DataIngestionConfig:  
    artifact_directory: Path
    dataset_directory: Path 
    deepfake_directory: Path
    original_directory: Path
    dataset_summary_file_path: Path

# Video Validation Config
@dataclass(frozen=True)
class VideoValidationConfig:
    artifact_directory: Path             # Root directory for Video Validation artifacts.
    validated_dataset_directory: Path    # Directory containing validated videos.
    validated_deepfake_directory: Path   # Valid deepfake video directory.
    validated_original_directory: Path   # Valid original video directory.
    validation_report_file_path: Path    # Validation report file path.
    minimum_frame_count: int             # Minimum number of frames required in a video.
    minimum_fps: int                     # Minimum FPS required in a video.
    minimum_width: int                   # Minimum video width required in a video.
    minimum_height: int                  # Minimum video height required in a video.
    remove_corrupted_video: bool         # Whether to remove corrupted videos.
    
@dataclass(frozen=True)
class FrameExtractionConfig:
    artifact_directory: Path            # Root directory for Frame Extraction artifacts.
    extracted_frame_directory: Path     # Root directory containing extracted frames.
    deepfake_frame_directory: Path      # Directory containing deepfake frames.
    original_frame_directory: Path      # Directory containing original frames.
    frames_per_video: int               # Number of frames to extract from each video.
    image_extension: str                # Extracted frame image extension.
    image_name_prefix: str              # Extracted frame file name prefix.
    frame_sampling_method: str          # Frame sampling strategy.
    
@dataclass(frozen=True)
class FaceDetectionConfig:
    artifact_directory: Path         # Root directory for Face Detection artifacts.
    downloaded_models_directory: Path # Central directory for downloaded models.
    detected_face_directory: Path    # Root directory containing detected faces.
    deepfake_face_directory: Path    # Directory containing detected deepfake faces.
    original_face_directory: Path    # Directory containing detected original faces.
    detector_model: str              # Face detector model name (e.g. insightface).
    minimum_face_confidence: float   # Minimum confidence required for face detection.
    face_output_size: int            # Output size (H x W) of the cropped face image.
    save_frame_without_face: bool    # Whether to save frames without detected faces.
    select_largest_face: bool        # Whether to keep only the largest detected face.
    
@dataclass(frozen=True)
class DatasetCreationConfig:
    artifact_directory: Path        # Root directory for Dataset Creation artifacts.
    dataset_directory: Path         # Root dataset directory.
    train_directory: Path           # Training dataset directory.
    validation_directory: Path      # Validation dataset directory.
    test_directory: Path            # Testing dataset directory.
    train_split_ratio: float        # Training split ratio.
    validation_split_ratio: float   # Validation split ratio.
    test_split_ratio: float         # Random seed for dataset splitting.
    deepfake_class_name: str        # Deepfake class name.
    original_class_name: str        # Original class name.
    random_seed: int                # Testing split ratio.
    shuffle_dataset: bool           # Whether to shuffle videos before splitting.
    
@dataclass(frozen=True)
class ModelPreparationConfig:
    artifact_directory: Path                # Root directory for Model Preparation artifacts.
    downloaded_models_directory: Path       # Central directory for downloaded models.
    backbone_weight_file_path: Path         # Path to save/load EfficientNet backbone weights.
    image_size: int                         # Input image size.
    image_channels: int                     # Number of image channels.
    sequence_length: int                    # Number of frames per video.
    batch_size: int                         # Batch size.
    number_of_workers: int                  # Enable pinned memory.
    pin_memory: bool                        # Number of DataLoader workers.
    shuffle_training_data: bool             # Shuffle training dataset.
    efficientnet_model_name: str            # Load pretrained EfficientNet weights.
    use_pretrained_weights: bool            # EfficientNet backbone name.
    feature_dimension: int                  # EfficientNet output feature dimension.
    number_of_classes: int                  # Number of output classes.
    transformer_embedding_dimension: int    # Transformer embedding dimension.
    transformer_max_seq_length: int         # Transformer maximum sequence length.
    transformer_number_of_heads: int        # Transformer feedforward dimension.
    transformer_number_of_layers: int       # Number of Transformer encoder layers.
    transformer_expansion_factor: int
    transformer_dropout: float              # Transformer dropout probability.
    classifier_hidden_dim_1: int            # Classifier hidden dimension 1.
    classifier_hidden_dim_2: int            # Classifier hidden dimension 2.
    classifier_output_dim: int              # Classifier output dimension.
    deepfake_class_name: str                # Directory name for deepfake class.
    # Fine-tuning strategy
    finetune_last_percent: float            # % of backbone params to unfreeze (e.g. 25.0).
    efficient_backbone_lr: float            # Learning rate for the unfrozen backbone tail.
    
@dataclass(frozen=True)
class ModelTrainingConfig:
    artifact_directory: Path            # Root directory for Model Training artifacts.
    model_directory: Path               # Directory for storing trained models.
    checkpoint_directory: Path          # Directory for per-epoch checkpoints.
    checkpoint_file_path: Path          # Latest checkpoint file path (used to resume training).
    best_model_file_path: Path          # Best model file path.
    last_model_file_path: Path          # Last model file path.
    training_history_file_path: Path    # Training history file path.
    number_of_epochs: int               # Number of training epochs.
    transformer_learning_rate: float     # Main learning rate (Transformer / Classifier).
    weight_decay: float                 # Weight decay for optimizer.
    gradient_clipping_value: float      # Gradient clipping value.
    optimizer: str                      # Optimizer name.
    scheduler: str                      # Learning rate scheduler name.
    scheduler_t_max: int                # Scheduler maximum iterations.
    scheduler_eta_min: float            # Minimum learning rate.
    early_stopping_patience: int        # Early stopping patience counter.
    save_best_model_only: bool          # Save only the best model weights.
    use_mixed_precision: bool           # Enable Automatic Mixed Precision.
    random_seed: int                    # Random seed.
    
@dataclass(frozen=True)
class ModelEvaluationConfig:
    artifact_directory: Path                # Root directory for Model Evaluation artifacts.
    deepfake_class_name: str
    original_class_name: str
    evaluation_metrics_file_path: Path      # Evaluation metrics file path.
    classification_report_file_path: Path   # Classification report file path.
    confusion_matrix_image_path: Path       # Confusion matrix image path.
    roc_curve_image_path: Path              # ROC curve image path.
    prediction_result_file_path: Path       # Prediction result file path.

@dataclass(frozen=True)
class PredictionConfig:
    artifact_directory: Path            # Root directory for Prediction artifacts.
    extracted_frames_directory: Path    # Directory containing extracted frames.
    detected_faces_directory: Path      # Directory containing detected faces.
    prediction_result_file_path: Path   # Prediction result file path.
    best_model_file_path: Path          # Best trained model file path (from model_training config).
    sequence_length: int                # Number of frames per video (from model_preparation config).
    image_size: int                     # Input image size for the model (from model_preparation config).
    face_model_artifact_dir: Path
    face_output_size: int               # Face crop output size (from face_detection config).