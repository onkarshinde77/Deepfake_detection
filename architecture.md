```bash
DeepFake_Detection/
│
├── config/
│   ├── configuration.py
│   └── schema.yaml
│
├── constants/
│   └── __init__.py
│
├── entity/
│   ├── config_entity.py
│   └── artifact_entity.py
│
├── components/
│   ├── data_ingestion.py         # Reads and organizes raw deepfake and original videos.
│   ├── video_validation.py       # Validates videos by removing corrupted or unsupported files.
│   ├── frame_extraction.py       # Extracts frames from each validated video.
│   ├── face_detection.py         # Detects and crops faces from extracted frames.
│   ├── face_preprocessing.py     # Preprocesses face images for model training.
│   ├── dataset_creation.py       # Creates PyTorch train, validation, and test datasets.
│   ├── model_preparation.py      # Builds the EfficientNet + Transformer hybrid model.
│   ├── model_training.py         # Trains the model and saves checkpoints and artifacts.
│   ├── model_evaluation.py       # Evaluates the trained model using performance metrics.
│   └── prediction.py             # Performs inference on unseen videos using the trained   model.
│
├── pipeline/
│   ├── training_pipeline.py
│   └── prediction_pipeline.py
│
├── models/
│   ├── efficientnet_encoder.py
│   ├── transformer_encoder.py
│   ├── hybrid_model.py
│   ├── loss.py
│   └── metrics.py
│
├── transformer/
│   └── main_trans.py
│
├── utils/
│   ├── common.py
│   ├── video_utils.py
│   ├── image_utils.py
│   ├── pytorch_utils.py
│   ├── logger.py
│   └── exception.py
│
├── artifacts/
│
├── logs/
│
├── app.py
├── train.py
├── predict.py
├── requirements.txt
└── setup.py

```bash

<!-- flow of the pipeline -->
```bash
TrainPipeline

↓

DataIngestion
initiate_data_ingestion()

↓

VideoValidation
initiate_video_validation()

↓

FrameExtraction
initiate_frame_extraction()

↓

FaceDetection
initiate_face_detection()

↓

DatasetCreation
initiate_dataset_creation()

↓

ModelPreparation( deepfake=1, original=0 labels)
initiate_model_preparation()

↓

ModelTraining
initiate_model_training()

↓

ModelEvaluation
initiate_model_evaluation()

```