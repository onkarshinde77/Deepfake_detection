import sys
from src.exception.exception import CustomException

from src.config.configuration import ConfigurationManager
# from src.config.configuration import DataIngestionConfig
from src.components.data_ingestion import DataIngestion
from src.components.video_validation import VideoValidation
from src.components.frame_extraction import FrameExtraction
from src.components.face_detection import FaceDetection
from src.components.dataset_creation import DatasetCreation
from src.components.model_preparation import ModelPreparation
from src.components.model_training import ModelTraining
from src.components.model_evaluation import ModelEvaluation

class TrainingPipeline:
    
    def __init__(self):
        pass
    
    def init_training_pipeline(self):
        try : 
            # configuration
            config = ConfigurationManager()
            
            # data ingestion
            data_ingestion_config = config.get_data_ingestion_config()
            data_ingestion = DataIngestion(data_ingestion_config=data_ingestion_config)
            data_ingestion_artifact = data_ingestion.initiate_data_ingestion()

            # Video Validation
            video_validation_config = config.get_video_validation_config()
            video_validation = VideoValidation(
                video_validation_config=video_validation_config,
                data_ingestion_artifact=data_ingestion_artifact 
            )
            video_validation_artifact = video_validation.initiate_video_validation()
            
            # Frame Extraction
            frame_extraction_config = config.get_frame_extraction_config()
            frame_extraction = FrameExtraction(
                frame_extraction_config=frame_extraction_config,
                video_validation_artifact=video_validation_artifact
            )
            frame_extraction_artifact = frame_extraction.initiate_frame_extraction()
            
            # Face Detection
            face_detection_config = config.get_face_detection_config()
            face_detection = FaceDetection(
                face_detection_config=face_detection_config,
                frame_extraction_artifact=frame_extraction_artifact
            )
            face_detection_artifact = face_detection.initiate_face_detection()
            
            # Dataset Creation
            dataset_creation_config = config.get_dataset_creation_config()
            dataset_creation = DatasetCreation(
                dataset_creation_config=dataset_creation_config,
                face_detection_artifact=face_detection_artifact
            )
            dataset_creation_artifact = dataset_creation.initiate_dataset_creation()
            
            # Model Preperation 
            # This file is now a factory, not a pipeline component.
            model_preparation_config = config.get_model_preparation_config()
            model_preparation = ModelPreparation(
                model_preparation_config=model_preparation_config,
                dataset_creation_artifact=dataset_creation_artifact
            )
            ( train_dataloader, validation_dataloader,
              test_dataloader, model, model_preparation_artifact
            ) = model_preparation.prepare_model()
            
            # Model Training
            model_training_config = config.get_model_training_config()
            model_training = ModelTraining(
                model_training_config=model_training_config,
                train_dataloader=train_dataloader,
                validation_dataloader=validation_dataloader,
                model=model
            )
            model_training_artifact = model_training.initiate_model_training()

            # Model Evaluation
            model_evaluation_config = config.get_model_evaluation_config()
            model_evaluation = ModelEvaluation(
                model_evaluation_config=model_evaluation_config,
                model_training_artifact=model_training_artifact,
                test_dataloader=test_dataloader,
                model=model,
                device=model_training.device
            )
            model_evaluation_artifact = model_evaluation.initiate_model_evaluation()
            
        except Exception as error:
            raise CustomException(error,sys) 
