import sys

from src.logger.logger import logging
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
            logging.info("========== configuration initialization done ==========")
            config = ConfigurationManager()
            
            # data ingestion
            logging.info("========== Data Ingestion Initialization done ==========")
            data_ingestion_config = config.get_data_ingestion_config()
            data_ingestion = DataIngestion(data_ingestion_config=data_ingestion_config)
            data_ingestion_artifact = data_ingestion.initiate_data_ingestion()
            logging.info(f"Artifact Directory : {data_ingestion_artifact.artifact_directory }")
            logging.info(f"Dataset Directory : {data_ingestion_artifact.dataset_directory}")
            logging.info(f"Deepfake Directory : {data_ingestion_artifact.deepfake_directory}")
            logging.info(f"Original Directory : {data_ingestion_artifact.original_directory}")
            logging.info("========== Data Ingestion Execution done ==========")

            # Video Validation
            logging.info("========== Video Validation Initialization Done ==========")
            video_validation_config = config.get_video_validation_config()
            video_validation = VideoValidation(
                video_validation_config=video_validation_config,
                data_ingestion_artifact=data_ingestion_artifact 
            )
            video_validation_artifact = video_validation.initiate_video_validation()
            logging.info("========== Video Validation Execution Done ==========")
            
            # Frame Extraction
            logging.info("========== Frame Extraction Initialization Done ==========")
            frame_extraction_config = config.get_frame_extraction_config()
            frame_extraction = FrameExtraction(
                frame_extraction_config=frame_extraction_config,
                video_validation_artifact=video_validation_artifact
            )
            frame_extraction_artifact = frame_extraction.initiate_frame_extraction()
            logging.info("========== Frame Extraction Execution Done ==========")
            
            # Face Detection
            logging.info("========== Face Detection Initialization Done ==========")
            face_detection_config = config.get_face_detection_config()
            face_detection = FaceDetection(
                face_detection_config=face_detection_config,
                frame_extraction_artifact=frame_extraction_artifact
            )
            face_detection_artifact = face_detection.initiate_face_detection()
            logging.info("========== Face Detection Execution Done ==========")
            
            # Dataset Creation
            logging.info("========== Dataset Creation Initialization Done ==========")
            dataset_creation_config = config.get_dataset_creation_config()
            dataset_creation = DatasetCreation(
                dataset_creation_config=dataset_creation_config,
                face_detection_artifact=face_detection_artifact
            )
            dataset_creation_artifact = dataset_creation.initiate_dataset_creation()
            logging.info("========== Dataset Creation Execution Done ==========")
            
            # Model Preperation 
            # This file is now a factory, not a pipeline component.
            # It won't create artifacts—it simply prepares everything needed for training.
            logging.info("========== Model Preperation Initialization Done ==========")
            model_preparation_config = config.get_model_preparation_config()
            model_preparation = ModelPreparation(
                model_preparation_config=model_preparation_config,
                dataset_creation_artifact=dataset_creation_artifact
            )
            ( train_dataloader, validation_dataloader,
              test_dataloader, model, model_preparation_artifact
            ) = model_preparation.prepare_model()
            logging.info("========== Model Preperation Execution Done ==========")
            
            # Model Training
            logging.info("========== Model Training Initialization Done ==========")
            model_training_config = config.get_model_training_config()
            model_training = ModelTraining(
                model_training_config=model_training_config,
                train_dataloader=train_dataloader,
                validation_dataloader=validation_dataloader,
                model=model
            )
            model_training_artifact = model_training.initiate_model_training()
            logging.info("========== Model Training Execution Done ==========")
            
            # Model Evaluation
            logging.info("========== Model Evaluation Initialization Done ==========")
            model_evaluation_config = config.get_model_evaluation_config()
            model_evaluation = ModelEvaluation(
                model_evaluation_config=model_evaluation_config,
                model_training_artifact=model_training_artifact,
                test_dataloader=test_dataloader,
                model=model,
                device=model_training.device
            )
            model_evaluation_artifact = model_evaluation.initiate_model_evaluation()
            logging.info("========== Model Evaluation Execution Done ==========")
            
        except Exception as error:
            raise CustomException(error,sys) 
