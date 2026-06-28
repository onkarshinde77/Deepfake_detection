import sys

from src.config.configuration import ConfigurationManager
from src.components.data_ingestion import DataIngestion
from src.components.video_validation import VideoValidation
from src.exception.exception import CustomException
from src.components.frame_extraction import FrameExtraction
from src.components.face_detection import FaceDetection
from src.components.dataset_creation import DatasetCreation

try:
    configuration = ConfigurationManager()

    # Stage 1 : Data Ingestion
    data_ingestion_config = configuration.get_data_ingestion_config()
    data_ingestion = DataIngestion(data_ingestion_config)
    data_ingestion_artifact = data_ingestion.initiate_data_ingestion()
    print("\nData Ingestion completed successfully.\n")
    print(data_ingestion_artifact)

    # Stage 2 : Video Validation
    video_validation_config = configuration.get_video_validation_config(
        data_ingestion_artifact=data_ingestion_artifact
    )
    video_validation = VideoValidation(
        video_validation_config=video_validation_config,
        data_ingestion_artifact=data_ingestion_artifact
    )
    video_validation_artifact = video_validation.initiate_video_validation()
    print("\nVideo Validation completed successfully.\n")
    print(video_validation_artifact)

    # Stage 3 : Frame Extraction
    frame_extraction_config = configuration.get_frame_extraction_config(
        video_validation_artifact=video_validation_artifact
    )
    frame_extraction = FrameExtraction(
        frame_extraction_config=frame_extraction_config,
        video_validation_artifact=video_validation_artifact
    )
    frame_extraction_artifact = frame_extraction.initiate_frame_extraction()
    print("\nFrame Extraction completed successfully.\n")
    print(frame_extraction_artifact)
    
    
    # Stage 4 : Face Detection
    face_detection_config = configuration.get_face_detection_config(
        frame_extraction_artifact=frame_extraction_artifact
    )
    face_detection = FaceDetection(
        face_detection_config=face_detection_config,
        frame_extraction_artifact=frame_extraction_artifact
    )
    face_detection_artifact = face_detection.initiate_face_detection()
    print("\nFace Detection completed successfully.\n")
    print(face_detection_artifact)
    
    # Stage 5 : Dataset Creation
    dataset_creation_config = configuration.get_dataset_creation_config(
        face_detection_artifact=face_detection_artifact
    )
    dataset_creation = DatasetCreation(
        dataset_creation_config=dataset_creation_config,
        face_detection_artifact=face_detection_artifact
    )
    dataset_creation_artifact = dataset_creation.initiate_dataset_creation()
    print("\nDataset Creation completed successfully.\n")
    print(dataset_creation_artifact)
except Exception as error:
    raise CustomException(error, sys)