import sys
from pathlib import Path

from src.logger.logger import logging
from src.exception.exception import CustomException

from src.config.configuration import ConfigurationManager
from src.components.model_preparation import ModelPreparation
from src.components.prediction import Prediction


class PredictionPipeline:

    def __init__(self):
        pass

    def init_prediction_pipeline(self,video_path: Path):
        try:
            # Configuration
            logging.info("======== Configuration Initialization Done ========")
            config = ConfigurationManager()

            # Model Preparation
            logging.info("======== Model Preparation Initialization Done ========")
            model_preparation_config = (config.get_model_preparation_config())
            model_preparation = ModelPreparation(
                model_preparation_config=model_preparation_config
            )
            model = model_preparation.prepare_model()
            logging.info("======== Model Preparation Execution Done ========")

            # Prediction
            logging.info("======== Prediction Initialization Done ========")
            prediction_config = (
                config.get_prediction_config()
            )
            prediction = Prediction(
                prediction_config=prediction_config,
                model=model
            )
            prediction_artifact = prediction.initiate_prediction(
                video_path=video_path
            )
            logging.info("======== Prediction Execution Done ========")

            return prediction_artifact

        except Exception as error:
            raise CustomException(error, sys)


if __name__ == "__main__":

    pipeline = PredictionPipeline()
    prediction_artifact = pipeline.init_prediction_pipeline(video_path=Path("sample_video.mp4"))
    print(prediction_artifact)