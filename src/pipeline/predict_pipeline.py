import sys
from pathlib import Path

from src.logger.logger import logging
from src.exception.exception import CustomException

from src.config.configuration import ConfigurationManager
from src.components.model_preparation import ModelPreparation
from src.components.prediction import Prediction


class PredictionPipeline:
    def __init__(self):
        try:
            config = ConfigurationManager()
            logging.info("======== Model Preparation Initialization Done ========")
            model_preparation_config = config.get_model_preparation_config()
            model_preparation = ModelPreparation(
                model_preparation_config=model_preparation_config,
                dataset_creation_artifact=None   # not needed for inference
            )     
            model = model_preparation.build_model_for_inference()
            logging.info("======== Model Preparation Execution Done ========")
            # Prediction
            logging.info("======== Prediction Initialization Done ========")
            prediction_config = config.get_prediction_config()
            self.prediction = Prediction(
                prediction_config=prediction_config,
                model=model
            )
        except Exception as error:
            raise CustomException(error, sys)

    def predict(self, video_path: Path):
        try:
            prediction_artifact = self.prediction.initiate_prediction(video_path=video_path)
            logging.info("======== Prediction Execution Done ========")
            return prediction_artifact
        except Exception as error:
            raise CustomException(error, sys)


if __name__ == "__main__":
    pipeline = PredictionPipeline()
    while True:
        try:
            path = input("Enter the path to the video: ").strip()
            path = Path(rf"./{path}")
            if path.exists():
                prediction_artifact = pipeline.predict(video_path=path)
                print(prediction_artifact)
            else:
                print("Path does not exist")
        except Exception as error:
            raise CustomException(error, sys)