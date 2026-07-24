from src.pipeline.train_pipeline import TrainingPipeline
from src.logger.logger import logging


if __name__ == "__main__":
    logging.info("=*==*==*==*==*==*==*==*==*==*==*==*==*==*==*==*==*==*==*==*==*==*==*=")
    pipeline = TrainingPipeline()
    pipeline.init_training_pipeline()
    logging.info("=*==*==*==*==*==*==*==*==*==*==*==*==*==*==*==*==*==*==*==*==*==*==*=")
    
    
    