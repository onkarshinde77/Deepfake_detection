import sys

from src.config.configuration import ConfigurationManager
from src.components.data_ingestion import DataIngestion
from exception.exception import CustomException


try:

    configuration = ConfigurationManager()
    data_ingestion_config = configuration.get_data_ingestion_config()
    data_ingestion = DataIngestion(data_ingestion_config)
    data_ingestion_artifact = data_ingestion.initiate_data_ingestion()
    print("\nData Ingestion completed successfully.\n")
    print(data_ingestion_artifact)

except Exception as error:
    raise CustomException(error, sys)