import logging
import pandas as pd
from zenml import step

class IngestData:
    """
    Ingesting the data from the data_path
    """

    def __init__(self,data_path:str):
        self.data_path=data_path

    def get_data(self):
        logging.info(f"ingesting data from {self.data_path}")
        return pd.read_csv(self.data_path)

@step
def ingest_data(data_path:str)->pd.DataFrame:
    """
    Ingesting the data from the data_path
    :param data_path: path to the data file
    :return: pd.DataFrame
    """

    try:
        ingest_data=IngestData(data_path)
        df=ingest_data.get_data()
        return df

    except Exception as e:
        logging.error(f"failed {e}")
        raise e
