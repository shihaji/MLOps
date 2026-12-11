
from zenml import step
import pandas as pd
import logging
from src.model_dev import LinearRegressionModel
from .config import ModelNameConfig
import mlflow

from zenml.client import Client

experiment_tracker=Client().active_stack.experiment_tracker


@step(experiment_tracker=experiment_tracker.name)
def train_model(
        X_train:pd.DataFrame,
        X_test:pd.DataFrame,
        y_train:pd.Series,
        y_test:pd.Series,
        config:ModelNameConfig
):
    """
    Trains the model on ingested data
    :param df:
    :return:
    """
    try:
        model=None
        if config.model_name == "LinearRegression":
            mlflow.sklearn.autolog()
            model = LinearRegressionModel().train(X_train, y_train)
            return model
        else:
            raise ValueError("model_name must be LinearRegression")
    except Exception as e:
        logging.error(e)
        raise e
