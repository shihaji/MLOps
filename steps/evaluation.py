
import logging
from typing import Tuple,Annotated

from zenml import step
import pandas as pd
from src.evaluate import MSE,R2Score,RMSE
from sklearn.base import RegressorMixin
from zenml.client import Client
import mlflow

experiment_tracker=Client().active_stack.experiment_tracker


@step(experiment_tracker=experiment_tracker.name)
def evaluate_model(model:RegressorMixin,X_test:pd.DataFrame,y_test:pd.Series)->Tuple[
    Annotated[float,"r2_score"],
    Annotated[float,"mse"]]:

    try:
        prediction =model.predict(X_test)
        mse=MSE().calculate_scores(y_test,prediction)
        mlflow.log_metric("mse",mse)
        rmse=RMSE().calculate_scores(y_test,prediction)
        mlflow.log_metric("rmse",rmse)
        r2_score=R2Score().calculate_scores(y_test,prediction)
        mlflow.log_metric("r2_score",r2_score)
        return r2_score,mse
    except Exception as e:
        logging.error("MSE:{}".format(e))
        raise e
