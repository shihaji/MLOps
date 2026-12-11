import logging
from abc import ABC, abstractmethod
import numpy as np
from sklearn.metrics import mean_squared_error,r2_score,root_mean_squared_error

class Evaluation(ABC):

    @abstractmethod
    def calculate_scores(self,y_true:np.ndarray,y_pred:np.ndarray):
        pass


class MSE(Evaluation):
    def calculate_scores(self,y_true:np.ndarray,y_pred:np.ndarray):
        try:
            logging.info("Calculating MSE")
            mse=mean_squared_error(y_true,y_pred)
            logging.info("MSE:{}".format(mse))
            return mse
        except Exception as e:
            logging.error("MSE:{}".format(e))
            raise e

class R2Score(Evaluation):
    def calculate_scores(self,y_true:np.ndarray,y_pred:np.ndarray):
        try:
            r2=r2_score(y_true,y_pred)
            logging.info("R2:{}".format(r2))
            return r2
        except Exception as e:
            logging.error("R2:{}".format(e))
            raise e

class RMSE(Evaluation):
    def calculate_scores(self,y_true:np.ndarray,y_pred:np.ndarray):
        try:
            rmse=root_mean_squared_error(y_true,y_pred)
            logging.info("RMSE:{}".format(rmse))
            return rmse
        except Exception as e:
            logging.error("RMSE:{}".format(e))
            raise e
