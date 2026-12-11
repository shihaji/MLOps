
from abc import ABC,abstractmethod
import logging
from sklearn.linear_model import LinearRegression


class Model(ABC):
    """
    Abstract class for model
    """
    @abstractmethod
    def train(self,X_train,y_train):
        """
           Train the model
        :param X_train: Training data
        :param y_tran: Training labels
        :return:
        """
        pass

class LinearRegressionModel(Model):

    def train(self,X_train,y_train,**kwargs):

      try:
        reg=LinearRegression(**kwargs)
        reg.fit(X_train,y_train)
        logging.info("Model training completed")
        return reg
      except Exception as e:
        logging.error(e)
        raise e





