
import logging

from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
from typing import Union, Any, Tuple
from sklearn.model_selection import train_test_split

class DataStrategy(ABC):
    """
    Abstract class for data strategies
    """

    @abstractmethod
    def handle_data(self, df: pd.DataFrame) -> Any:
        pass



class DataPreProcessStrategy(DataStrategy):
    """
     Strategy of the data preprocessor
    """
    def handle_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
          Preprocess data
        :param df:
        :return:
         """
        try:
            logging.info("preprocesing data")
            df= df.drop([
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
            "order_purchase_timestamp"
            ],axis=1)

            df["product_weight_g"]=df["product_weight_g"].fillna(df["product_weight_g"].mean())
            df["product_length_cm"]=df["product_length_cm"].fillna(df["product_length_cm"].mean())
            df["product_height_cm"]=df["product_height_cm"].fillna(df["product_height_cm"].mean())
            df["product_width_cm"]=df["product_width_cm"].fillna(df["product_width_cm"].mean())
            df["review_comment_message"]=df["review_comment_message"].fillna("no review")

            df=df.select_dtypes(include=[np.number])

            cols_to_drop=["customer_zip_code_prefix","order_item_id"]

            df=df.drop(cols_to_drop, axis=1)

            return df
        except Exception as e:
            logging.error(f"Error in preprocessing {e}")
            raise e


class DataDivideStrategy(DataStrategy):

    def handle_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        try:
            X=df.drop(['review_score'], axis=1)
            y=df['review_score']

            X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
            return X_train,X_test,y_train,y_test
        except Exception as e:
            logging.error(f"Error in preprocessing {e}")
            raise e



class DataCleaning:

    def __init__(self,data:pd.DataFrame,strategy:DataStrategy):
        self.data=data
        self.strategy=strategy

    def handle_data(self):
        try:
            return self.strategy.handle_data(self.data)
        except Exception as e:
            raise e


if __name__=="__main__":
    data1=pd.read_csv("../data/olist_customers_dataset.csv")
    data_cleaning=DataCleaning(data1,DataDivideStrategy())
    data_cleaning.handle_data()
