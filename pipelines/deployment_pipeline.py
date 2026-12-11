import json

import numpy as np
import pandas as pd
from zenml import pipeline,step

import joblib
from pathlib import Path
from typing import Any


from pydantic import BaseModel

from pipelines.utils import get_data_for_test
from steps.clean_data import clean_data
from steps.config import ModelNameConfig
from steps.evaluation import evaluate_model
from steps.ingest_data import ingest_data
from steps.model_train import train_model


class DeploymentTriggerConfig(BaseModel):
    min_accuracy:float=0

@step(enable_cache=False)
def dynamic_importer()->str:
    data=get_data_for_test()
    return data


@step(enable_cache=False)
def save_model(model: Any) -> str:
    """Save the trained model locally."""

    model_dir = Path(__file__).resolve().parents[1] / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "linear_regression.joblib"

    joblib.dump(model, model_path)

    print(f"Model saved successfully: {model_path}")

    return str(model_path)



@step
def deployment_trigger(accuracy:float,config:DeploymentTriggerConfig):
    """
    Implements a simple model deployement trigger
    :param accuracy:
    :param config:
    :return:
    """

    return accuracy>=config.min_accuracy

class MLFlowDeploymentLoaderStepParameters(BaseModel):
    pipeline_name:str
    step_name:str
    running:bool=True




@step(enable_cache=False)
def predictor(data: str) -> np.ndarray:
    """Load the saved model and generate predictions."""

    model_path = (
        Path(__file__).resolve().parents[1]
        / "models"
        / "linear_regression.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. "
            "Run the deployment/training pipeline first."
        )

    model = joblib.load(model_path)

    input_data = json.loads(data)

    columns_for_df = [
        "payment_sequential",
        "payment_installments",
        "payment_value",
        "price",
        "freight_value",
        "product_name_lenght",
        "product_description_lenght",
        "product_photos_qty",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ]

    df = pd.DataFrame(
        input_data["data"],
        columns=columns_for_df,
    )

    prediction = model.predict(df)

    print("Predictions:", prediction)

    return np.asarray(prediction)









@pipeline(enable_cache=False)
def continuous_deployment_pipeline(
    data_path: str,
):
    df = ingest_data(data_path)

    X_train, X_test, y_train, y_test = clean_data(df)

    mn = ModelNameConfig(
        model_name="LinearRegression"
    )

    model = train_model(
        X_train,
        X_test,
        y_train,
        y_test,
        mn,
    )

    r2_score, rmse = evaluate_model(
        model,
        X_test,
        y_test,
    )

    print("R2 score:", r2_score)
    print("RMSE:", rmse)

    # Save the model locally instead of starting
    # the ZenML MLflow daemon deployment.
    save_model(model)



@pipeline(enable_cache=False)
def inference_pipeline():

    data = dynamic_importer()

    prediction = predictor(data=data)

    return prediction







