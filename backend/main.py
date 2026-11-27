import os
from typing import Literal
from fastapi import FastAPI
import mlflow.pyfunc
import pandas as pd
from pydantic import BaseModel

app = FastAPI(title="Car Evaluation ML API")


MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


MODEL_NAME = "CarEvaluationModel"
MODEL_VERSION = "1"
model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{MODEL_VERSION}")


class CarFeatures(BaseModel):
    buying: Literal["low", "med", "high", "vhigh"]
    maint: Literal["low", "med", "high", "vhigh"]
    doors: Literal["2", "3", "4", "5more"]
    persons: Literal["2", "4", "more"]
    lug_boot: Literal["small", "med", "big"]
    safety: Literal["low", "med", "high"]


@app.get("/")
def health_check():
    return {"message": "ML API is running", "model": f"{MODEL_NAME} v{MODEL_VERSION}"}


@app.post("/predict")
def predict(features: CarFeatures):
    input_df = pd.DataFrame(
        [[
            features.buying,
            features.maint,
            features.doors,
            features.persons,
            features.lug_boot,
            features.safety,
        ]],
        columns=["buying", "maint", "doors", "persons", "lug_boot", "safety"],
    )


    prediction = model.predict(input_df)

    return {"prediction": str(prediction)}
