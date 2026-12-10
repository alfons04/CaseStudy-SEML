from typing import Literal

from pydantic import BaseModel


class PredictionRequest(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


class PredictionResponse(BaseModel):
    task_id: str

class ResultResponse(BaseModel):
    task_id: str
    status: Literal["queued", "completed"]
    prediction: str | None=None