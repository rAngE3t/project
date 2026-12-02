
from pydantic import BaseModel, Field


class IrisInput(BaseModel):

    sepal_length: float = Field(gt=0, le=10)
    sepal_width: float = Field(gt=0, le=10)
    petal_length: float = Field(gt=0, le=10)
    petal_width: float = Field(gt=0, le=10)


class IrisPrediction(BaseModel):

    prediction: str
    prediction_id: int
    confidence: float
    model_name: str
