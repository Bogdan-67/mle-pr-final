from pydantic import BaseModel, Field
from typing import List

class PredictRequest(BaseModel):
    features: List[float] = Field(..., example=[0.1, 2.3, 4.5], min_items=3)

class PredictResponse(BaseModel):
    recs: List[int]