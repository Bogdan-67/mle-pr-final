from fastapi import APIRouter, HTTPException
from service.schemas.prediction import PredictRequest, PredictResponse
from service.ml.model import model_wrapper
import numpy as np

router = APIRouter()

@router.post("/predict", response_model=PredictResponse)
def get_prediction(request: PredictRequest):
    try:
        data = np.array(request.features).reshape(1, -1)
        
        recs = model_wrapper.predict(data)
        
        return PredictResponse(
            recs=recs
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))