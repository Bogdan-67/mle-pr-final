from fastapi import FastAPI
from contextlib import asynccontextmanager
from service.ml.model import model_wrapper
from service.api.v1 import predict

@asynccontextmanager
async def lifespan(app: FastAPI):
    model_wrapper.load("service/ml/artifacts/model.pkl")
    yield
    del model_wrapper.model

app = FastAPI(title="Ecom Recs Microservice", lifespan=lifespan)

app.include_router(predict.router, prefix="/api/v1")

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": model_wrapper.model is not None}