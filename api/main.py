from fastapi import FastAPI
from api.schemas import PredictionResponse, ResultResponse, PredictionRequest
from uuid import uuid4
from redis import Redis
import os
import json
from fastapi import HTTPException
from redis.exceptions import RedisError
import logging

TAG = "Iris Model"
QUEUE_NAME = "Prediction-Queue"

app = FastAPI(title="Iris Prediction API")
logger = logging.getLogger()

redis_client = Redis.from_url(
    os.getenv("REDIS_URL", "redis://localhost:6379/0"),
    decode_responses=True,
    socket_connect_timeout=2,
    socket_timeout=2,
)


@app.post("/predict", response_model=PredictionResponse, status_code=202, tags=[TAG])
def predict(request: PredictionRequest):
    task_id = str(uuid4())
    job = {"task_id": task_id, "features": request.model_dump()}
    try:
        redis_client.rpush(QUEUE_NAME, json.dumps(job))
    except RedisError as exc:
        logger.exception("Could not queue prediction task ", task_id)
        raise HTTPException(status_code=503,detail="Prediction queue unavailable")

    logger.info("Queued prediction task", task_id)
    return PredictionResponse(task_id=task_id)


    
@app.get("/result/{task_id}", response_model=ResultResponse, tags=[TAG])
def get_result(task_id: str):
    try:
        result = redis_client.get(f"result:{task_id}")
    except RedisError:
        logger.exception(f"Could not read prediction for task {task_id}")
        raise HTTPException(status_code=503, detail="Result store unavailable")

    if result is None:
        raise HTTPException(status_code=404, detail="Unknown task_id")

    return ResultResponse.model_validate_json(result)

    
    