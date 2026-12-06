import json
import logging
import os
from redis import Redis
from api.schemas import PredictRequest, ResultResponse
from ml_model.model import load_model, predict

QUEUE_NAME = "Prediction-Queue"
logger = logging.getLogger("worker")

redis_client = Redis.from_url(
    os.getenv("REDIS_URL", "redis://localhost:6379/0"),
    decode_responses=True,
    socket_connect_timeout=2,
    socket_timeout=None,
)

def main():
    while True:
        queue_name, raw_job = redis_client.blpop(keys=[QUEUE_NAME], timeout=None)
        job = json.loads(raw_job)
        task_id = job["task_id"]
        features = job["features"]
        logger.info(f"Read task {task_id}")
        logger.info(f"Starting prediction for {task_id}")
        prediction = predict(**features)
        result = ResultResponse(task_id=task_id, prediction=prediction, status="completed")

        redis_client.set(f"result:{task_id}", result.model_dump_json())
        logger.info(f"Finished task {task_id} with status {result.status}")

            
        



if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()