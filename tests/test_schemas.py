import pytest
from pydantic import ValidationError

from api.schemas import PredictionRequest, ResultResponse



VALID_FEATURES = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}


def test_prediction_request_accepts_valid_features():
    request = PredictionRequest.model_validate(VALID_FEATURES)

    assert request.model_dump() == VALID_FEATURES

def test_prediction_request_requires_all_measurements():
    incomplete_features = VALID_FEATURES.copy()
    del incomplete_features["petal_width"]

    with pytest.raises(ValidationError):
        PredictionRequest.model_validate(incomplete_features)

def test_result_response_allows_queued_without_prediction():
    result = ResultResponse(task_id="task-123", status="queued")

    assert result.prediction is None


def test_result_response_rejects_unknown_status():
    with pytest.raises(ValidationError):
        ResultResponse(task_id="task-123", status="unknown")