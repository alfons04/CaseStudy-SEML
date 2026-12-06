ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim

WORKDIR /app

COPY infra/requirements.txt .

RUN python -m pip install --no-cache-dir -r requirements.txt

COPY api ./api
COPY worker/ ./worker/
COPY ml_model/*.py ./ml_model/

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]