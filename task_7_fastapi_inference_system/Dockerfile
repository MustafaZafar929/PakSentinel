FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY task_7_fastapi_inference_system/code/ ./task_7_fastapi_inference_system/code/
# We also need to map the MLflow mlruns and artifacts during runtime via docker-compose volumes

EXPOSE 8000

CMD ["uvicorn", "task_7_fastapi_inference_system.code.app:app", "--host", "0.0.0.0", "--port", "8000"]
