import time
import logging
import re
import json
import os
from logging.handlers import RotatingFileHandler
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import mlflow
from mlflow.tracking import MlflowClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import numpy as np
from pathlib import Path

# Setup logging (Console + Rotating File)
logger = logging.getLogger("inference_api")
logger.setLevel(logging.INFO)
log_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

console_handler = logging.StreamHandler()
console_handler.setFormatter(log_formatter)
logger.addHandler(console_handler)

file_handler = RotatingFileHandler("api_requests.log", maxBytes=5*1024*1024, backupCount=3)
file_handler.setFormatter(log_formatter)
logger.addHandler(file_handler)

# Global state
MODEL = None
VECTORIZER = None
MODEL_VERSION = "Unknown"
MODEL_STAGE = "Unknown"
MODEL_F1 = 0.0
LOAD_TIMESTAMP = None
DATASET = None
DATASET_MATRIX = None
MLFLOW_CLIENT = None
RUN_ID = None
CLASSES = ['fake', 'real', 'satire'] 

root = Path(__file__).resolve().parents[2]
artifacts_dir = root / "task_6_mlflow_experiment_tracking" / "artifacts"
mlruns_dir = root / "task_6_mlflow_experiment_tracking" / "mlruns"
data_path = root / "task_1_data_sourcing_reliability" / "artifacts" / "task1_final_dataset.csv"
mlflow.set_tracking_uri(f"file:///{mlruns_dir.as_posix()}")

limiter = Limiter(key_func=get_remote_address)

def clean_text(text: str) -> str:
    text = str(text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http[s]?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = re.sub(r"([!?.,]){2,}", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text

@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL, VECTORIZER, MODEL_VERSION, MODEL_STAGE, MODEL_F1, LOAD_TIMESTAMP
    global DATASET, DATASET_MATRIX, MLFLOW_CLIENT, RUN_ID
    
    logger.info("Lifespan: Starting up and loading resources into memory...")
    try:
        MLFLOW_CLIENT = MlflowClient()
        model_name = "PakSentinel_Classifier"
        prod_versions = MLFLOW_CLIENT.get_latest_versions(model_name, stages=["Production"])
        
        if not prod_versions:
            logger.warning("No Production model found! Loading latest version.")
            all_versions = MLFLOW_CLIENT.search_model_versions(f"name='{model_name}'")
            if not all_versions:
                raise RuntimeError("No models found in registry.")
            target_version = all_versions[0]
        else:
            target_version = prod_versions[0]
            
        MODEL_VERSION = target_version.version
        MODEL_STAGE = target_version.current_stage
        RUN_ID = target_version.run_id
        
        model_uri = MLFLOW_CLIENT.get_model_version_download_uri(model_name, MODEL_VERSION)
        model_uri = model_uri.replace("C:/Users/musta/OneDrive/Desktop/PakSentinel", "/app")
        model_uri = model_uri.replace("C:\\Users\\musta\\OneDrive\\Desktop\\PakSentinel", "/app")
            
        MODEL = mlflow.sklearn.load_model(model_uri)
        LOAD_TIMESTAMP = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        logger.info(f"Model version {MODEL_VERSION} loaded.")
        
        # Load run metrics for F1
        run = MLFLOW_CLIENT.get_run(RUN_ID)
        MODEL_F1 = run.data.metrics.get("f1_weighted", 0.0)
        
        # Load Vocab
        vocab_files = list(artifacts_dir.glob("vocab_*.json"))
        if not vocab_files:
            raise FileNotFoundError("Vocabulary file not found.")
        with open(vocab_files[0], "r") as f:
            vocab = json.load(f)
            
        VECTORIZER = TfidfVectorizer(vocabulary=vocab)
        VECTORIZER.use_idf = False
        VECTORIZER.norm = 'l2'
        VECTORIZER.fit(["dummy text"])
        
        # Load Dataset for Retrieval endpoint
        logger.info("Loading dataset for /retrieve/similar...")
        df = pd.read_csv(data_path)
        df = df[['text', 'label']].dropna().copy()
        df['clean_text'] = df['text'].astype(str).apply(clean_text)
        # We limit the dataset size in memory if needed, but 5000 is small enough
        DATASET = df
        DATASET_MATRIX = VECTORIZER.transform(DATASET['clean_text'])
        logger.info("Resources loaded successfully.")
        
    except Exception as e:
        logger.error(f"Lifespan error: {e}")
        
    yield
    
    logger.info("Lifespan: Releasing resources...")
    MODEL = None
    VECTORIZER = None
    DATASET = None
    DATASET_MATRIX = None

app = FastAPI(lifespan=lifespan, title="PakSentinel Inference API")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    formatted_errors = []
    for err in errors:
        formatted_errors.append({
            "field": " -> ".join([str(x) for x in err["loc"]]),
            "message": err["msg"]
        })
    return JSONResponse(status_code=422, content={"error": "Unprocessable Entity", "details": formatted_errors})

@app.middleware("http")
async def latency_logger(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000
    
    msg = f"{request.method} {request.url.path} - {response.status_code} - {duration_ms:.2f}ms"
    if duration_ms > 200:
        logger.warning(f"LATENCY WARNING: {msg}")
    else:
        logger.info(msg)
    return response

# Models
class TextPayload(BaseModel):
    text: str = Field(..., min_length=10, max_length=10000, description="10 to 10,000 characters.")
    
    @field_validator('text')
    def validate_text(cls, v):
        if not re.sub(r"<[^>]+>", "", v).strip():
            raise ValueError("Text cannot contain only HTML tags.")
        return v

class BatchPayload(BaseModel):
    texts: list[str] = Field(..., min_items=1, max_items=100)
    
    @field_validator('texts')
    def validate_texts(cls, v):
        for t in v:
            if not t or len(t) < 10 or len(t) > 10000:
                raise ValueError("Each text must be between 10 and 10,000 chars.")
            if not re.sub(r"<[^>]+>", "", t).strip():
                raise ValueError("Texts cannot be only HTML tags.")
        return v

class RetrievePayload(BaseModel):
    text: str = Field(..., min_length=10, max_length=10000)
    top_k: int = Field(5, ge=1, le=20)

class PreprocessPayload(BaseModel):
    text: str
    remove_stopwords: bool = True

@app.get("/health")
async def health_check():
    return {
        "model_name": "PakSentinel_Classifier",
        "version": MODEL_VERSION,
        "stage": MODEL_STAGE,
        "f1_score": MODEL_F1,
        "load_timestamp": LOAD_TIMESTAMP
    }

@app.post("/preprocess")
async def preprocess(payload: PreprocessPayload):
    start = time.perf_counter()
    cleaned = clean_text(payload.text)
    tokens = re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?|\d+", cleaned)
    
    removed = []
    if payload.remove_stopwords:
        from nltk.corpus import stopwords
        try:
            sw = set(stopwords.words("english"))
        except:
            sw = set()
        kept = []
        for t in tokens:
            if t in sw:
                removed.append(t)
            else:
                kept.append(t)
        tokens = kept
        
    duration_ms = (time.perf_counter() - start) * 1000
    return {
        "tokens": tokens,
        "removed_stopwords": removed,
        "processing_time_ms": duration_ms
    }

@app.post("/classify")
@limiter.limit("100/minute")
async def classify(request: Request, payload: TextPayload):
    if MODEL is None: raise HTTPException(503, "Model not loaded.")
    cleaned = clean_text(payload.text)
    x = VECTORIZER.transform([cleaned])
    
    pred_idx = MODEL.predict(x)[0]
    prob = MODEL.predict_proba(x)[0]
    
    pred_class = str(pred_idx)
    model_classes = MODEL.classes_
    class_probabilities = {str(c): float(p) for c, p in zip(model_classes, prob)}
    
    # Top contributing features
    top_features = []
    if hasattr(MODEL, 'coef_'):
        # For Logistic Regression
        feature_names = VECTORIZER.get_feature_names_out()
        x_array = x.toarray()[0]
        # Get active features in this text
        active_indices = np.where(x_array > 0)[0]
        if len(active_indices) > 0:
            class_idx = list(model_classes).index(pred_idx) if pred_idx in model_classes else 0
            # binary vs multiclass coef shape
            if MODEL.coef_.shape[0] == 1:
                coef = MODEL.coef_[0]
            else:
                coef = MODEL.coef_[class_idx]
                
            contributions = [(feature_names[i], float(coef[i] * x_array[i])) for i in active_indices]
            contributions.sort(key=lambda x: abs(x[1]), reverse=True)
            top_features = [{"feature": k, "weight": v} for k, v in contributions[:10]]
            
    confidence = max(class_probabilities.values())
    
    return {
        "prediction": pred_class,
        "confidence": confidence,
        "probabilities": class_probabilities,
        "top_contributing_features": top_features
    }

@app.post("/classify/batch")
@limiter.limit("10/minute")
async def classify_batch(request: Request, payload: BatchPayload):
    if MODEL is None: raise HTTPException(503, "Model not loaded.")
    cleaned_texts = [clean_text(t) for t in payload.texts]
    X = VECTORIZER.transform(cleaned_texts)
    
    preds = MODEL.predict(X)
    probs = MODEL.predict_proba(X)
    
    results = []
    model_classes = MODEL.classes_
    for i in range(len(preds)):
        class_probs = {str(c): float(p) for c, p in zip(model_classes, probs[i])}
        results.append({
            "prediction": str(preds[i]),
            "confidence": max(class_probs.values()),
            "probabilities": class_probs
        })
    return {"results": results}

@app.post("/retrieve/similar")
async def retrieve_similar(payload: RetrievePayload):
    if DATASET_MATRIX is None: raise HTTPException(503, "Dataset not loaded.")
    cleaned = clean_text(payload.text)
    query_vec = VECTORIZER.transform([cleaned])
    
    sims = cosine_similarity(query_vec, DATASET_MATRIX)[0]
    top_indices = np.argsort(sims)[-payload.top_k:][::-1]
    
    results = []
    for idx in top_indices:
        results.append({
            "text": DATASET.iloc[idx]['text'],
            "label": DATASET.iloc[idx]['label'],
            "similarity": float(sims[idx])
        })
    return {"similar_claims": results}

@app.get("/model/performance")
async def model_performance():
    if MLFLOW_CLIENT is None: raise HTTPException(503, "MLflow not loaded.")
    run = MLFLOW_CLIENT.get_run(RUN_ID)
    return {
        "metrics": run.data.metrics,
        "params": run.data.params,
        "run_id": RUN_ID,
        "model_version": MODEL_VERSION
    }
