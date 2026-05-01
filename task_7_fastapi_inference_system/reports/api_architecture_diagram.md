# API System Architecture

As required by Task 7, here is the architecture diagram identifying the components of the FastAPI inference system.

```mermaid
graph TD
    Client((Client)) --> |HTTP POST /predict| Gateway
    Client --> |HTTP GET /health| Gateway

    subgraph "FastAPI Application (Port 8000)"
        Gateway[API Gateway / Routing]
        
        Middleware[Latency Logging Middleware]
        Validation[Pydantic Validation Layer]
        Exception[Custom Exception Handler]
        
        Gateway --> Middleware
        Middleware --> Validation
        Validation -.-> |Validation Fails| Exception
        Exception -.-> |422 Unprocessable Entity| Gateway
        
        Validation --> |Valid Payload| PredictLogic[Prediction Logic]
        
        subgraph "Lifespan Cache"
            ModelCache[In-Memory Model Cache]
            VocabCache[In-Memory Vocab Cache]
        end
        
        PredictLogic --> |Extracts features| VocabCache
        PredictLogic --> |Predicts probabilities| ModelCache
        
        PredictLogic --> Response[Response Formatting]
    end
    
    Response --> Gateway
    Gateway --> |200 OK Response| Client

    subgraph "MLFlow Service (Port 5000)"
        MLFlowRegistry[(MLFlow Model Registry)]
    end
    
    MLFlowRegistry -.-> |Loaded at Startup| ModelCache
```

## Component Descriptions
- **Client**: Any HTTP client (e.g., Postman, web app) sending requests to the API.
- **API Gateway**: The entry point of the FastAPI app managing routes (`/predict`, `/health`).
- **Latency Logging Middleware**: Intercepts requests to compute execution time and logs a `WARNING` if latency exceeds 200ms.
- **Pydantic Validation Layer**: Strictly validates incoming payloads (e.g., `< 1000 chars`, `no empty strings`, `no HTML-only strings`).
- **Custom Exception Handler**: Catches Pydantic `RequestValidationError`s and standardizes the output to a specific 422 JSON format.
- **Lifespan Cache**: The context manager that runs on startup to fetch the latest `Production` model from the MLFlow Registry and cache it in memory. This prevents the severe performance penalty of loading the model from disk on every single request.
- **Prediction Logic**: Cleans the text, maps it to the cached TF-IDF vocabulary, and calls the model.
- **Response Formatting**: Packages the prediction class and confidence scores into the final JSON response.
