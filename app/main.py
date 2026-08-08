from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.config import settings
from app.model_loader import model_container
from app.schemas import PredictRequest, PredictResponse
from app.predict import preprocess_and_predict

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load SVM model and scaler artifacts during API startup
    try:
        model_container.load_artifacts()
    except Exception as e:
        print(f"Startup warning: Could not load model artifacts. Details: {e}")
    yield

# Initialize FastAPI App
app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    lifespan=lifespan,
    description="Production-Ready Machine Learning Inference Service for NeuraMind Depression Screening"
)

@app.get("/")
def read_root() -> dict:
    """Returns basic service metadata and status."""
    return {
        "service": "NeuraMind ML API",
        "status": "running"
    }

@app.get("/health")
def health_check() -> dict:
    """Standard health check endpoint for monitoring."""
    return {
        "status": "healthy"
    }

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """
    Accepts demographic and somatic features, preprocesses them,
    and runs inference on the SVM model.
    """
    return preprocess_and_predict(request)
