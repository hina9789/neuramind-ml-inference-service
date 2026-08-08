import os
from pathlib import Path

# Base directory of the deployment folder
BASE_DIR = Path(__file__).resolve().parent.parent

class Settings:
    PROJECT_NAME: str = "NeuraMind ML Inference Service"
    VERSION: str = "1.0.0"
    
    # Model and Scaler paths, fallback to default paths relative to BASE_DIR
    MODEL_PATH: str = os.getenv("MODEL_PATH", str(BASE_DIR / "models" / "model.pkl"))
    SCALER_PATH: str = os.getenv("SCALER_PATH", str(BASE_DIR / "models" / "scaler.pkl"))

settings = Settings()
