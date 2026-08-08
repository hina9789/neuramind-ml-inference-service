import os
import joblib
from app.config import settings

class ModelContainer:
    def __init__(self) -> None:
        self.model = None
        self.scaler = None

    def load_artifacts(self) -> None:
        """Load scaler and model into memory if they aren't already loaded."""
        if self.model is not None and self.scaler is not None:
            return
            
        model_path = settings.MODEL_PATH
        scaler_path = settings.SCALER_PATH
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model pkl file not found at: {model_path}")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler pkl file not found at: {scaler_path}")
            
        try:
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            print(f"Loaded ML model from {model_path}")
            print(f"Loaded Scaler from {scaler_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load joblib model artifacts: {str(e)}")

model_container = ModelContainer()
