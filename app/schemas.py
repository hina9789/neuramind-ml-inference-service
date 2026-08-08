from typing import List, Union
from pydantic import BaseModel, Field, field_validator

class PredictRequest(BaseModel):
    age: int = Field(..., ge=0, le=120, description="Age of the participant")
    residence: Union[str, bool] = Field(..., description="Residence status (e.g., 'Hostel', 'Dayscholar', or a boolean where True/Hostel maps to 1)")
    location: str = Field(..., description="Location or city name")
    phq_answers: List[int] = Field(..., description="Array of 9 PHQ-9 responses (each score must be between 0 and 3)")

    @field_validator("phq_answers")
    @classmethod
    def validate_phq_answers(cls, v: List[int]) -> List[int]:
        if len(v) != 9:
            raise ValueError("PHQ answers list must contain exactly 9 elements.")
        for score in v:
            if score < 0 or score > 3:
                raise ValueError("Each score in phq_answers must be between 0 and 3 inclusive.")
        return v

class PredictResponse(BaseModel):
    prediction: int = Field(..., description="Binary classification result: 1 for Elevated Risk, 0 for Low Risk")
    risk: str = Field(..., description="Risk label: 'Elevated' or 'Low'")
    confidence: float = Field(..., description="Model probability confidence for elevated risk (between 0.0 and 1.0)")
    decision_score: float = Field(..., description="Distance to SVM decision boundary")
