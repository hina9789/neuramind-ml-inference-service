import numpy as np
from typing import Dict, Any, Union
from app.model_loader import model_container
from app.schemas import PredictRequest, PredictResponse

def preprocess_and_predict(request: PredictRequest) -> PredictResponse:
    # Ensure artifacts are loaded
    model_container.load_artifacts()
    model = model_container.model
    scaler = model_container.scaler
    
    if model is None or scaler is None:
        raise RuntimeError("Model or Scaler not loaded.")
        
    # Preprocess Location matching the Dart model's priority hierarchy
    loc = request.location.lower().strip()
    reg_isb = 0.0
    reg_rwp = 0.0
    reg_tax = 0.0
    reg_lhr = 0.0
    reg_uni = 0.0
    
    if 'islamabad' in loc:
        reg_isb = 1.0
    elif 'rawalpindi' in loc:
        reg_rwp = 1.0
    elif 'taxila' in loc or 'wah' in loc:
        reg_tax = 1.0
    elif 'lahore' in loc:
        reg_lhr = 1.0
    elif 'uet' in loc or 'university' in loc or 'campus' in loc:
        reg_uni = 1.0

    # Preprocess Residence status
    if isinstance(request.residence, bool):
        is_hostelite_val = 1.0 if request.residence else 0.0
    else:
        is_hostelite_val = 1.0 if 'hostel' in str(request.residence).lower() else 0.0

    # Map the selected somatic items (0-indexed indices: 2, 3, 4, 7 corresponding to Items 3, 4, 5, 8)
    item3 = float(request.phq_answers[2])
    item4 = float(request.phq_answers[3])
    item5 = float(request.phq_answers[4])
    item8 = float(request.phq_answers[7])

    # Reconstruct the 11-dimensional raw features vector
    raw_features = np.array([[
        float(request.age),
        reg_isb,
        reg_rwp,
        reg_tax,
        reg_lhr,
        reg_uni,
        is_hostelite_val,
        item3,
        item4,
        item5,
        item8
    ]], dtype=float)

    # Standardize features using the loaded StandardScaler
    scaled_features = scaler.transform(raw_features)

    # Execute SVM Model inference
    prediction_array = model.predict(scaled_features)
    prediction = int(prediction_array[0])
    
    # Calculate boundary decision score
    decision_score_array = model.decision_function(scaled_features)
    decision_score = float(decision_score_array[0])

    # Calculate classification confidence probability using SVM Platt scaling
    probs = model.predict_proba(scaled_features)[0]
    # Confidence is the probability of the predicted class
    confidence = float(probs[1]) if prediction == 1 else float(probs[0])
    
    # Label risk based on binary outcome
    risk = "Elevated" if prediction == 1 else "Low"

    return PredictResponse(
        prediction=prediction,
        risk=risk,
        confidence=round(confidence, 4),
        decision_score=round(decision_score, 4)
    )
