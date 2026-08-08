import sys
from pathlib import Path
from fastapi.testclient import TestClient

# Add deployment directory to PYTHONPATH programmatically
sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.main import app

client = TestClient(app)

def test_read_root() -> None:
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "NeuraMind ML API"
    assert data["status"] == "running"

def test_health_check() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}

def test_predict_low_risk() -> None:
    payload = {
        "age": 21,
        "residence": "Dayscholar",
        "location": "islamabad",
        "phq_answers": [0, 0, 0, 0, 0, 0, 0, 0, 0]
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == 0
    assert data["risk"] == "Low"
    assert "confidence" in data
    assert "decision_score" in data
    assert data["decision_score"] < 0

def test_predict_elevated_risk() -> None:
    payload = {
        "age": 21,
        "residence": "Hostel",
        "location": "islamabad",
        "phq_answers": [0, 0, 3, 3, 3, 0, 0, 3, 0]
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == 1
    assert data["risk"] == "Elevated"
    assert "confidence" in data
    assert "decision_score" in data
    assert data["decision_score"] >= 0

def test_predict_residence_boolean() -> None:
    # Verify both True/False work as residence
    payload = {
        "age": 21,
        "residence": True,
        "location": "islamabad",
        "phq_answers": [0, 0, 3, 3, 3, 0, 0, 3, 0]
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["prediction"] == 1

def test_predict_invalid_score_boundaries() -> None:
    # score of 4 is invalid (must be 0-3)
    payload = {
        "age": 21,
        "residence": "Hostel",
        "location": "islamabad",
        "phq_answers": [0, 0, 4, 3, 3, 0, 0, 3, 0]
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert "detail" in response.json()

def test_predict_invalid_phq_length() -> None:
    # 8 items instead of 9
    payload = {
        "age": 21,
        "residence": "Hostel",
        "location": "islamabad",
        "phq_answers": [0, 0, 3, 3, 3, 0, 0, 3]
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_predict_missing_fields() -> None:
    # Missing location
    payload = {
        "age": 21,
        "residence": "Hostel",
        "phq_answers": [0, 0, 3, 3, 3, 0, 0, 3, 0]
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_predict_wrong_datatypes() -> None:
    # age cannot be parsed from location list
    payload = {
        "age": [21],
        "residence": "Hostel",
        "location": "islamabad",
        "phq_answers": [0, 0, 3, 3, 3, 0, 0, 3, 0]
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
