# NeuraMind Machine Learning Inference Service

This repository houses the standalone, production-ready **Machine Learning Inference Service** for the NeuraMind project. It wraps a trained Support Vector Machine (SVM) classifier with a Radial Basis Function (RBF) kernel inside a high-performance **FastAPI** REST API.

---

## 1. Project Overview

The **NeuraMind Machine Learning Inference Service** provides a remote, server-side deployment of NeuraMind's predictive model. Designed for cloud-based screening workflows, automated API integration, and clinical research interfaces, it exposes endpoints for running real-time risk predictions on cognitive-affective distress.

### Attribution & Context
* **Project Relationship**: This is the dedicated server-side ML deployment component of the **NeuraMind** mental health screening project.
* **On-Device vs. Remote Inference**: The primary NeuraMind application is a mobile and web application built using Flutter/Dart that performs **on-device, offline-capable client-side inference** using hardcoded model parameters. This repository exists as a **separate, decoupled server-side alternative** utilizing FastAPI for remote inference, automated pipeline verification, and external system integrations.
* **Integration Status**: Note that the core Flutter client-side app runs its own independent Dart port of the SVM coefficients and does not directly query this API; this service provides a server-side equivalent and testing sandbox.

---

## 2. System Architecture

The microservice architecture decouples model hosting and parsing logic from the frontend representation, enabling scalable inference.

```
                    +------------------------------------+
                    |        Client Application          |
                    |  (e.g., Web API client, script)    |
                    +-----------------+------------------+
                                      |
                           (HTTP POST | /predict)
                                      v
                    +------------------------------------+
                    |          FastAPI Service           |
                    |       [app/main.py] Entry          |
                    +-----------------+------------------+
                                      |
                     (Passes schema to predict module)
                                      v
                    +------------------------------------+
                    |        [app/predict.py]            |
                    |   1. Parse & preprocess input      |
                    |   2. Standardize raw vector        |
                    |   3. Run SVM inference pipeline    |
                    +--------+-----------------+---------+
                             |                 |
                             v                 v
                    +----------------+ +-----------------+
                    |  StandardScaler| |  SVM RBF Model  |
                    |  (scaler.pkl)  | |   (model.pkl)   |
                    +----------------+ +-----------------+
```

### Flow of Operations
1. **HTTP Request**: The client sends demographic details and somatic responses to `POST /predict`.
2. **Preprocessing**: The payload is parsed into an 11-dimensional raw feature vector, matching the exact demographic transformations and index selections of the training pipeline.
3. **Standardization**: Features are standardized using the pre-loaded `scaler.pkl` parameters.
4. **Inference**: The model (`model.pkl`) evaluates the kernel distance and coefficients, computing the final binary risk prediction, the boundary decision score, and the probability confidence.
5. **JSON Response**: Returns the classification prediction, a risk category string, probability confidence, and the SVM decision score.

---

## 3. Machine Learning Model & Deployment Approach

### A. Non-Circular, Target Leakage-Free Design
To prevent target leakage (which occurs when a model uses features directly derived from the target output it aims to predict), NeuraMind implements a **cross-subscale predictive architecture**:
* **Target Label (Ground Truth)**: Cognitive-Affective subscale risk ($\ge 5$ on the sum of PHQ-9 items 1, 2, 6, 7, and 9).
* **Predictive Features (11-Dimensions)**: 
  * **Demographics**: `Age` (continuous), `Residence Status` (binary: hostelite=1.0, dayscholar=0.0), and `Location` (one-hot encoded to 5 regional features).
  * **Somatic Subscale items**: PHQ-9 Item 3 (Sleep Issues), Item 4 (Fatigue), Item 5 (Appetite Changes), and Item 8 (Psychomotor Changes).
  
Because the model has no exposure to the cognitive-affective target questions (Items 1, 2, 6, 7, 9) during training, it cannot learn the arithmetic sum, ensuring a genuine, clinically generalizable classification task.

### B. Machine Learning Modeling Results
The model parameters were verified using Stratified 5-Fold Cross-Validation (repeated 5 times) on patient data ($n = 299$):

| Classifier Model | CV Accuracy (Mean $\pm$ SD) | CV F1-Score | Area Under ROC Curve (AUC) |
| :--- | :---: | :---: | :---: |
| **SVM (RBF Kernel)** | **0.887 $\pm$ 0.046** | **0.849 $\pm$ 0.063** | **0.932** |
| Logistic Regression | 0.865 $\pm$ 0.049 | 0.817 $\pm$ 0.069 | 0.923 |
| Random Forest | 0.854 $\pm$ 0.044 | 0.803 $\pm$ 0.064 | 0.916 |

The Radial Basis Function SVM outperformed other methods and is deployed here.

### C. Mathematical Implementation

For a raw input vector $x \in \mathbb{R}^{11}$:

1. **Standardization**:
   Using training mean ($\mu$) and standard deviation ($\sigma$):
   $$z_j = \frac{x_j - \mu_j}{\sigma_j} \quad \forall j \in \{1, \dots, 11\}$$

2. **RBF Kernel Evaluation**:
   The RBF kernel computes the distance between the standardized input $z$ and each of the $N_{sv}$ support vectors $sv_i$:
   $$K(z, sv_i) = \exp\left(-\gamma \, \|z - sv_i\|^2\right)$$
   Where the Euclidean distance is:
   $$\|z - sv_i\|^2 = \sum_{j=1}^{11} (z_j - sv_{i,j})^2$$
   And $\gamma = 0.05$ is the kernel coefficient.

3. **Decision Boundary**:
   The decision boundary score is computed as:
   $$f(z) = \sum_{i=1}^{N_{sv}} (\text{dual\_coef}_i) \, K(z, sv_i) + b$$
   Where $\text{dual\_coef}_i = \alpha_i y_i$ and $b = -0.0244795$ is the model intercept.

4. **Risk Classification**:
   The binary classification output $\hat{y}$ is:
   $$\hat{y} = \begin{cases} 1 & \text{if } f(z) \ge 0 \quad \text{(Elevated Risk)} \\ 0 & \text{if } f(z) < 0 \quad \text{(Low Risk)} \end{cases}$$

---

## 4. Feature Preprocessing

The `app/predict.py` module mirrors the exact training configuration:
* **Location Mapping**: Converts the location string into 5 binary indicators:
  - `Location (Islamabad)`: Sets to 1.0 if the word "islamabad" is present.
  - `Location (Rawalpindi)`: Sets to 1.0 if the word "rawalpindi" is present.
  - `Location (Taxila/Wah)`: Sets to 1.0 if "taxila" or "wah" is present.
  - `Location (Lahore)`: Sets to 1.0 if "lahore" is present.
  - `Location (UET/University)`: Sets to 1.0 if "uet", "university", or "campus" is present.
* **Residence Status**: Maps to 1.0 if the string matches "hostel" or if a boolean `True` is received. Otherwise maps to 0.0.
* **PHQ Somatic Item Extraction**: Extracts the 3rd, 4th, 5th, and 8th items (indices 2, 3, 4, 7) from the 9-element PHQ answers array.

---

## 5. API Endpoints Specification

### GET `/`
Returns service status.
* **Response (200 OK)**:
  ```json
  {
    "service": "NeuraMind ML API",
    "status": "running"
  }
  ```

### GET `/health`
Monitoring health check endpoint.
* **Response (200 OK)**:
  ```json
  {
    "status": "healthy"
  }
  ```

### POST `/predict`
Runs inference on demographic data and survey scores.
* **Request Body Example**:
  ```json
  {
    "age": 21,
    "residence": "Hostel",
    "location": "islamabad",
    "phq_answers": [0, 0, 3, 3, 3, 0, 0, 3, 0]
  }
  ```
* **Response Body Example (200 OK)**:
  ```json
  {
    "prediction": 1,
    "risk": "Elevated",
    "confidence": 0.979,
    "decision_score": 1.0563
  }
  ```

Interactive Swagger documentation is available at `/docs` (e.g., `http://localhost:8000/docs`).

---

## 6. Project Structure

```text
neuramind-ml-inference-service/
├── .github/
│   └── workflows/
│       └── docker.yml        # CI config
├── app/
│   ├── __init__.py           # Package setup
│   ├── config.py             # Settings (reads MODEL_PATH, SCALER_PATH)
│   ├── main.py               # FastAPI router mapping
│   ├── model_loader.py       # Thread-safe joblib model container
│   ├── predict.py            # Preprocessing & inference pipeline
│   └── schemas.py            # Pydantic validation definitions
├── models/
│   ├── model.pkl             # Serialized SVM RBF Model weights
│   └── scaler.pkl            # Serialized StandardScaler weights
├── tests/
│   └── test_api.py           # Pytest unit tests
├── .dockerignore
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 7. Local Setup & Usage

### Setup Environment
1. Clone this repository:
   ```bash
   git clone <repository-url> neuramind-ml-inference-service
   cd neuramind-ml-inference-service
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the API
Start the FastAPI server locally using Uvicorn:
```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Access the Swagger documentation portal at `http://127.0.0.1:8000/docs`.

### Running Tests
Run the automated test suite locally to verify predictions, boundaries, and validation:
```bash
python -m pytest tests/
```

---

## 8. Containerization & Deployment

### Running with Docker
1. **Build the Docker Image**:
   ```bash
   docker build -t neuramind-ml-api .
   ```
2. **Run the Container**:
   ```bash
   docker run -d -p 8000:8000 --name neuramind-ml-container neuramind-ml-api
   ```
   Interact with the server via `http://localhost:8000`.

### Running with Docker Compose
To run using Docker Compose:
```bash
# Build and run container
docker compose up -d

# Check running status
docker compose ps

# View execution logs
docker compose logs -f

# Terminate execution
docker compose down
```

---

## 9. GitHub Actions CI Integration

The repository includes a `.github/workflows/docker.yml` file configuring continuous integration. On every `push` and `pull_request` to the `main` or `develop` branches, the runner automatically:
1. Checks out the repository.
2. Configures a Python 3.12 runner.
3. Installs requirements.
4. Executes `pytest` unit tests.
5. Performs a local Docker build test using `docker/build-push-action` to ensure image compilation compatibility (without requiring external registry credentials).
