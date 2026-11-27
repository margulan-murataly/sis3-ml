# Car Evaluation ML API

A REST API for predicting car acceptability based on the classic **UCI Car Evaluation Dataset**. The machine learning model (Decision Tree) is served via **FastAPI** and containerized using **Docker**.

---

## Project & Model Overview
* **Dataset:** [UCI Car Evaluation Dataset](https://uci.edu) (1,728 instances, 6 ordinal categorical features).
* **Target Variable (`class`):** `unacc`, `acc`, `good`, `vgood`.
* **Preprocessing & Model:** `OrdinalEncoder` (preserving logical category order) + `DecisionTreeClassifier` (`scikit-learn`), serialized into `model.joblib`.

---

## Project Structure
```text
├── main.py              # FastAPI application (/ and /predict endpoints)
├── model.joblib         # Trained model and feature encoder
├── requirements.txt     # Python dependencies
├── Dockerfile           # Instructions to build the Docker image
└── README.md            # Project documentation
```

---

## Running with Docker (Recommended)

1. **Build the Docker image:**
   ```bash
   docker build -t car-eval-api .
   ```

2. **Run the container and expose port `8000`:**
   ```bash
   docker run -p 8000:8000 car-eval-api
   ```

3. **Test the API in your browser:**
   * Health check (`GET /`): `http://localhost:8000/`
   * Interactive Swagger UI docs: `http://localhost:8000/docs`

---

## Running Locally (Without Docker)

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

---

## API Usage Example (`POST /predict`)

**Request Body (JSON):**
```json
{
  "buying": "low",
  "maint": "low",
  "doors": "4",
  "persons": "4",
  "lug_boot": "big",
  "safety": "high"
}
```

**Response:**
```json
{
  "prediction": "vgood"
}
```