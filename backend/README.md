# Trash Classifier Backend (FastAPI)

## Run locally

```bash
cd backend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

## Endpoints

- `GET /health`
- `GET /classes`
- `POST /predict` (form-data `file`: image)

