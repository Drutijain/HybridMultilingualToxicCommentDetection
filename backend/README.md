# Detoxify Backend Service

A small FastAPI backend for the Detoxify browser extension.

## Install

From the repository root:

```bash
python -m pip install -r backend/requirements.txt
python -m pip install -e .
```

The second command installs the local `detoxify` package so `backend/app.py` can import it.

## Run

```bash
python -m uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

## API

POST `/api/predict`

Body:

```json
{
  "text": "Selected comment text here"
}
```

Response includes:
- `severity`
- `scores`
- `highlight`
- `selected_html`
