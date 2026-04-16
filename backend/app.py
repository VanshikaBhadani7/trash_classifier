"""FastAPI backend for the Trash Classifier application."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from model import get_class_names, predict_image_bytes


# Create the FastAPI application instance.
app = FastAPI(title="Trash Classifier API", version="1.0.0")

# Allow frontend origins for local development. Support both localhost and 127.0.0.1
# because browsers treat them as different origins.
default_origins = "http://localhost:5173,http://127.0.0.1:5173"
allowed_origins = os.environ.get("CORS_ORIGINS", default_origins).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in allowed_origins if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint used by monitors or quick connectivity checks."""
    return {"status": "ok"}


@app.get("/")
def root() -> dict[str, str]:
    """Root endpoint that returns quick API metadata and available routes."""
    return {
        "message": "Trash Classifier API is running. Visit /docs for Swagger UI.",
        "health": "/health",
        "classes": "/classes",
        "predict": "/predict",
    }


@app.get("/classes")
def classes() -> dict[str, list[str]]:
    """Return the list of class names supported by the trained model."""
    return {"classes": [str(x) for x in get_class_names()]}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    """Accept an uploaded image and return the predicted trash class with probabilities."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    image_bytes = await file.read()
    try:
        probs = predict_image_bytes(image_bytes)
    except Exception as e:
        # Model or image decoding errors are reported as bad requests.
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}") from e

    class_names = get_class_names()
    top_idx = int(np.argmax(probs))
    return {
        "predicted_class": str(class_names[top_idx]),
        "probabilities": {str(class_names[i]): float(probs[i]) for i in range(len(class_names))},
    }
