"""
FastAPI service exposing /body-measure: takes a height, weight, and full-body
photo, and returns body measurements in inches.

Run with:
    uvicorn backend.main:app --reload
"""
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend import measurement

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["nlf_model"] = measurement.load_nlf_model()
    STATE["body_models"] = measurement.load_smplx_body_models()
    yield
    STATE.clear()


app = FastAPI(title="Body Measurements API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/body-measure")
async def body_measure(
    height: float = Form(..., description="Height in cm", gt=0),
    weight: float = Form(..., description="Weight in kg", gt=0),
    gender: Literal["male", "female"] = Form(
        ..., description="Body-model gender: male or female"
    ),
    image: UploadFile = File(..., description="Full-body photo"),
):
    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")

    try:
        betas = measurement.detect_betas(STATE["nlf_model"], image_bytes)
        measurements_cm = measurement.fit_and_measure(
            betas,
            STATE["body_models"][gender],
            gender=gender,
            height_cm=height,
            weight_kg=weight,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to process image: {exc}") from exc
   
    measurements_in = measurement.measurements_to_inches(measurements_cm)
    return measurement.to_api_output(measurements_in)
