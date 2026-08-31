"""
FastAPI service exposing /body-measure: takes a height, weight, and full-body
photo, and returns body measurements in inches.

Run with:
    uvicorn backend.main:app --reload
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend import measurement

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["nlf_model"] = measurement.load_nlf_model()
    STATE["body_model"] = measurement.load_smplx_body_model()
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
    image: UploadFile = File(..., description="Full-body photo"),
):
    print(weight, height)
    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")

    try:
        betas = measurement.detect_betas(STATE["nlf_model"], image_bytes)
        measurements_cm = measurement.fit_and_measure(
            betas, STATE["body_model"], height_cm=height, weight_kg=weight
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to process image: {exc}") from exc
   
    measurements_in = measurement.measurements_to_inches(measurements_cm)
    print(measurement.to_api_output(measurements_in))
    return measurement.to_api_output(measurements_in)
