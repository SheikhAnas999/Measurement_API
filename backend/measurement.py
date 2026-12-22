"""
Core body-measurement pipeline (NLF -> height/weight-fit SMPL-X -> measurements).
Refactored from scripts/measure_body.py to work in-memory (no CLI, no file-path
image loading) so it can be called from the FastAPI route in backend/main.py.
"""
import io
import os
import pathlib
import sys

import numpy as np
import torch
import torchvision
import trimesh
from PIL import Image
from scipy.optimize import brentq

DEVICE = torch.device("cpu")
BODY_DENSITY = 1010.0

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
NLF_MODEL_PATH = ROOT_DIR / "models" / "nlf_l_multi.torchscript"
SMPL_ANTHRO_DIR = ROOT_DIR / "SMPL-Anthropometry"
SMPLX_MODEL_PATHS = {
    "male": SMPL_ANTHRO_DIR / "data" / "smplx" / "SMPLX_MALE.npz",
    "female": SMPL_ANTHRO_DIR / "data" / "smplx" / "SMPLX_FEMALE.npz",
}

INCHES_ADJUSTMENT = {
    "shoulder breadth": 5.0,
    "inside leg height": 10.0,
    "arm left length": 3.5,
    "arm right length": 3.5,
    "neck circumference": 1.5,
}

# Maps the SMPL-Anthropometry measurement keys we expose to the output field
# names requested for the /body-measure API response.
OUTPUT_LABELS = {
    "arm right length": "Arm Length",
    "chest circumference": "Chest Size",
    "neck circumference": "Collar Size",
    "inside leg height": "Leg Length",
    "shoulder breadth": "Shoulder Width",
    "waist circumference": "Waist",
}

if not SMPL_ANTHRO_DIR.exists():
    sys.exit(f"SMPL-Anthropometry repo not found at {SMPL_ANTHRO_DIR}")
sys.path.insert(0, str(SMPL_ANTHRO_DIR))
# MeasureBody resolves "data/smplx" relative to CWD, so pin it once at import time.
os.chdir(SMPL_ANTHRO_DIR)
import smplx  # noqa: E402
from measure import MeasureBody  # noqa: E402
from measurement_definitions import STANDARD_LABELS  # noqa: E402


def load_nlf_model(model_path: pathlib.Path = NLF_MODEL_PATH):
    if not model_path.exists():
        raise FileNotFoundError(
            f"NLF weights not found at {model_path}. "
            f"Run: python scripts/download_nlf_model.py"
        )
    model = torch.jit.load(str(model_path), map_location=DEVICE).to(DEVICE).eval()
    return model


def load_smplx_body_models() -> dict[str, torch.nn.Module]:
    """Load the gender-specific SMPL-X meshes once for reuse by the API."""
    missing = [path for path in SMPLX_MODEL_PATHS.values() if not path.exists()]
    if missing:
        missing_paths = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"SMPL-X model(s) not found: {missing_paths}. "
            f"Run: python scripts/download_smpl_models.py"
        )
    return {
        gender: smplx.SMPLX(str(path), num_betas=10, use_pca=False).to(DEVICE).eval()
        for gender, path in SMPLX_MODEL_PATHS.items()
    }


MAX_IMAGE_SIDE = 512  # long side, px


def ensure_jpeg_bytes(image_bytes: bytes) -> bytes:
    """Normalize an uploaded image to JPEG, downscaled so its long side is at
    most MAX_IMAGE_SIDE. NLF requires JPEG input, and full-resolution phone
    photos (e.g. 4000px+) make the person detector silently find 0 people
    instead of erroring, so every upload gets capped here regardless of its
    original format or size."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        if img.mode != "RGB":
            img = img.convert("RGB")
        w, h = img.size
        long_side = max(w, h)
        if long_side > MAX_IMAGE_SIDE:
            scale = MAX_IMAGE_SIDE / long_side
            img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=92)
        return out.getvalue()


def detect_betas(nlf_model, image_bytes: bytes) -> torch.Tensor:
    image_bytes = ensure_jpeg_bytes(image_bytes)
    buffer = torch.frombuffer(bytearray(image_bytes), dtype=torch.uint8)
    image = torchvision.io.decode_image(buffer).to(DEVICE)  # (3, H, W) uint8
    frame_batch = image.unsqueeze(0)
    with torch.inference_mode():
        pred = nlf_model.detect_smpl_batched(frame_batch, model_name="smplx")
    betas = pred["betas"][0][0]
    return betas


def fit_and_measure(
    betas: torch.Tensor,
    body_model,
    gender: str,
    height_cm: float,
    weight_kg: float,
    up_axis: int = 1,
) -> dict:
    bm = body_model
    b0 = betas[:10].detach().cpu().float().reshape(1, 10).clone()
    faces = bm.faces

    def tpose_verts(b):
        with torch.no_grad():
            out = bm(
                betas=b,
                body_pose=torch.zeros(1, 63, device=DEVICE),
                global_orient=torch.zeros(1, 3, device=DEVICE),
            )
        return out.vertices[0].cpu().numpy()

    def height_scaled(b):
        v = tpose_verts(b)
        h = v[:, up_axis].max() - v[:, up_axis].min()
        return v * (height_cm / 100.0 / h)

    def mass_of(b):
        m = trimesh.Trimesh(vertices=height_scaled(b), faces=faces, process=False)
        if not m.is_watertight:
            trimesh.repair.fill_holes(m)
            trimesh.repair.fix_normals(m)
        return abs(m.volume) * BODY_DENSITY

    def residual(x):
        b = b0.clone()
        b[0, 1] = x
        return mass_of(b) - weight_kg

    lo, hi = -5.0, 5.0
    if residual(lo) * residual(hi) > 0:
        b_fit = b0
    else:
        b_fit = b0.clone()
        b_fit[0, 1] = brentq(residual, lo, hi, xtol=1e-3)

    measurer = MeasureBody("smplx", gender=gender.upper())
    measurer.from_verts(verts=torch.tensor(height_scaled(b_fit)))
    measurer.measure(measurer.all_possible_measurements)
    measurer.label_measurements(STANDARD_LABELS)
    return measurer.measurements


def measurements_to_inches(measurements: dict) -> dict:
    return {
        k: float(v) / 2.54 + INCHES_ADJUSTMENT.get(k, 0.0)
        for k, v in measurements.items()
    }


def to_api_output(measurements_inches: dict) -> dict:
    return {
        label: round(measurements_inches[key], 1)
        for key, label in OUTPUT_LABELS.items()
    }
