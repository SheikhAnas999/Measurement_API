"""
CPU port of the notebook: detect body shape from a photo with NLF, then fit
a height+weight-constrained SMPL-X mesh and print standard body measurements.

Usage:
    python scripts/measure_body.py --image photo.jpg --height 175.26 --weight 57.0
"""
import argparse
import csv
import pathlib
import sys

import io

import numpy as np
import torch
import torchvision
import trimesh
from PIL import Image
from scipy.optimize import brentq
import os

DEVICE = torch.device("cpu")
BODY_DENSITY = 1010.0
MAX_IMAGE_SIDE = 512  # long side, px


def load_nlf_model(model_path: pathlib.Path):
    if not model_path.exists():
        sys.exit(
            f"NLF weights not found at {model_path}. "
            f"Run: python scripts\\download_nlf_model.py"
        )
    model = torch.jit.load(str(model_path), map_location=DEVICE).to(DEVICE).eval()
    return model


def load_jpeg_bytes_capped(image_path: pathlib.Path) -> bytes:
    """Normalize the photo to JPEG, downscaled so its long side is at most
    MAX_IMAGE_SIDE. Full-resolution phone photos (4000px+) make the NLF
    person detector silently find 0 people instead of erroring."""
    with Image.open(image_path) as img:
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


def detect_betas(model, image_path: pathlib.Path) -> torch.Tensor:
    image_bytes = load_jpeg_bytes_capped(image_path)
    buffer = torch.frombuffer(bytearray(image_bytes), dtype=torch.uint8)
    image = torchvision.io.decode_image(buffer).to(DEVICE)  # (3, H, W) uint8
    frame_batch = image.unsqueeze(0)
    with torch.inference_mode():
        pred = model.detect_smpl_batched(frame_batch, model_name="smplx")
    betas = pred["betas"][0][0]
    return betas


def fit_and_measure(
    betas: torch.Tensor,
    smpl_anthro_dir: pathlib.Path,
    gender: str,
    height_cm: float,
    weight_kg: float,
    up_axis: int = 1,
):
    smpl_anthro_dir = smpl_anthro_dir.resolve()  # make absolute BEFORE any chdir
    sys.path.insert(0, str(smpl_anthro_dir))
    import smplx  # noqa: E402 (needs sys.path set first for local package resolution consistency)
    from measure import MeasureBody  # noqa: E402
    from measurement_definitions import STANDARD_LABELS  # noqa: E402

    smplx_model_path = smpl_anthro_dir / "data" / "smplx" / f"SMPLX_{gender.upper()}.npz"
    if not smplx_model_path.exists():
        sys.exit(
            f"SMPL-X model not found at {smplx_model_path}. "
            f"Run: python scripts\\download_smpl_models.py"
        )

    bm = smplx.SMPLX(str(smplx_model_path), num_betas=10, use_pca=False).to(DEVICE).eval()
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

    m_check = trimesh.Trimesh(vertices=height_scaled(b0), faces=faces, process=False)
    trimesh.repair.fill_holes(m_check)
    print("watertight after repair:", m_check.is_watertight)
    print("mass before  :", round(mass_of(b0), 1), "kg   (actual", weight_kg, "kg)")

    def residual(x):
        b = b0.clone()
        b[0, 1] = x
        return mass_of(b) - weight_kg

    lo, hi = -5.0, 5.0
    if residual(lo) * residual(hi) > 0:
        print("!! weight unreachable within beta1 range — widen it or check density")
        b_fit = b0
    else:
        b_fit = b0.clone()
        b_fit[0, 1] = brentq(residual, lo, hi, xtol=1e-3)
        print("beta1:", round(float(b0[0, 1]), 3), "->", round(float(b_fit[0, 1]), 3))
        print("mass after   :", round(mass_of(b_fit), 1), "kg")

    os.chdir(smpl_anthro_dir)  # MeasureBody resolves "data/smplx" relative to CWD
    measurer = MeasureBody("smplx", gender=gender.upper())
    measurer.from_verts(verts=torch.tensor(height_scaled(b_fit)))
    measurer.measure(measurer.all_possible_measurements)
    measurer.label_measurements(STANDARD_LABELS)
    return measurer.measurements

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to a full-body photo")
    parser.add_argument("--height", type=float, required=True, help="Real height in cm")
    parser.add_argument("--weight", type=float, required=True, help="Real weight in kg")
    parser.add_argument(
        "--gender",
        required=True,
        choices=("male", "female"),
        help="Body-model gender",
    )
    parser.add_argument(
        "--nlf-model",
        default=None,
        help="Path to nlf_l_multi.torchscript (default: <project_root>/models/nlf_l_multi.torchscript)",
    )
    parser.add_argument(
        "--smpl-anthro-dir",
        default="SMPL-Anthropometry",
        help="Path to the cloned SMPL-Anthropometry repo",
    )
    parser.add_argument("--out", default=None, help="Optional CSV path to save results")
    args = parser.parse_args()

    root = pathlib.Path(__file__).resolve().parent.parent
    nlf_path = pathlib.Path(args.nlf_model) if args.nlf_model else root / "models" / "nlf_l_multi.torchscript"
    image_path = pathlib.Path(args.image)
    smpl_anthro_dir = pathlib.Path(args.smpl_anthro_dir)

    if not image_path.exists():
        sys.exit(f"Image not found: {image_path}")
    if not smpl_anthro_dir.exists():
        sys.exit(f"SMPL-Anthropometry repo not found at {smpl_anthro_dir} — clone it first (see README).")

    print("Loading NLF model on CPU (this can take a little while)...")
    model = load_nlf_model(nlf_path)

    print("Running detection on", image_path.name)
    betas = detect_betas(model, image_path)
    print("betas shape:", betas.shape)

    measurements = fit_and_measure(
        betas, smpl_anthro_dir, args.gender, args.height, args.weight
    )

    INCHES_ADJUSTMENT = {
        "shoulder breadth": 4.0,
        "inside leg height": 10.0,
        "arm left length": 3.5,
        "arm right length": 3.5,
        "neck circumference": 1.5,
    }

    print(f"\n{'Measurement':<32}{'cm':>8}{'inches':>9}")
    print("-" * 49)
    rows = []
    for k, v in measurements.items():
        cm = float(v)
        inches = cm / 2.54 + INCHES_ADJUSTMENT.get(k, 0.0)
        print(f"{k:<32}{cm:8.1f}{inches:9.1f}")
        rows.append((k, cm, inches))

    if args.out:
        out_path = pathlib.Path(args.out)
        with open(out_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["measurement", "cm", "inches"])
            writer.writerows(rows)
        print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
