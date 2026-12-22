# Body Measurements API — Estimate Body Measurements from a Single Photo (SMPL-X + NLF, CPU-Only)

**Measurement_API** turns one full-body photo, a height, and a weight into tailor-style body
measurements — chest, waist, collar, shoulder width, arm length, and inside leg — returned as JSON
from a FastAPI endpoint. It runs entirely on **CPU**. No GPU, no cloud inference, no third-party
measurement service: the photo never leaves the machine.

Built for virtual try-on, made-to-measure tailoring, online fashion sizing, fitness tracking, and
any app that needs body size estimation from an image instead of a tape measure.

**Stack:** Python 3.10 · PyTorch (CPU) · FastAPI · [NLF](https://github.com/isarandi/nlf) (Neural
Localizer Fields) · [SMPL-X](https://smpl-x.is.tue.mpg.de/) · [SMPL-Anthropometry](https://github.com/DavidBoja/SMPL-Anthropometry) · trimesh · SciPy

---

## What it does

Send a photo plus your real height and weight; get back six measurements in inches.

| Input | Type | Notes |
|---|---|---|
| `image` | file | A full-body photo (JPEG, PNG, or anything Pillow reads) |
| `height` | float | Real height in **cm** — the mesh is rescaled to match this exactly |
| `weight` | float | Real weight in **kg** — used to solve the body's build |
| `gender` | `male` \| `female` | Selects the matching SMPL-X body model |

**`POST /body-measure`**

```bash
curl -X POST http://127.0.0.1:8000/body-measure \
  -F height=175.26 -F weight=57.0 -F gender=female \
  -F image=@photo.jpg
```

```json
{
  "Arm Length": 24.6,
  "Chest Size": 36.2,
  "Collar Size": 14.1,
  "Leg Length": 31.8,
  "Shoulder Width": 17.4,
  "Waist": 29.7
}
```

Interactive OpenAPI docs are at `/docs` once the server is running. The same pipeline is also
available as a CLI (`scripts/measure_body.py`), which prints ~15–20 measurements in both cm and
inches and can write them to CSV.

---

## How it works

Four stages, from pixels to inches:

1. **Shape from image** — NLF (`nlf_l_multi.torchscript`) runs `detect_smpl_batched` on the photo
   and returns SMPL-X **beta** shape parameters for the detected person. Uploads are normalised to
   JPEG and downscaled to a 512px long side first, because full-resolution phone photos make the
   person detector silently return *zero* people rather than erroring.
2. **Scale to real height** — the betas are posed into a neutral T-pose and the resulting mesh is
   uniformly scaled so its vertical extent equals the supplied height.
3. **Fit the build to real weight** — the mesh is treated as a closed volume at a body density of
   1010 kg/m³. One shape axis (`beta[1]`, roughly "build") is solved with Brent's method so that
   *volume × density* matches the supplied weight. This is what separates two people of equal
   height but different mass.
4. **Measure the mesh** — SMPL-Anthropometry traces standard anthropometric paths over the fitted
   vertices (circumferences as geodesic loops, lengths as joint-to-joint distances), then the six
   API fields are converted to inches.

Height and weight do the heavy lifting; the photo supplies proportions. That is deliberate — a
single uncalibrated image has no absolute scale, so the two numbers the user already knows anchor
everything else.

### Build notes

The pipeline started as a Colab notebook and was ported to run locally on CPU: all devices pinned
to `cpu`, model loading hoisted into a FastAPI `lifespan` hook so the ~700MB NLF graph and both
SMPL-X models load once at startup instead of per request, and the measurement core refactored out
of the CLI into `backend/measurement.py` so it operates on in-memory bytes. Vendored
`SMPL-Anthropometry` carries a small patch to make `MeasureSMPLX` gender-aware — upstream hardcodes
the neutral body model and joint regressor.

---

## Quick start

**Prerequisites:** Python 3.10 or 3.11, and a free account on both
[smplx.is.tue.mpg.de](https://smplx.is.tue.mpg.de) and [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de)
(accept the licence in a browser once before the download script will work).

```bash
git clone https://github.com/SheikhAnas999/Measurement_API.git
cd Measurement_API
python -m venv venv && source venv/bin/activate    # Windows: venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/download_nlf_model.py               # ~700MB NLF weights
python scripts/download_smpl_models.py             # prompts for your MPI login
```

Then start the API:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Or measure a single photo from the command line:

```bash
python scripts/measure_body.py --image photo.jpg --height 175.26 --weight 57.0 --gender female
```

MPI credentials are posted straight to the official `download.is.tue.mpg.de` endpoint and are never
written to disk. Model weights are gitignored — every clone downloads its own.

---

## Accuracy and limitations

Read this before putting it in front of users.

- **Circumferences beat lengths.** Chest and waist come out closest to a tape; limb lengths and
  shoulder width are the weakest, since they depend on joint positions the model infers rather than
  surface geometry it can see.
- **Fixed inch offsets are applied.** `INCHES_ADJUSTMENT` in `backend/measurement.py` adds constant
  offsets to shoulder breadth (+5.0"), inside leg (+10.0"), arm length (+3.5"), and neck (+1.5")
  after conversion. These are empirical fudge factors calibrated against a small sample, not
  anything principled — treat them as a starting point and recalibrate against your own tape
  measurements. The large inside-leg offset in particular reflects that SMPL-X's crotch-to-ankle
  distance is not what a tailor means by inseam.
- **Body density is a single constant.** 1010 kg/m³ is a population average; real density varies
  with body composition, so the weight fit skews for very lean or very heavy builds.
- **One person, one photo.** The first detected person is used. Loose clothing, heavy occlusion,
  extreme camera angles, and cropped limbs all degrade the shape estimate.
- **Not for medical or clinical use.**
- **Photos are downscaled to 512px.** Raising `MAX_IMAGE_SIDE` is possible but re-triggers the
  silent zero-detection failure above a few thousand pixels.

**Performance:** 10–60 seconds per image on CPU and 4–8GB RAM, dominated by NLF inference. Startup
costs roughly 10 seconds to load the models; the API pays that once, the CLI pays it every run.

---

## Project layout

```
backend/
  main.py           FastAPI app — routes, CORS, lifespan model loading
  measurement.py    The pipeline: NLF -> height/weight fit -> measurements
scripts/
  measure_body.py          CLI entry point
  download_nlf_model.py    Fetches NLF TorchScript weights
  download_smpl_models.py  Fetches SMPL / SMPL-X from MPI
SMPL-Anthropometry/        Vendored, patched for gender-aware SMPL-X
models/                    NLF weights land here (gitignored)
```

---

## FAQ

**Can it measure a body from a photo without height and weight?**
No. A single uncalibrated photo carries no absolute scale — a tall person far away and a short
person close up produce the same pixels. Height sets the scale and weight sets the build.

**Does it need a GPU?**
No. Everything is pinned to CPU and runs on an ordinary laptop. A GPU would mainly cut the 10–60s
inference time.

**Are photos uploaded anywhere?**
No. Inference is local and in-memory; uploads are never written to disk. The only outbound network
calls are the one-time model downloads.

**How accurate is it?**
Chest and waist are usable for sizing; limb lengths are rougher and ship with hardcoded offsets.
See [Accuracy and limitations](#accuracy-and-limitations). Validate against tape measurements for
your own population before trusting it.

**Why SMPL-X instead of OpenPose or MediaPipe keypoints?**
Keypoint detectors give joint locations, not body surface. Circumferences need a mesh to trace a
path around, which is exactly what a parametric body model provides.

**Can I get more than six measurements?**
Yes — the CLI already prints every measurement SMPL-Anthropometry supports. The API narrows to six
via `OUTPUT_LABELS` in `backend/measurement.py`; add keys there to expose more.

**Why does it return zero people / fail on my photo?**
Almost always an input problem: no full body in frame, severe occlusion, or an image the detector
can't resolve. The 512px downscale guards the most common silent failure.

---

## Troubleshooting

<details>
<summary><strong>Common issues</strong></summary>

- **`ModuleNotFoundError: measure`** — run from the project root, or pass
  `--smpl-anthro-dir path/to/SMPL-Anthropometry`.
- **Download script fails / 0-byte zip** — accept the licence on both the SMPL and SMPL-X download
  pages via a normal browser login first.
- **`FileNotFoundError` for weights** — run the two download scripts; they are gitignored and not
  included in a clone.
- **CUDA or device errors** — shouldn't happen, everything is forced to `cpu`. Check for pasted
  notebook code.
- **Slow first run / high RAM** — expected. See Performance above.
- **422 from `/body-measure`** — the pipeline raised; the detail field carries the underlying error,
  usually no person detected.

</details>

---

## Licensing and credits

The code here is yours to use, but **the body models are not**. SMPL and SMPL-X are distributed by
the Max Planck Institute under their own research licences, which restrict commercial use — review
them at [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de) before shipping anything commercially.
NLF is by [Istvan Sarandi](https://github.com/isarandi/nlf); anthropometric measurement definitions
come from [SMPL-Anthropometry](https://github.com/DavidBoja/SMPL-Anthropometry) by David Bojanić.

---

<sub>**Keywords:** body measurements from photo · body measurement API · AI tailor · virtual try-on
sizing · SMPL-X body measurement · monocular body shape estimation · 3D body model from image ·
anthropometric measurement Python · FastAPI computer vision · CPU inference · made-to-measure ·
chest waist inseam estimation · NLF Neural Localizer Fields · parametric human body model</sub>
