# Estimate Body Measurements from a Single Photo (SMPL-X + NLF, CPU-Based)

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

### Validation against real tape measurements

The pipeline was tested against **30 real people**, each measured by hand with a tape and compared
field by field against the model's output:

| Agreement with the tape | People | Share |
|---|---|---|
| Accurate — **under 1 cm** difference | 21 | 70% |
| A few fields drifted — roughly **4–5 cm** error | 9 | 30% |

Seven in ten subjects came out within a centimetre across the board. The remaining nine were not
uniformly wrong: each had a handful of specific fields drift by about 4–5 cm while the rest stayed
close, which points at particular measurements failing rather than the whole fit collapsing.

Treat this as a small internal validation, not a published benchmark. n=30 is thin, the ground
truth was hand-measured, and the set carries no breakdown by body type, clothing, or camera setup —
so expect that 30% tail to move on a different population.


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
