# Body Measurements from a Photo (NLF + SMPL-X) — CPU / Windows / VS Code

Ports the original Colab notebook to run locally on CPU. No GPU required.

## 0. Prerequisites

- **Python 3.10 or 3.11** (from python.org — check "Add to PATH" during install)
- **Git for Windows** (https://git-scm.com/download/win)
- **VS Code** with the Python extension
- A free account at:
  - https://smplx.is.tue.mpg.de (for SMPL-X)
  - https://smpl.is.tue.mpg.de (for SMPL) — same login usually works for both, but register on both sites to be safe.

## 1. Clone this repo

```powershell
git clone <this-repo-url>
cd body_measurements_cpu-0
```

`SMPL-Anthropometry/` (measure.py / measurement_definitions.py) is already included —
no separate clone needed.

## 2. Open a terminal in VS Code (Terminal > New Terminal) and set up a virtual environment

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
```

You should see `(venv)` in your prompt from now on. Select this interpreter in VS Code too:
`Ctrl+Shift+P` → "Python: Select Interpreter" → pick `.\venv\Scripts\python.exe`.

## 3. Install PyTorch (CPU build) and the rest of the requirements

PyTorch's CPU wheels are on a separate index, so install it first, then the rest:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 4. Download the NLF model weights (~700MB)

```powershell
python scripts\download_nlf_model.py
```

This saves `models\nlf_l_multi.torchscript`.

## 5. Download the SMPL / SMPL-X body model files

You'll be prompted for your MPI website username (email) and password — these are
sent directly to the official download.is.tue.mpg.de endpoint, the same as the
notebook did, and are never saved to disk.

```powershell
python scripts\download_smpl_models.py
```

This unzips and places the files into:
```
SMPL-Anthropometry\data\smpl\SMPL_NEUTRAL.pkl (+ _FEMALE, _MALE)
SMPL-Anthropometry\data\smplx\SMPLX_*.pkl / .npz
```

## 6. Run a measurement

```powershell
python scripts\measure_body.py --image path\to\your_photo.jpg --height 175.26 --weight 57.0
```

Arguments:
- `--image` — path to a full-body photo (required)
- `--height` — your real height in cm (required) — the mesh is rescaled to match this exactly
- `--weight` — your real weight in kg (required) — one shape parameter (beta[1], the
  "build" axis) is solved so the mesh's estimated volume × density matches this weight
- `--density` — body density in kg/m³, default `1010.0` (rough average; real body
  density varies with body composition)
- `--out` — optional path to also save the results as a CSV (e.g. `--out results.csv`)

Output is a table of ~15-20 standard body measurements (chest, waist, hip,
shoulder width, arm length, etc.) in cm and inches, printed to the terminal.

## Troubleshooting

- **"CUDA not available" or device errors**: shouldn't happen — everything in these
  scripts is forced onto `cpu`. If you see this, check you didn't paste code from the
  original notebook back in.
- **First run is slow / high RAM use**: the NLF model is large; CPU inference on a
  single image commonly takes 10-60 seconds and 4-8GB RAM depending on image size.
  Downscale very large photos (e.g. to under 1500px on the long side) if it's too slow.
- **`ModuleNotFoundError: measure`**: this means `measure_body.py` isn't finding the
  `SMPL-Anthropometry` folder. Run it from the project root (where this README is),
  or pass `--smpl-anthro-dir path\to\SMPL-Anthropometry`.
- **Download script fails / 0-byte zip**: your MPI account needs to have accepted the
  license on both the SMPL and SMPL-X download pages at least once via a normal
  browser login before the scripted download will work.
