"""
Download SMPL + SMPL-X body model files from the official MPI site and place
them where SMPL-Anthropometry expects them. Replaces the notebook's
`!wget --post-data ...` cells, which relied on Colab's Linux shell.

Requires a registered (free) account at:
  https://smplx.is.tue.mpg.de
  https://smpl.is.tue.mpg.de
"""
import argparse
import getpass
import pathlib
import shutil
import sys
import zipfile

import requests

DOWNLOADS = {
    "smplx": {
        "url": "https://download.is.tue.mpg.de/download.php",
        "params": {"domain": "smplx", "sfile": "models_smplx_v1_1.zip", "resume": "1"},
    },
    "smpl": {
        "url": "https://download.is.tue.mpg.de/download.php",
        "params": {"domain": "smpl", "sfile": "SMPL_python_v.1.1.0.zip", "resume": "1"},
    },
}


def download_zip(session: requests.Session, spec: dict, username: str, password: str, out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    resp = session.post(
        spec["url"],
        params=spec["params"],
        data={"username": username, "password": password},
        stream=True,
    )
    resp.raise_for_status()
    with open(out_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)
    if out_path.stat().st_size < 1000:
        raise RuntimeError(
            f"Downloaded file for {out_path.name} looks too small "
            f"({out_path.stat().st_size} bytes) — check your login worked and that "
            f"you accepted the license on the website at least once."
        )
    print(f"Downloaded {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smpl-anthro-dir",
        default="SMPL-Anthropometry",
        help="Path to the cloned SMPL-Anthropometry repo (default: ./SMPL-Anthropometry)",
    )
    args = parser.parse_args()

    root = pathlib.Path(__file__).resolve().parent.parent
    raw_dir = root / "raw"
    dest = pathlib.Path(args.smpl_anthro_dir)
    if not dest.exists():
        print(f"Could not find {dest} — clone SMPL-Anthropometry first (see README step 3).", file=sys.stderr)
        sys.exit(1)

    username = input("MPI username (email): ").strip()
    password = getpass.getpass("MPI password: ")

    session = requests.Session()
    smplx_zip = raw_dir / "smplx.zip"
    smpl_zip = raw_dir / "smpl.zip"

    try:
        download_zip(session, DOWNLOADS["smplx"], username, password, smplx_zip)
        download_zip(session, DOWNLOADS["smpl"], username, password, smpl_zip)
    except (requests.RequestException, RuntimeError) as e:
        print(f"Download failed: {e}", file=sys.stderr)
        sys.exit(1)

    extract_x = raw_dir / "x"
    extract_s = raw_dir / "s"
    with zipfile.ZipFile(smplx_zip) as z:
        z.extractall(extract_x)
    with zipfile.ZipFile(smpl_zip) as z:
        z.extractall(extract_s)

    smplx_out = dest / "data" / "smplx"
    smpl_out = dest / "data" / "smpl"
    smplx_out.mkdir(parents=True, exist_ok=True)
    smpl_out.mkdir(parents=True, exist_ok=True)

    # SMPL-X: copy both .pkl and .npz variants
    smplx_src = next(extract_x.rglob("models"), extract_x) / "smplx"
    if not smplx_src.exists():
        smplx_src = extract_x  # fallback: search whole tree below
    for pattern in ("SMPLX_*.pkl", "SMPLX_*.npz"):
        for f in extract_x.rglob(pattern):
            shutil.copy2(f, smplx_out / f.name)

    # SMPL: rename basicmodel_*_lbs_10_207_0_v1.1.0.pkl -> SMPL_{NEUTRAL,FEMALE,MALE}.pkl
    rename_map = {
        "basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl": "SMPL_NEUTRAL.pkl",
        "basicmodel_f_lbs_10_207_0_v1.1.0.pkl": "SMPL_FEMALE.pkl",
        "basicmodel_m_lbs_10_207_0_v1.1.0.pkl": "SMPL_MALE.pkl",
    }
    for src_name, dst_name in rename_map.items():
        matches = list(extract_s.rglob(src_name))
        if matches:
            shutil.copy2(matches[0], smpl_out / dst_name)
        else:
            print(f"Warning: could not find {src_name} in the SMPL zip", file=sys.stderr)

    print("\nPlaced files:")
    for f in sorted(smplx_out.glob("*")):
        print(" ", f)
    for f in sorted(smpl_out.glob("*")):
        print(" ", f)


if __name__ == "__main__":
    main()
