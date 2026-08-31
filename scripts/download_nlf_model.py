"""
Download the NLF-L torchscript weights (replaces the notebook's `!wget` cell,
which doesn't exist on plain Windows).
"""
import pathlib
import sys

import requests
from tqdm import tqdm

URL = "https://bit.ly/nlf_l_pt"
OUT_PATH = pathlib.Path(__file__).resolve().parent.parent / "models" / "nlf_l_multi.torchscript"


def download(url: str, out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"Already exists: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) — skipping.")
        return

    with requests.get(url, stream=True, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        tmp_path = out_path.with_suffix(out_path.suffix + ".part")
        with open(tmp_path, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=out_path.name
        ) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
        tmp_path.rename(out_path)

    print(f"Saved to {out_path}")


if __name__ == "__main__":
    try:
        download(URL, OUT_PATH)
    except requests.RequestException as e:
        print(f"Download failed: {e}", file=sys.stderr)
        sys.exit(1)
