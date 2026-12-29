"""Download the official Elliptic Bitcoin Dataset zip from Kaggle (153 MB) and extract CSVs."""

from pathlib import Path
import shutil
import time
import zipfile
import requests

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
OUT_DIR.mkdir(parents=True, exist_ok=True)

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/ellipticco/elliptic-data-set"
ZIP_PATH = OUT_DIR / "elliptic-data-set.zip"


def main() -> None:
    # Clean stale HuggingFace cache if present
    hf_cache = OUT_DIR / ".cache"
    if hf_cache.exists():
        shutil.rmtree(hf_cache, ignore_errors=True)

    feat_csv = OUT_DIR / "elliptic_txs_features.csv"
    if feat_csv.exists() and feat_csv.stat().st_size > 100_000_000:
        print(f"[SKIP] {feat_csv.name} already exists ({feat_csv.stat().st_size / 1e6:.2f} MB)", flush=True)
        return

    print(f"[GET] {KAGGLE_URL}", flush=True)
    t0 = time.perf_counter()
    with requests.get(KAGGLE_URL, stream=True, timeout=(20, 60)) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        written = 0
        next_log = 15 * 1024 * 1024
        tmp = ZIP_PATH.with_suffix(".zip.part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=512 * 1024):
                if chunk:
                    f.write(chunk)
                    written += len(chunk)
                    if written >= next_log:
                        elapsed = max(time.perf_counter() - t0, 0.1)
                        pct = 100 * written / total if total else 0
                        print(
                            f"  ... {written / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.1f}%, {written / elapsed / 1e6:.2f} MB/s)",
                            flush=True,
                        )
                        next_log += 15 * 1024 * 1024
        tmp.replace(ZIP_PATH)

    print(f"[OK] Downloaded zip ({ZIP_PATH.stat().st_size / 1e6:.2f} MB) in {time.perf_counter() - t0:.1f}s", flush=True)

    print("[UNZIP] Extracting CSV files to data/raw/ ...", flush=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for member in zf.namelist():
            if member.endswith(".csv"):
                fname = Path(member).name
                target = OUT_DIR / fname
                with zf.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                print(f"  -> Extracted {fname} ({target.stat().st_size / 1e6:.2f} MB)", flush=True)

    ZIP_PATH.unlink(missing_ok=True)
    print("All official Elliptic dataset CSVs ready.", flush=True)


if __name__ == "__main__":
    main()
