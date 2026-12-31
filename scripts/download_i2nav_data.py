"""Download and SHA-256-verify public i2Nav-WHU GNSS/INS benchmark datasets.

All datasets are fetched directly from the official public GitHub repositories of
the i2Nav group (Wuhan University):
- https://github.com/i2Nav-WHU/KF-GINS
- https://github.com/i2Nav-WHU/KF-GINS-Matlab
- https://github.com/i2Nav-WHU/awesome-gins-datasets
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path
from typing import Dict, List

MANIFEST: List[Dict[str, str]] = [
    {
        "relpath": "kf-gins/Leador-A15.txt",
        "url": "https://raw.githubusercontent.com/i2Nav-WHU/KF-GINS/8291a93e49de513fe9d21f819500d39082ded611/dataset/Leador-A15.txt",
        "sha256": "47d3d5136dc9494a2eb12bbf1c3206ab02b8e19cacad9eabab3eb8b700f93b78",
    },
    {
        "relpath": "kf-gins/GNSS-RTK.txt",
        "url": "https://raw.githubusercontent.com/i2Nav-WHU/KF-GINS/8291a93e49de513fe9d21f819500d39082ded611/dataset/GNSS-RTK.txt",
        "sha256": "3c1ecf6d03121d695f59ea8383af5ec4233ef9ff1c33939b7c42caa609a94521",
    },
    {
        "relpath": "kf-gins/truth.nav",
        "url": "https://raw.githubusercontent.com/i2Nav-WHU/KF-GINS/8291a93e49de513fe9d21f819500d39082ded611/dataset/truth.nav",
        "sha256": "25582530dbeac47e014e350d53dae984fe53ffc47b2304d893a243c885c96012",
    },
    {
        "relpath": "matlab/dataset2/ADIS16465.txt",
        "url": "https://raw.githubusercontent.com/i2Nav-WHU/KF-GINS-Matlab/021ad5385c6000dae2c70b59c91bd2303f45b55e/dataset2/ADIS16465.txt",
        "sha256": "210e6d911b569dea7f2fd754e0546c5e50b6d09330c4535b02a311880b9b0d35",
    },
    {
        "relpath": "matlab/dataset2/GNSS-POSVEL.txt",
        "url": "https://raw.githubusercontent.com/i2Nav-WHU/KF-GINS-Matlab/021ad5385c6000dae2c70b59c91bd2303f45b55e/dataset2/GNSS-POSVEL.txt",
        "sha256": "f7445c91ab656c4399ae7a19f6287e6a182a9100fef47dfe9be4455c2502682b",
    },
    {
        "relpath": "matlab/dataset2/truth.nav",
        "url": "https://raw.githubusercontent.com/i2Nav-WHU/KF-GINS-Matlab/021ad5385c6000dae2c70b59c91bd2303f45b55e/dataset2/truth.nav",
        "sha256": "81ad0d57b63c169b7c8801e4f6eb9a406a4e8dfd30cd46ff187b777ad3e14691",
    },
    {
        "relpath": "matlab/dataset3/ADIS16465.txt",
        "url": "https://raw.githubusercontent.com/i2Nav-WHU/KF-GINS-Matlab/021ad5385c6000dae2c70b59c91bd2303f45b55e/dataset3/ADIS16465.txt",
        "sha256": "24971ea5a505478007d9fc1bad4661df2e98f0f8cfb5bcda4efeb172b623ca9b",
    },
    {
        "relpath": "matlab/dataset3/GNSS-POS.txt",
        "url": "https://raw.githubusercontent.com/i2Nav-WHU/KF-GINS-Matlab/021ad5385c6000dae2c70b59c91bd2303f45b55e/dataset3/GNSS-POS.txt",
        "sha256": "8387dd77e43923df03e534fc43067d681abb78f222ddf858e211b334d623f404",
    },
    {
        "relpath": "matlab/dataset3/truth.nav",
        "url": "https://raw.githubusercontent.com/i2Nav-WHU/KF-GINS-Matlab/021ad5385c6000dae2c70b59c91bd2303f45b55e/dataset3/truth.nav",
        "sha256": "f416b2ca670ecc104dfa60d1bd466b0e48f3e2b3b56511300923814d597c44fe",
    },
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public i2Nav-WHU GNSS/INS datasets.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/i2nav"))
    parser.add_argument(
        "--subset",
        choices=("all", "d2_d3"),
        default="d2_d3",
        help="Choose 'd2_d3' (~45 MB, fast) or 'all' (~205 MB).",
    )
    args = parser.parse_args()

    items = MANIFEST if args.subset == "all" else [m for m in MANIFEST if m["relpath"].startswith("matlab/")]
    for item in items:
        dst = args.out_dir / item["relpath"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and _sha256(dst) == item["sha256"]:
            print(f"[OK] Verified existing: {dst}")
            continue
        print(f"[DL] Fetching {item['url']} -> {dst}")
        tmp_dst = dst.with_suffix(dst.suffix + ".part")
        try:
            req = urllib.request.Request(item["url"], headers={"User-Agent": "Adaptive-Kalman-Filtering/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, tmp_dst.open("wb") as f_out:
                while chunk := resp.read(1024 * 256):
                    f_out.write(chunk)
        except Exception as exc:
            tmp_dst.unlink(missing_ok=True)
            raise RuntimeError(
                f"Download failed for {item['url']}. Check network connectivity or download manually "
                f"from https://github.com/i2Nav-WHU/KF-GINS-Matlab. Underlying error: {exc}"
            ) from exc
        digest = _sha256(tmp_dst)
        if digest != item["sha256"]:
            tmp_dst.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for {dst}: got {digest}, expected {item['sha256']}.")
        tmp_dst.replace(dst)
        print(f"[OK] SHA-256 verified: {dst}")


if __name__ == "__main__":
    main()
