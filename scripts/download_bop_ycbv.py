from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


BOP_YCBV_BASE_URL = "https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main"
FILES = {
    "base": ("ycbv_base.zip", 15_800),
    "models": ("ycbv_models.zip", 525_000_000),
    "test_bop19": ("ycbv_test_bop19.zip", 660_000_000),
    "test_all": ("ycbv_test_all.zip", 15_000_000_000),
    "train_pbr": ("ycbv_train_pbr.zip", 21_000_000_000),
    "train_real_part1": ("ycbv_train_real.zip", 27_400_000_000),
    "train_real_part2": ("ycbv_train_real.z01", 48_300_000_000),
}


def disk_free_bytes(path: Path) -> int:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free


def download_file(url: str, destination: Path, chunk_size: int = 1024 * 1024) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request) as response, destination.open("wb") as handle:
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            handle.write(chunk)


def extract_zip(path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        archive.extractall(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a BOP-format YCB-V subset.")
    parser.add_argument(
        "--component",
        action="append",
        choices=sorted(FILES),
        default=None,
        help="Component to download. Repeat for multiple. Defaults to base + test_bop19.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/ycbv_bop"))
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    components = args.component or ["base", "test_bop19"]
    estimated_bytes = sum(FILES[name][1] for name in components)
    free_bytes = disk_free_bytes(args.out_dir)

    print(f"Output dir: {args.out_dir}")
    print(f"Estimated download size: {estimated_bytes / 1e9:.2f} GB")
    print(f"Available free space: {free_bytes / 1e9:.2f} GB")
    if estimated_bytes * 2 > free_bytes and args.extract:
        raise RuntimeError(
            "Not enough free space for archive plus extracted files. "
            "Use fewer components or free disk space."
        )

    archive_dir = args.out_dir / "archives"
    for component in components:
        filename, expected_size = FILES[component]
        url = f"{BOP_YCBV_BASE_URL}/{filename}"
        archive_path = archive_dir / filename
        print(f"{component}: {filename} (~{expected_size / 1e9:.2f} GB)")
        if args.dry_run:
            print(f"  url: {url}")
            continue
        if not archive_path.exists():
            download_file(url, archive_path)
            print(f"  downloaded: {archive_path}")
        else:
            print(f"  exists: {archive_path}")
        if args.extract and archive_path.suffix.lower() == ".zip":
            extract_zip(archive_path, args.out_dir)
            print(f"  extracted into: {args.out_dir}")


if __name__ == "__main__":
    main()
