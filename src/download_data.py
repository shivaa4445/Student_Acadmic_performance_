"""Download and extract UCI #320 and UCI #697 benchmark datasets."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
import requests

from src.config import DATA_RAW_DIR, UCI_320_URL, UCI_697_URL


def _download_bytes(url: str, timeout: int = 60) -> bytes:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.content


def download_uci_320(target_dir: Path = DATA_RAW_DIR) -> tuple[Path, Path]:
    """Download UCI #320 Student Performance (Math and Portuguese)."""
    math_path = target_dir / "student-mat.csv"
    por_path = target_dir / "student-por.csv"
    if math_path.exists() and por_path.exists():
        print(f"UCI #320 already present in {target_dir}")
        return math_path, por_path

    print(f"Downloading UCI #320 from {UCI_320_URL}...")
    outer_bytes = _download_bytes(UCI_320_URL)
    with zipfile.ZipFile(io.BytesIO(outer_bytes)) as outer_zip:
        names = outer_zip.namelist()
        if "student.zip" in names:
            inner_bytes = outer_zip.read("student.zip")
            with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner_zip:
                for member in inner_zip.namelist():
                    if member.endswith("student-mat.csv"):
                        math_path.write_bytes(inner_zip.read(member))
                    elif member.endswith("student-por.csv"):
                        por_path.write_bytes(inner_zip.read(member))
        else:
            for member in names:
                if member.endswith("student-mat.csv"):
                    math_path.write_bytes(outer_zip.read(member))
                elif member.endswith("student-por.csv"):
                    por_path.write_bytes(outer_zip.read(member))

    if not math_path.exists() or not por_path.exists():
        raise FileNotFoundError("Failed to extract student-mat.csv / student-por.csv")
    print(f"Saved UCI #320 files: {math_path.name}, {por_path.name}")
    return math_path, por_path


def download_uci_697(target_dir: Path = DATA_RAW_DIR) -> Path:
    """Download UCI #697 Predict Students' Dropout and Academic Success."""
    out_path = target_dir / "uci_dropout_success.csv"
    if out_path.exists():
        print(f"UCI #697 already present at {out_path}")
        return out_path

    print(f"Downloading UCI #697 from {UCI_697_URL}...")
    zbytes = _download_bytes(UCI_697_URL)
    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if not csv_members:
            raise FileNotFoundError("No CSV found inside UCI #697 zip archive")
        out_path.write_bytes(zf.read(csv_members[0]))

    print(f"Saved UCI #697 file: {out_path.name}")
    return out_path


def main() -> None:
    download_uci_320()
    download_uci_697()


if __name__ == "__main__":
    main()
