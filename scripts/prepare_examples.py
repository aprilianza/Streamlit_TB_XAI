"""Copy the 71 held-out test images (already CLAHE + 224) and their lung masks into examples/.

Usage (from the tb-xai-streamlit folder):
    python scripts/prepare_examples.py --data-root "../dataset_cleaned_segmentasi2"
"""
import argparse
import csv
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("../dataset_cleaned_segmentasi2"))
    parser.add_argument("--out-dir", type=Path, default=Path("examples"))
    args = parser.parse_args()

    test_dir = args.data_root / "dataset_segmentasi_clahe_224_split" / "test"
    mask_dir = args.data_root / "dataset_segmentasi_clahe_224" / "mask"
    meta_csv = args.data_root / "dataset_segmentasi_clahe_224" / "MetaData.csv"

    with open(meta_csv, newline="", encoding="utf-8") as f:
        meta = {row["id"]: row for row in csv.DictReader(f)}

    (args.out_dir / "images").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "masks").mkdir(parents=True, exist_ok=True)

    records = []
    for label in ["normal", "tuberculosis"]:
        for img in sorted((test_dir / label).glob("*.png")):
            mask = mask_dir / img.name
            if not mask.exists():
                print(f"[skip] no mask for {img.name}")
                continue
            shutil.copy2(img, args.out_dir / "images" / img.name)
            shutil.copy2(mask, args.out_dir / "masks" / img.name)
            county = meta.get(img.stem, {}).get("county", "?").replace("Shenxhen", "Shenzhen")
            records.append({"file": img.name, "label": label, "county": county})

    (args.out_dir / "examples.json").write_text(json.dumps(records, indent=1))
    print(f"{len(records)} examples written to {args.out_dir}")


if __name__ == "__main__":
    main()
