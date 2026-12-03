"""Overlay COCO boxes/polygons on random images for manual quality inspection.

    python preview_annotations.py --n 40     # -> outputs/annotation_previews/
Auto-generated labels are pseudo-labels: inspect these overlays before training.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

PALETTE = [(230, 57, 70), (42, 157, 143), (244, 162, 97), (69, 123, 157), (131, 56, 236)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ann", type=Path, default=Path("data/annotations/instances.json"))
    ap.add_argument("--images", type=Path, default=Path("data/images"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/annotation_previews"))
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    coco = json.loads(args.ann.read_text())
    names = {c["id"]: c["name"] for c in coco["categories"]}
    by_img = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(len(coco["images"]), size=min(args.n, len(coco["images"])), replace=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for idx in chosen:
        info = coco["images"][int(idx)]
        img = cv2.imread(str(args.images / info["file_name"]))
        if img is None:
            continue
        overlay = img.copy()
        for a in by_img.get(info["id"], []):
            color = PALETTE[a["category_id"] % len(PALETTE)]
            for poly in a.get("segmentation") or []:
                cv2.fillPoly(overlay, [np.round(np.asarray(poly).reshape(-1, 2)).astype(np.int32)], color)
        img = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
        for a in by_img.get(info["id"], []):
            color = PALETTE[a["category_id"] % len(PALETTE)]
            x, y, w, h = [int(round(v)) for v in a["bbox"]]
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 3)
            label = names[a["category_id"]] + (f" {a['score']:.2f}" if "score" in a else "")
            cv2.putText(img, label, (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imwrite(str(args.out_dir / info["file_name"]), img)
    print(f"wrote {len(chosen)} previews to {args.out_dir}")


if __name__ == "__main__":
    main()
