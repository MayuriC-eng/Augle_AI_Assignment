"""Generate a small synthetic robot-arm dataset (images + COCO JSON) for an offline demo.

It lets the whole pipeline (validate -> train -> audit) run in minutes without internet,
GPU or the foundation models.  The data deliberately contains class imbalance and a few
tiny boxes so the Phase 3 auditor has real findings to report.  NOT a substitute for the
real scraped dataset (see README).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

W, H = 640, 480


def oriented_rect(cx: float, cy: float, length: float, width: float, deg: float) -> np.ndarray:
    t = np.radians(deg)
    d, n = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
    c = np.array([cx, cy])
    return np.array([c - d * length / 2 - n * width / 2, c + d * length / 2 - n * width / 2,
                     c + d * length / 2 + n * width / 2, c - d * length / 2 + n * width / 2])


def make_scene(rng: np.random.Generator, tiny_gripper: bool, with_gripper: bool):
    while True:
        bx, by = rng.uniform(120, W - 120), rng.uniform(300, H - 40)
        a1, a2 = rng.uniform(-150, -30), rng.uniform(-120, 60)
        l1, l2 = rng.uniform(110, 160), rng.uniform(80, 120)
        base = oriented_rect(bx, by, 90, 36, 0)
        p0 = np.array([bx, by - 18])
        e1 = p0 + l1 * np.array([np.cos(np.radians(a1)), np.sin(np.radians(a1))])
        e2 = e1 + l2 * np.array([np.cos(np.radians(a2)), np.sin(np.radians(a2))])
        link1 = oriented_rect(*(p0 + e1) / 2, l1, 24, a1)
        link2 = oriented_rect(*(e1 + e2) / 2, l2, 18, a2)
        gs = (6, 5) if tiny_gripper else (30, 20)
        grip = oriented_rect(*(e2 + 0.5 * gs[0] * np.array([np.cos(np.radians(a2)),
                                                             np.sin(np.radians(a2))])),
                             gs[0], gs[1], a2)
        allp = np.concatenate([base, link1, link2, grip])
        if allp.min() > 4 and allp[:, 0].max() < W - 4 and allp[:, 1].max() < H - 4:
            return base, [link1, link2], grip, with_gripper


def to_ann(ann_id, image_id, cat, polys):
    pts = np.concatenate(polys)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    area = sum(0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
               for p in polys)
    return {"id": ann_id, "image_id": image_id, "category_id": cat,
            "bbox": [round(float(x0), 2), round(float(y0), 2), round(float(x1 - x0), 2),
                     round(float(y1 - y0), 2)],
            "area": round(float(area), 2), "iscrowd": 0,
            "segmentation": [[round(float(v), 2) for v in p.flatten()] for p in polys]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data_synthetic"))
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    coco = {"info": {"description": "SYNTHETIC demo data"}, "licenses": [], "images": [],
            "annotations": [], "categories": [
                {"id": 1, "name": "robot_arm", "supercategory": "robot"},
                {"id": 2, "name": "gripper", "supercategory": "robot"},
                {"id": 3, "name": "robot_base", "supercategory": "robot"}]}
    ann_id = 1
    for i in range(1, args.n + 1):
        with_grip = rng.random() < 0.35            # gripper deliberately under-represented
        tiny = with_grip and rng.random() < 0.2    # some suspiciously small grippers
        base, links, grip, with_grip = make_scene(rng, tiny, with_grip)
        img = np.full((H, W, 3), rng.integers(150, 200), np.uint8)
        img = cv2.add(img, rng.integers(0, 25, (H, W, 3), dtype=np.uint8))
        for poly, col in [(base, (60, 60, 70)), (links[0], (30, 90, 200)),
                          (links[1], (40, 110, 220)), (grip, (20, 20, 20))]:
            cv2.fillPoly(img, [np.round(poly).astype(np.int32)], col)
        name = f"synth_{i:04d}.jpg"
        cv2.imwrite(str(args.out / "images" / name), img)
        coco["images"].append({"id": i, "file_name": name, "width": W, "height": H})
        items = [(1, links), (3, [base])] + ([(2, [grip])] if with_grip else [])
        for cat, polys in items:
            coco["annotations"].append(to_ann(ann_id, i, cat, polys))
            ann_id += 1
        if i == 5:  # one deliberate near-duplicate annotation for the integrity tool
            dup = dict(coco["annotations"][0])
            dup["id"], dup["image_id"] = ann_id, 1
            coco["annotations"].append(dup)
            ann_id += 1
    (args.out / "annotations.json").write_text(json.dumps(coco))
    print(f"wrote {args.n} images and {len(coco['annotations'])} annotations to {args.out}")


if __name__ == "__main__":
    main()
