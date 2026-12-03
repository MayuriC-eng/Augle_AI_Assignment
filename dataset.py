"""Custom PyTorch dataset with a geometry-exact OpenCV preprocessing pipeline.

Design notes
------------
* Every object is stored as polygon(s) in *continuous* image coordinates
  (pixel ``i`` covers ``[i, i + 1)``, the same convention COCO uses).
  Boxes-only annotations are promoted to 4-vertex polygons.
* Every geometric transform is a 3x3 homogeneous matrix applied **twice**:
  once to the pixels (``cv2.warpAffine`` / ``cv2.resize``) and once, exactly, to
  the polygon vertices.  Bounding boxes and masks are *derived* from the final
  polygons, so they cannot drift from the image content.
* ``cv2.warpAffine`` uses a pixel-centre-at-integer convention, so continuous
  matrices are conjugated by a half-pixel shift in :func:`to_cv2_matrix`.
* Randomness comes from ``np.random.default_rng([seed, epoch, index])`` so a
  sample is reproducible regardless of the number of DataLoader workers.
* The dataset yields CenterNet-style dense targets (heatmap / size / offset).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PAD_VALUE = 114
_FIXED_POINT_BITS = 4  # sub-pixel precision for cv2.fillPoly


# --------------------------------------------------------------------------- #
# 3x3 affine helpers
# --------------------------------------------------------------------------- #
def translation(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def scaling(sx: float, sy: float) -> np.ndarray:
    return np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=np.float64)


def rotation(degrees: float) -> np.ndarray:
    t = math.radians(degrees)
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def shear(deg_x: float, deg_y: float) -> np.ndarray:
    return np.array(
        [[1, math.tan(math.radians(deg_x)), 0],
         [math.tan(math.radians(deg_y)), 1, 0],
         [0, 0, 1]],
        dtype=np.float64,
    )


def to_cv2_matrix(matrix: np.ndarray) -> np.ndarray:
    """Convert a continuous-coordinate affine to OpenCV's pixel-centre convention.

    With ``c = p + 0.5`` (continuous = index + half pixel):  ``A_p = T(-.5) A T(+.5)``.
    Returns the 2x3 matrix expected by ``cv2.warpAffine``.
    """
    return (translation(-0.5, -0.5) @ matrix @ translation(0.5, 0.5))[:2]


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return points @ matrix[:2, :2].T + matrix[:2, 2]


# --------------------------------------------------------------------------- #
# Sample container, polygon utilities
# --------------------------------------------------------------------------- #
@dataclass
class Instance:
    polygons: List[np.ndarray]  # each (K, 2) float64, continuous coordinates
    label: int


@dataclass
class Sample:
    image: np.ndarray  # H x W x 3, uint8, RGB
    instances: List[Instance]
    image_id: int = -1
    matrix: np.ndarray = field(default_factory=lambda: np.eye(3))  # original -> current


def polygon_area(polygons: Sequence[np.ndarray]) -> float:
    """Shoelace area summed over polygons (holes are not modelled)."""
    total = 0.0
    for poly in polygons:
        x, y = poly[:, 0], poly[:, 1]
        total += 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return total


def polygons_bbox(polygons: Sequence[np.ndarray]) -> Tuple[float, float, float, float]:
    pts = np.concatenate(polygons, axis=0)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def rasterize_polygons(polygons: Sequence[np.ndarray], height: int, width: int) -> np.ndarray:
    """Rasterise continuous-coordinate polygons into a {0,1} uint8 mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    scale = 1 << _FIXED_POINT_BITS
    for poly in polygons:
        pts = np.round((poly - 0.5) * scale).astype(np.int32)  # continuous -> pixel index
        cv2.fillPoly(mask, [pts.reshape(-1, 1, 2)], 1, lineType=cv2.LINE_8,
                     shift=_FIXED_POINT_BITS)
    return mask


def _apply(sample: Sample, image: np.ndarray, matrix: np.ndarray) -> Sample:
    instances = [
        Instance([transform_points(p, matrix) for p in inst.polygons], inst.label)
        for inst in sample.instances
    ]
    return Sample(image, instances, sample.image_id, matrix @ sample.matrix)


# --------------------------------------------------------------------------- #
# Transforms: each is callable(sample, rng) -> sample
# --------------------------------------------------------------------------- #
class LetterboxResize:
    """Aspect-preserving resize onto a square canvas (centred, constant padding)."""

    def __init__(self, size: int, pad_value: int = PAD_VALUE) -> None:
        self.size, self.pad_value = size, pad_value

    def __call__(self, sample: Sample, rng: np.random.Generator) -> Sample:
        h, w = sample.image.shape[:2]
        ratio = min(self.size / h, self.size / w)
        new_w, new_h = max(1, round(w * ratio)), max(1, round(h * ratio))
        interp = cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(sample.image, (new_w, new_h), interpolation=interp)
        left, top = (self.size - new_w) // 2, (self.size - new_h) // 2
        canvas = np.full((self.size, self.size, 3), self.pad_value, dtype=np.uint8)
        canvas[top:top + new_h, left:left + new_w] = resized
        # exact scale factors (new/old) so rounding of the size is accounted for
        matrix = translation(left, top) @ scaling(new_w / w, new_h / h)
        return _apply(sample, canvas, matrix)


class RandomHorizontalFlip:
    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, sample: Sample, rng: np.random.Generator) -> Sample:
        if rng.random() >= self.p:
            return sample
        w = sample.image.shape[1]
        matrix = translation(w, 0) @ scaling(-1, 1)
        return _apply(sample, np.ascontiguousarray(sample.image[:, ::-1]), matrix)


class RandomAffine:
    """Rotation / scale / shear / translation about the image centre."""

    def __init__(self, degrees: float = 10.0, translate: float = 0.08,
                 scale: Tuple[float, float] = (0.8, 1.2), shear_deg: float = 4.0,
                 p: float = 0.8, pad_value: int = PAD_VALUE) -> None:
        self.degrees, self.translate, self.scale = degrees, translate, scale
        self.shear_deg, self.p, self.pad_value = shear_deg, p, pad_value

    def sample_matrix(self, h: int, w: int, rng: np.random.Generator) -> np.ndarray:
        angle = rng.uniform(-self.degrees, self.degrees)
        s = rng.uniform(*self.scale)
        shx, shy = rng.uniform(-self.shear_deg, self.shear_deg, size=2)
        tx, ty = rng.uniform(-self.translate, self.translate, size=2) * (w, h)
        cx, cy = w / 2.0, h / 2.0
        return (translation(cx + tx, cy + ty) @ rotation(angle) @ shear(shx, shy)
                @ scaling(s, s) @ translation(-cx, -cy))

    def __call__(self, sample: Sample, rng: np.random.Generator) -> Sample:
        if rng.random() >= self.p:
            return sample
        h, w = sample.image.shape[:2]
        matrix = self.sample_matrix(h, w, rng)
        warped = cv2.warpAffine(sample.image, to_cv2_matrix(matrix), (w, h),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                borderValue=(self.pad_value,) * 3)
        return _apply(sample, warped, matrix)


class PhotometricJitter:
    """Brightness / contrast jitter (does not touch geometry)."""

    def __init__(self, brightness: float = 0.15, contrast: float = 0.2, p: float = 0.8) -> None:
        self.brightness, self.contrast, self.p = brightness, contrast, p

    def __call__(self, sample: Sample, rng: np.random.Generator) -> Sample:
        if rng.random() >= self.p:
            return sample
        alpha = rng.uniform(1 - self.contrast, 1 + self.contrast)
        beta = rng.uniform(-self.brightness, self.brightness) * 255.0
        image = cv2.convertScaleAbs(sample.image, alpha=alpha, beta=beta)
        return Sample(image, sample.instances, sample.image_id, sample.matrix)


class Compose:
    def __init__(self, transforms: Sequence[Callable]) -> None:
        self.transforms = list(transforms)

    def __call__(self, sample: Sample, rng: np.random.Generator) -> Sample:
        for t in self.transforms:
            sample = t(sample, rng)
        return sample


def build_transforms(input_size: int, train: bool) -> Compose:
    if not train:
        return Compose([LetterboxResize(input_size)])
    return Compose([LetterboxResize(input_size), RandomHorizontalFlip(0.5),
                    RandomAffine(), PhotometricJitter()])


# --------------------------------------------------------------------------- #
# Post-transform: boxes / masks from polygons, normalisation
# --------------------------------------------------------------------------- #
def finalize_sample(sample: Sample, min_visible_px: int = 8, min_visible_frac: float = 0.25,
                    min_box_side: float = 2.0
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive ``(boxes_xyxy, labels, masks)`` from the transformed polygons.

    Objects pushed (mostly) outside the canvas are discarded.  Fully visible
    objects get the exact float box of their polygon; clipped objects get the
    tight box of their *visible* mask.
    """
    h, w = sample.image.shape[:2]
    boxes, labels, masks = [], [], []
    for inst in sample.instances:
        mask = rasterize_polygons(inst.polygons, h, w)
        visible = int(mask.sum())
        full_area = polygon_area(inst.polygons)
        if visible < min_visible_px or (full_area > 0 and visible / full_area < min_visible_frac):
            continue
        x0, y0, x1, y1 = polygons_bbox(inst.polygons)
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            ys, xs = np.nonzero(mask)
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        if (x1 - x0) < min_box_side or (y1 - y0) < min_box_side:
            continue
        boxes.append([x0, y0, x1, y1])
        labels.append(inst.label)
        masks.append(mask)
    boxes_arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    labels_arr = np.asarray(labels, dtype=np.int64)
    masks_arr = np.stack(masks) if masks else np.zeros((0, h, w), dtype=np.uint8)
    return boxes_arr, labels_arr, masks_arr


def normalize_image(image_rgb: np.ndarray, mean: Sequence[float] = IMAGENET_MEAN,
                    std: Sequence[float] = IMAGENET_STD) -> np.ndarray:
    """uint8 HWC RGB -> float32 CHW, scaled to [0,1] then standardised."""
    img = image_rgb.astype(np.float32) / 255.0
    img = (img - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(img.transpose(2, 0, 1))


def denormalize_image(chw: np.ndarray, mean: Sequence[float] = IMAGENET_MEAN,
                      std: Sequence[float] = IMAGENET_STD) -> np.ndarray:
    """Inverse of :func:`normalize_image` (accepts numpy or torch) -> uint8 HWC RGB."""
    chw = np.asarray(chw, dtype=np.float32)
    img = chw.transpose(1, 2, 0) * np.asarray(std, np.float32) + np.asarray(mean, np.float32)
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


def boxes_to_original(boxes_xyxy: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Map boxes from the processed frame back to the original image frame."""
    if len(boxes_xyxy) == 0:
        return boxes_xyxy.reshape(-1, 4)
    inv = np.linalg.inv(matrix)
    b = np.asarray(boxes_xyxy, dtype=np.float64)
    corners = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], axis=1)
    mapped = corners @ inv[:2, :2].T + inv[:2, 2]
    return np.concatenate([mapped.min(axis=1), mapped.max(axis=1)], axis=1).astype(np.float32)


# --------------------------------------------------------------------------- #
# Dense CenterNet-style targets
# --------------------------------------------------------------------------- #
def draw_gaussian(heatmap: np.ndarray, cx: int, cy: int, sigma_x: float, sigma_y: float) -> None:
    """Max-blend an elliptical Gaussian (peak exactly 1 at the centre) in place."""
    h, w = heatmap.shape
    rx, ry = max(1, int(3 * sigma_x)), max(1, int(3 * sigma_y))
    x0, x1 = max(0, cx - rx), min(w, cx + rx + 1)
    y0, y1 = max(0, cy - ry), min(h, cy + ry + 1)
    xs = np.arange(x0, x1) - cx
    ys = np.arange(y0, y1) - cy
    g = np.exp(-(xs[None, :] ** 2 / (2 * sigma_x ** 2) + ys[:, None] ** 2 / (2 * sigma_y ** 2)))
    np.maximum(heatmap[y0:y1, x0:x1], g, out=heatmap[y0:y1, x0:x1])


def encode_targets(boxes: np.ndarray, labels: np.ndarray, num_classes: int, out_size: int,
                   stride: int, max_objs: int, alpha: float = 0.54) -> Dict[str, np.ndarray]:
    """Heatmap (C,H,W); size (K,2) & offset (K,2) in output-pixel units at flat index (K,)."""
    heatmap = np.zeros((num_classes, out_size, out_size), dtype=np.float32)
    wh = np.zeros((max_objs, 2), dtype=np.float32)
    reg = np.zeros((max_objs, 2), dtype=np.float32)
    ind = np.zeros((max_objs,), dtype=np.int64)
    mask = np.zeros((max_objs,), dtype=np.float32)
    for k, (box, label) in enumerate(zip(boxes[:max_objs], labels[:max_objs])):
        bw, bh = (box[2] - box[0]) / stride, (box[3] - box[1]) / stride
        center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]) / stride
        ci = np.clip(center.astype(np.int64), 0, out_size - 1)
        draw_gaussian(heatmap[label], int(ci[0]), int(ci[1]),
                      max(alpha * bw / 6.0, 0.5), max(alpha * bh / 6.0, 0.5))
        wh[k] = (bw, bh)
        reg[k] = center - ci
        ind[k] = ci[1] * out_size + ci[0]
        mask[k] = 1.0
    return {"heatmap": heatmap, "wh": wh, "reg": reg, "ind": ind, "reg_mask": mask}


# --------------------------------------------------------------------------- #
# COCO parsing
# --------------------------------------------------------------------------- #
class CocoIndex:
    """Minimal, dependency-free COCO reader (images, categories, grouped annotations)."""

    def __init__(self, coco_json: str | Path) -> None:
        with open(coco_json, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        self.images: Dict[int, dict] = {int(im["id"]): im for im in data["images"]}
        cats = sorted(data["categories"], key=lambda c: c["id"])
        self.class_names: List[str] = [c["name"] for c in cats]
        self.cat_to_idx: Dict[int, int] = {c["id"]: i for i, c in enumerate(cats)}
        self.anns_by_image: Dict[int, List[dict]] = {i: [] for i in self.images}
        for ann in data["annotations"]:
            if ann.get("iscrowd", 0) == 1 or ann["image_id"] not in self.anns_by_image:
                continue
            self.anns_by_image[ann["image_id"]].append(ann)

    @staticmethod
    def ann_to_polygons(ann: dict) -> List[np.ndarray]:
        """Polygons from ``segmentation`` (lists only); fall back to the bbox rectangle."""
        seg = ann.get("segmentation")
        polys = []
        if isinstance(seg, list):
            for flat in seg:
                arr = np.asarray(flat, dtype=np.float64)
                if arr.size >= 6 and arr.size % 2 == 0:
                    polys.append(arr.reshape(-1, 2))
        if polys:
            return polys
        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            return []
        return [np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)]


def split_image_ids(coco_json: str | Path, val_fraction: float = 0.2,
                    seed: int = 42) -> Tuple[List[int], List[int]]:
    """Deterministic train/val split by image id."""
    ids = sorted(CocoIndex(coco_json).images)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * val_fraction)))
    return sorted(ids[n_val:]), sorted(ids[:n_val])


class CocoDetectionDataset(Dataset):
    """Yields normalised images and dense CenterNet targets from a COCO JSON file."""

    def __init__(self, coco_json: str | Path, image_dir: str | Path,
                 image_ids: Optional[Sequence[int]] = None, input_size: int = 384,
                 train: bool = True, stride: int = 4, max_objs: int = 64,
                 seed: int = 42, return_masks: bool = False) -> None:
        if input_size % stride:
            raise ValueError("input_size must be divisible by stride")
        self.coco = CocoIndex(coco_json)
        self.image_dir = Path(image_dir)
        self.image_ids = sorted(image_ids) if image_ids is not None else sorted(self.coco.images)
        self.input_size, self.stride, self.max_objs = input_size, stride, max_objs
        self.train, self.seed, self.return_masks = train, seed, return_masks
        self.transform = build_transforms(input_size, train)
        self.epoch = 0

    @property
    def class_names(self) -> List[str]:
        return self.coco.class_names

    @property
    def num_classes(self) -> int:
        return len(self.coco.class_names)

    def set_epoch(self, epoch: int) -> None:
        """Call before iterating so augmentations differ per epoch (reproducibly)."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.image_ids)

    def _load(self, image_id: int) -> Sample:
        info = self.coco.images[image_id]
        bgr = cv2.imread(str(self.image_dir / info["file_name"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(self.image_dir / info["file_name"])
        instances = []
        for ann in self.coco.anns_by_image[image_id]:
            polys = CocoIndex.ann_to_polygons(ann)
            if polys:
                instances.append(Instance(polys, self.coco.cat_to_idx[ann["category_id"]]))
        return Sample(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), instances, image_id)

    def __getitem__(self, index: int) -> Dict[str, object]:
        rng = np.random.default_rng([self.seed, self.epoch, index])
        image_id = self.image_ids[index]
        sample = self.transform(self._load(image_id), rng)
        boxes, labels, masks = finalize_sample(sample)
        targets = encode_targets(boxes, labels, self.num_classes,
                                 self.input_size // self.stride, self.stride, self.max_objs)
        item: Dict[str, object] = {
            "image": torch.from_numpy(normalize_image(sample.image)),
            "gt_boxes": torch.from_numpy(boxes),
            "gt_labels": torch.from_numpy(labels),
            "image_id": image_id,
        }
        item.update({k: torch.from_numpy(v) for k, v in targets.items()})
        if self.return_masks:
            item["masks"] = torch.from_numpy(masks)
        return item


def collate_fn(batch: List[Dict[str, object]]) -> Dict[str, object]:
    """Stack fixed-size tensors; keep variable-length GT as lists."""
    stacked = ("image", "heatmap", "wh", "reg", "ind", "reg_mask")
    out: Dict[str, object] = {k: torch.stack([b[k] for b in batch]) for k in stacked}
    out["gt_boxes"] = [b["gt_boxes"] for b in batch]
    out["gt_labels"] = [b["gt_labels"] for b in batch]
    out["image_id"] = torch.as_tensor([b["image_id"] for b in batch])
    return out


# --------------------------------------------------------------------------- #
# Visualisation helper (used by experiment tracking)
# --------------------------------------------------------------------------- #
def draw_boxes(image_rgb: np.ndarray, boxes: np.ndarray, labels: Sequence[int],
               class_names: Sequence[str], color: Tuple[int, int, int] = (0, 255, 0),
               scores: Optional[Sequence[float]] = None) -> np.ndarray:
    out = np.ascontiguousarray(image_rgb.copy())
    for i, (box, label) in enumerate(zip(np.asarray(boxes), labels)):
        x0, y0, x1, y1 = [int(round(float(v))) for v in box]
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 2)
        text = class_names[int(label)] + (f" {scores[i]:.2f}" if scores is not None else "")
        cv2.putText(out, text, (x0, max(10, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                    cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- #
# CLI: geometry self-test and augmentation preview
# --------------------------------------------------------------------------- #
def run_self_test(trials: int = 20) -> None:
    """Warp a synthetic rectangle and check mask/box agreement with the pixels."""
    for seed in range(trials):
        img = np.zeros((400, 500, 3), np.uint8)
        img[90:250, 120:330] = 255
        poly = np.array([[120, 90], [330, 90], [330, 250], [120, 250]], dtype=np.float64)
        pipe = Compose([LetterboxResize(384), RandomHorizontalFlip(0.5),
                        RandomAffine(degrees=15, scale=(0.7, 1.2), shear_deg=5, p=1.0)])
        out = pipe(Sample(img, [Instance([poly], 0)]), np.random.default_rng(seed))
        boxes, _, masks = finalize_sample(out)
        bright = out.image.mean(axis=2) > 180
        iou = np.logical_and(bright, masks[0] > 0).sum() / np.logical_or(bright, masks[0] > 0).sum()
        ys, xs = np.nonzero(bright)
        err = np.abs(boxes[0] - np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])).max()
        assert iou > 0.9 and err < 3.0, f"seed {seed}: iou={iou:.3f} box_err={err:.2f}px"
    print(f"self-test passed ({trials} random affine draws: mask IoU > 0.9, box error < 3 px)")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="dataset utilities")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ann", default="data/annotations/instances.json")
    ap.add_argument("--images", default="data/images")
    ap.add_argument("--preview", default=None, help="write an augmentation grid to this path")
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    if args.preview:
        ds = CocoDetectionDataset(args.ann, args.images, input_size=384, train=True)
        tiles = []
        for i in range(min(args.n, len(ds))):
            s = ds[i]
            tiles.append(draw_boxes(denormalize_image(np.asarray(s["image"])),
                                    np.asarray(s["gt_boxes"]), np.asarray(s["gt_labels"]),
                                    ds.class_names))
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.concatenate([np.concatenate(tiles[i:i + 4], axis=1)
                               for i in range(0, len(tiles), 4)], axis=0)
        Path(args.preview).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.preview, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        print("saved", args.preview)


if __name__ == "__main__":
    main()
