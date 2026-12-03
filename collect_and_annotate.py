"""Phase 1: Playwright image collection + zero-shot auto-labelling -> COCO JSON.

Stages (run individually or with ``all``):
  scrape    Playwright crawls Wikimedia Commons search results (stable, licence-tracked
            source) and downloads >= N high-resolution images of industrial robot arms.
  annotate  Grounding DINO (text-prompted boxes) + SAM (box-prompted masks) produce COCO
            bounding boxes and polygon segmentations.
  validate  Strict COCO schema / geometry validation (also runs automatically after annotate).

Examples:
  python collect_and_annotate.py scrape --out data/images --target 170 --contact you@mail.com
  python collect_and_annotate.py annotate --image-dir data/images --ann-out data/annotations/instances.json
  python collect_and_annotate.py validate --ann-out data/annotations/instances.json --image-dir data/images
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from urllib.parse import quote_plus, unquote

import cv2
import numpy as np

LOGGER = logging.getLogger("collect_and_annotate")

DEFAULT_QUERIES = [
    "industrial robot arm", "robotic arm manipulator", "articulated robot welding",
    "KUKA robot", "ABB industrial robot", "FANUC robot", "SCARA robot",
    "robot gripper end effector", "collaborative robot cobot", "robot assembly line",
]
# category name -> Grounding DINO prompt (lowercase, ends with a period)
DEFAULT_CATEGORIES: Dict[str, str] = {
    "robot_arm": "an industrial robotic arm.",
    "gripper": "a robot gripper.",
    "robot_base": "a robot base pedestal.",
}
COMMONS_SEARCH = ("https://commons.wikimedia.org/w/index.php?search={q}&title=Special%3ASearch"
                  "&profile=advanced&fulltext=1&ns6=1&limit=100&offset={offset}")
COMMONS_FILE = "https://commons.wikimedia.org/wiki/Special:FilePath/{name}?width={width}"
ALLOWED_EXT = (".jpg", ".jpeg", ".png")


# --------------------------------------------------------------------------- #
# Stage 1: Playwright scraping
# --------------------------------------------------------------------------- #
def search_commons(page, query: str, offset: int) -> List[str]:
    """Return percent-encoded ``File:`` names found on one search-results page."""
    page.goto(COMMONS_SEARCH.format(q=quote_plus(query), offset=offset),
              wait_until="domcontentloaded", timeout=60_000)
    hrefs = page.eval_on_selector_all(
        "ul.mw-search-results li .mw-search-result-heading a",
        "els => els.map(e => e.getAttribute('href'))")
    names = [h.split("/wiki/File:", 1)[1] for h in hrefs if h and "/wiki/File:" in h]
    return [n for n in names if unquote(n).lower().endswith(ALLOWED_EXT)]


def fetch_image(context, name: str, width: int, retries: int = 3) -> Optional[bytes]:
    url = COMMONS_FILE.format(name=name, width=width)
    for attempt in range(retries):
        resp = context.request.get(url, timeout=90_000)
        if resp.ok:
            return resp.body()
        if resp.status == 429:  # rate limited: back off
            time.sleep(5 * (attempt + 1))
            continue
        LOGGER.debug("HTTP %s for %s", resp.status, name)
        return None
    return None


def scrape_images(out_dir: Path, queries: Sequence[str], target: int, min_short_side: int,
                  width: int, contact: str, headless: bool = True, delay: float = 0.6) -> List[dict]:
    from playwright.sync_api import sync_playwright

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[dict] = []
    seen_names, seen_hashes = set(), set()
    user_agent = f"AugleInternAssignmentBot/1.0 (educational research; contact: {contact})"
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=headless)
        context = browser.new_context(user_agent=user_agent)
        page = context.new_page()
        for query in queries:
            for offset in range(0, 500, 100):
                if len(manifest) >= target:
                    break
                names = search_commons(page, query, offset)
                LOGGER.info("query=%r offset=%d -> %d candidates", query, offset, len(names))
                if not names:
                    break
                for name in names:
                    if len(manifest) >= target:
                        break
                    if name in seen_names:
                        continue
                    seen_names.add(name)
                    body = fetch_image(context, name, width)
                    time.sleep(delay)
                    if body is None:
                        continue
                    digest = hashlib.sha1(body).hexdigest()
                    image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
                    if digest in seen_hashes or image is None:
                        continue
                    h, w = image.shape[:2]
                    if min(h, w) < min_short_side:
                        continue
                    seen_hashes.add(digest)
                    file_name = f"{len(manifest) + 1:04d}_{digest[:8]}.jpg"
                    cv2.imwrite(str(out_dir / file_name), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    manifest.append({
                        "file_name": file_name, "width": w, "height": h, "query": query,
                        "source_page": "https://commons.wikimedia.org/wiki/File:" + name})
                    LOGGER.info("saved %s (%dx%d) [%d/%d]", file_name, w, h, len(manifest), target)
        browser.close()
    (out_dir / "sources.json").write_text(json.dumps(manifest, indent=2))
    if len(manifest) < target:
        LOGGER.warning("collected %d < target %d images; add queries or lower --min-short-side",
                       len(manifest), target)
    return manifest


# --------------------------------------------------------------------------- #
# Stage 2: zero-shot annotation (Grounding DINO + SAM)
# --------------------------------------------------------------------------- #
@dataclass
class Detection:
    category: str
    score: float
    box_xyxy: List[float]


class AutoLabeler:
    """Text-prompted detection (Grounding DINO) followed by box-prompted SAM masks."""

    def __init__(self, device: str, dino_id: str, sam_id: str, box_threshold: float,
                 text_threshold: float, nms_iou: float = 0.6, max_per_class: int = 5):
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                                  SamModel, SamProcessor)
        self.torch, self.device = torch, device
        self.dino_proc = AutoProcessor.from_pretrained(dino_id)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(dino_id).to(device).eval()
        self.sam_proc = SamProcessor.from_pretrained(sam_id)
        self.sam = SamModel.from_pretrained(sam_id).to(device).eval()
        self.box_thr, self.text_thr = box_threshold, text_threshold
        self.nms_iou, self.max_per_class = nms_iou, max_per_class

    def detect(self, image, prompts: Dict[str, str]) -> List[Detection]:
        """One Grounding DINO pass per category, so labels come from the prompt, not text parsing."""
        from torchvision.ops import nms
        torch, found = self.torch, []
        w, h = image.size
        for category, prompt in prompts.items():
            inputs = self.dino_proc(images=image, text=prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.dino(**inputs)
            res = self.dino_proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=self.box_thr,
                text_threshold=self.text_thr, target_sizes=[(h, w)])[0]
            if len(res["boxes"]) == 0:
                continue
            boxes, scores = res["boxes"].cpu(), res["scores"].cpu()
            keep = nms(boxes, scores, self.nms_iou)[: self.max_per_class]
            for i in keep.tolist():
                x0, y0, x1, y1 = boxes[i].tolist()
                box = [max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1)]
                found.append(Detection(category, float(scores[i]), box))
        return found

    def segment(self, image, boxes: List[List[float]]) -> List[np.ndarray]:
        torch = self.torch
        inputs = self.sam_proc(image, input_boxes=[boxes], return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.sam(**inputs, multimask_output=False)
        masks = self.sam_proc.image_processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu())[0]  # (n_boxes, 1, H, W) bool
        return [m[0].numpy().astype(np.uint8) for m in masks]


def mask_to_polygons(mask: np.ndarray, epsilon_frac: float = 0.002,
                     min_area: float = 16.0) -> List[List[float]]:
    """Binary mask -> list of flat COCO polygons ``[x1, y1, x2, y2, ...]``."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        approx = cv2.approxPolyDP(contour, epsilon_frac * cv2.arcLength(contour, True), True)
        if len(approx) >= 3:
            polygons.append([round(float(v), 2) for v in approx.reshape(-1, 2).flatten()])
    return polygons


def polygons_to_bbox(polygons: List[List[float]]) -> List[float]:
    pts = np.concatenate([np.asarray(p).reshape(-1, 2) for p in polygons])
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return [round(float(x0), 2), round(float(y0), 2), round(float(x1 - x0), 2),
            round(float(y1 - y0), 2)]


def build_annotation(ann_id: int, image_id: int, category_id: int, det: Detection,
                     mask: Optional[np.ndarray]) -> Optional[dict]:
    polygons = mask_to_polygons(mask) if mask is not None else []
    if polygons:  # bbox derived from the polygon so box and mask are consistent
        bbox, area = polygons_to_bbox(polygons), float(mask.sum())
    else:         # fall back to the detector box
        x0, y0, x1, y1 = det.box_xyxy
        bbox, area = [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)], \
            round((x1 - x0) * (y1 - y0), 2)
    if bbox[2] < 2 or bbox[3] < 2:
        return None
    return {"id": ann_id, "image_id": image_id, "category_id": category_id, "bbox": bbox,
            "area": area, "segmentation": polygons, "iscrowd": 0, "score": round(det.score, 4)}


def annotate_images(image_dir: Path, out_json: Path, categories: Dict[str, str], device: str,
                    dino_id: str, sam_id: str, box_threshold: float, text_threshold: float,
                    use_sam: bool = True) -> dict:
    from PIL import Image
    labeler = AutoLabeler(device, dino_id, sam_id, box_threshold, text_threshold)
    cat_ids = {name: i for i, name in enumerate(categories, start=1)}
    coco = {
        "info": {"description": "Auto-labelled industrial robot arm dataset",
                 "version": "1.0", "date_created": time.strftime("%Y-%m-%d")},
        "licenses": [{"id": 1, "name": "Per-image Wikimedia Commons licence (see manifest)",
                      "url": "https://commons.wikimedia.org"}],
        "images": [], "annotations": [],
        "categories": [{"id": i, "name": n, "supercategory": "robot"}
                       for n, i in cat_ids.items()],
    }
    manifest_path = image_dir / "sources.json"
    sources = ({m["file_name"]: m for m in json.loads(manifest_path.read_text())}
               if manifest_path.exists() else {})
    ann_id = 1
    for image_id, path in enumerate(sorted(image_dir.glob("*.jpg")), start=1):
        image = Image.open(path).convert("RGB")
        w, h = image.size
        coco["images"].append({"id": image_id, "file_name": path.name, "width": w, "height": h,
                               "license": 1,
                               "source_url": sources.get(path.name, {}).get("source_page", "")})
        dets = labeler.detect(image, categories)
        masks = (labeler.segment(image, [d.box_xyxy for d in dets])
                 if dets and use_sam else [None] * len(dets))
        for det, mask in zip(dets, masks):
            ann = build_annotation(ann_id, image_id, cat_ids[det.category], det, mask)
            if ann:
                coco["annotations"].append(ann)
                ann_id += 1
        LOGGER.info("[%d] %s -> %d objects", image_id, path.name, len(dets))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(coco))
    return coco


# --------------------------------------------------------------------------- #
# Stage 3: strict COCO validation
# --------------------------------------------------------------------------- #
class COCOValidationError(ValueError):
    pass


def validate_coco(coco: dict, image_dir: Optional[Path] = None, tol: float = 1.5) -> List[str]:
    """Return a list of problems (empty list == valid)."""
    problems: List[str] = []
    for key in ("images", "annotations", "categories"):
        if not isinstance(coco.get(key), list):
            problems.append(f"missing or non-list key '{key}'")
    if problems:
        return problems
    image_ids = [im.get("id") for im in coco["images"]]
    cat_ids = [c.get("id") for c in coco["categories"]]
    ann_ids = [a.get("id") for a in coco["annotations"]]
    for label, ids in (("image", image_ids), ("category", cat_ids), ("annotation", ann_ids)):
        if len(ids) != len(set(ids)):
            problems.append(f"duplicate {label} ids")
    images = {im["id"]: im for im in coco["images"]}
    for im in coco["images"]:
        for k in ("id", "file_name", "width", "height"):
            if k not in im:
                problems.append(f"image {im.get('id')} missing '{k}'")
        if image_dir is not None and not (image_dir / im.get("file_name", "")).exists():
            problems.append(f"image file not found: {im.get('file_name')}")
    for a in coco["annotations"]:
        aid = a.get("id")
        if a.get("image_id") not in images:
            problems.append(f"ann {aid}: unknown image_id {a.get('image_id')}")
            continue
        if a.get("category_id") not in cat_ids:
            problems.append(f"ann {aid}: unknown category_id {a.get('category_id')}")
        bbox = a.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4):
            problems.append(f"ann {aid}: bbox must be [x, y, w, h]")
            continue
        x, y, w, h = bbox
        im = images[a["image_id"]]
        if w <= 0 or h <= 0:
            problems.append(f"ann {aid}: non-positive bbox size")
        if x < -tol or y < -tol or x + w > im["width"] + tol or y + h > im["height"] + tol:
            problems.append(f"ann {aid}: bbox outside image bounds")
        if not a.get("area", 0) > 0:
            problems.append(f"ann {aid}: area must be > 0")
        if a.get("iscrowd", 0) not in (0, 1):
            problems.append(f"ann {aid}: iscrowd must be 0/1")
        for poly in a.get("segmentation", []) if isinstance(a.get("segmentation"), list) else []:
            if len(poly) < 6 or len(poly) % 2:
                problems.append(f"ann {aid}: polygon needs an even number (>= 6) of coordinates")
                continue
            pts = np.asarray(poly).reshape(-1, 2)
            if (pts.min(0) < np.array([x, y]) - tol).any() or \
                    (pts.max(0) > np.array([x + w, y + h]) + tol).any():
                problems.append(f"ann {aid}: polygon extends beyond its bbox")
    return problems


def validate_file(coco_path: Path, image_dir: Optional[Path]) -> None:
    coco = json.loads(coco_path.read_text())
    problems = validate_coco(coco, image_dir)
    try:  # secondary check with the reference implementation, when installed
        from pycocotools.coco import COCO
        COCO(str(coco_path))
    except ImportError:
        LOGGER.warning("pycocotools not installed; skipped reference loader check")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"pycocotools failed to load file: {exc}")
    if problems:
        raise COCOValidationError(f"{len(problems)} problem(s), first 10: {problems[:10]}")
    LOGGER.info("COCO validation passed: %d images, %d annotations, %d categories",
                len(coco["images"]), len(coco["annotations"]), len(coco["categories"]))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_categories(items: Optional[Sequence[str]]) -> Dict[str, str]:
    if not items:
        return dict(DEFAULT_CATEGORIES)
    cats = {}
    for item in items:  # "name=prompt text."  or just "name"
        name, _, prompt = item.partition("=")
        prompt = prompt or name.replace("_", " ")
        cats[name.strip()] = prompt.strip().lower().rstrip(".") + "."
    return cats


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def add_scrape(sp):
        sp.add_argument("--out", "--image-dir", type=Path, dest="out", default=Path("data/images"))
        sp.add_argument("--target", type=int, default=170, help="images to collect (>=150)")
        sp.add_argument("--min-short-side", "--min-side", type=int, dest="min_short_side", default=600)
        sp.add_argument("--width", type=int, default=1600, help="max width requested from Commons")
        sp.add_argument("--contact", default="unknown@example.com",
                        help="contact e-mail placed in the User-Agent (Wikimedia policy)")
        sp.add_argument("--query", action="append", dest="queries")
        sp.add_argument("--queries", nargs="+", dest="queries")
        sp.add_argument("--headed", action="store_true")

    def add_annotate(sp):
        sp.add_argument("--images", "--image-dir", type=Path, dest="images", default=Path("data/images"))
        sp.add_argument("--coco-out", "--ann-out", type=Path, dest="coco_out",
                        default=Path("data/annotations/instances.json"))
        sp.add_argument("--category", action="append", dest="categories",
                        help="repeatable: name='grounding prompt.'")
        sp.add_argument("--categories", nargs="+", dest="categories",
                        help="class names (prompt = name) or name=prompt items")
        sp.add_argument("--dino", default="IDEA-Research/grounding-dino-tiny")
        sp.add_argument("--sam", default="facebook/sam-vit-base")
        sp.add_argument("--box-threshold", type=float, default=0.30)
        sp.add_argument("--text-threshold", type=float, default=0.25)
        sp.add_argument("--no-sam", action="store_true", help="boxes only")
        sp.add_argument("--device", default=None)

    add_scrape(sub.add_parser("scrape"))
    add_annotate(sub.add_parser("annotate"))
    v = sub.add_parser("validate")
    v.add_argument("--coco", "--ann-out", type=Path, dest="coco",
                   default=Path("data/annotations/instances.json"))
    v.add_argument("--images", "--image-dir", type=Path, dest="images", default=Path("data/images"))
    both = sub.add_parser("all")
    add_scrape(both)
    both.add_argument("--coco-out", "--ann-out", type=Path, dest="coco_out",
                      default=Path("data/annotations/instances.json"))
    both.add_argument("--category", action="append", dest="categories")
    both.add_argument("--categories", nargs="+", dest="categories")
    both.add_argument("--dino", default="IDEA-Research/grounding-dino-tiny")
    both.add_argument("--sam", default="facebook/sam-vit-base")
    both.add_argument("--box-threshold", type=float, default=0.30)
    both.add_argument("--text-threshold", type=float, default=0.25)
    both.add_argument("--no-sam", action="store_true")
    both.add_argument("--device", default=None)
    return p


def run_scrape(args) -> None:
    manifest = scrape_images(args.out, args.queries or DEFAULT_QUERIES, args.target,
                             args.min_short_side, args.width, args.contact, not args.headed)
    LOGGER.info("scraped %d images -> %s", len(manifest), args.out)


def run_annotate(args, image_dir: Path) -> None:
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    coco_out = args.coco_out
    annotate_images(image_dir, coco_out, parse_categories(args.categories), device, args.dino,
                    args.sam, args.box_threshold, args.text_threshold, not args.no_sam)
    validate_file(coco_out, image_dir)  # gate: do not proceed to Phase 2 if invalid


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    try:
        if args.command == "scrape":
            run_scrape(args)
        elif args.command == "annotate":
            run_annotate(args, args.images)
        elif args.command == "validate":
            validate_file(args.coco, args.images)
        else:
            run_scrape(args)
            run_annotate(args, args.out)
    except COCOValidationError as exc:
        LOGGER.error("COCO validation FAILED: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
