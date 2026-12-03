"""Train a from-scratch CNN object detector (CenterNet-style) on the COCO dataset.

Contents: custom backbone + FPN-lite neck + heads, custom focal/L1 loss, manual training
loop (AMP, grad clipping, OneCycle LR schedule), early stopping, mAP@0.5 evaluation and
TensorBoard / Weights & Biases tracking.  No Trainer wrappers, no pretrained weights.

Example:
    python train.py --ann data/annotations/instances.json --images data/images \
        --out-dir outputs --tracker tensorboard
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import (CocoDetectionDataset, collate_fn, denormalize_image, draw_boxes,
                     split_image_ids)

LOGGER = logging.getLogger("train")


# --------------------------------------------------------------------------- #
# Config / reproducibility
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    ann: str = "data/annotations/instances.json"
    images: str = "data/images"
    out_dir: str = "outputs"
    img_size: int = 384
    max_samples: int = 0  # >0: smoke-test on a subset
    batch_size: int = 16
    epochs: int = 100
    lr: float = 2e-3
    weight_decay: float = 1e-4
    val_fraction: float = 0.2
    patience: int = 15
    min_delta: float = 1e-3
    grad_clip: float = 5.0
    width: int = 32
    num_workers: int = 2
    seed: int = 42
    amp: bool = True
    tracker: str = "tensorboard"  # tensorboard | wandb | none
    wandb_project: str = "augle-vision-audit"
    num_vis: int = 8


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


# --------------------------------------------------------------------------- #
# Model: residual backbone -> FPN-lite neck (stride 4) -> three heads
# --------------------------------------------------------------------------- #
class ConvBNAct(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, k: int = 3, stride: int = 1, act: bool = True):
        layers: List[nn.Module] = [
            nn.Conv2d(c_in, c_out, k, stride, k // 2, bias=False), nn.BatchNorm2d(c_out)]
        if act:
            layers.append(nn.SiLU(inplace=True))
        super().__init__(*layers)


class ResidualBlock(nn.Module):
    """Two 3x3 convs + identity (or 1x1-projection) skip connection."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvBNAct(c_in, c_out, 3, stride)
        self.conv2 = ConvBNAct(c_out, c_out, 3, 1, act=False)
        self.shortcut = (nn.Identity() if stride == 1 and c_in == c_out
                         else ConvBNAct(c_in, c_out, 1, stride, act=False))
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.shortcut(x))


def make_stage(c_in: int, c_out: int, blocks: int) -> nn.Sequential:
    layers = [ResidualBlock(c_in, c_out, stride=2)]
    layers += [ResidualBlock(c_out, c_out) for _ in range(blocks - 1)]
    return nn.Sequential(*layers)


class Backbone(nn.Module):
    """Strides 4/8/16/32 feature maps.  Depth (2-2-3-2 blocks) is set by data size."""

    def __init__(self, width: int = 32):
        super().__init__()
        w = width
        self.stem = nn.Sequential(ConvBNAct(3, w, 5, 2), ConvBNAct(w, w, 3, 1))  # /2
        self.stage1 = make_stage(w, 2 * w, 2)       # /4
        self.stage2 = make_stage(2 * w, 4 * w, 2)   # /8
        self.stage3 = make_stage(4 * w, 8 * w, 3)   # /16
        self.stage4 = make_stage(8 * w, 8 * w, 2)   # /32
        self.channels = (2 * w, 4 * w, 8 * w, 8 * w)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        c2 = self.stage1(self.stem(x))
        c3 = self.stage2(c2)
        c4 = self.stage3(c3)
        c5 = self.stage4(c4)
        return c2, c3, c4, c5


class FPNLite(nn.Module):
    """Top-down pathway fusing C5..C2 into one stride-4 map."""

    def __init__(self, in_channels: Sequence[int], out_channels: int = 96):
        super().__init__()
        self.lateral = nn.ModuleList(ConvBNAct(c, out_channels, 1) for c in in_channels)
        self.smooth = nn.ModuleList(ConvBNAct(out_channels, out_channels, 3)
                                    for _ in in_channels[:-1])

    def forward(self, feats: Sequence[torch.Tensor]) -> torch.Tensor:
        laterals = [l(f) for l, f in zip(self.lateral, feats)]
        x = laterals[-1]
        for i in range(len(laterals) - 2, -1, -1):
            x = F.interpolate(x, size=laterals[i].shape[-2:], mode="nearest") + laterals[i]
            x = self.smooth[i](x)
        return x


def make_head(c_in: int, c_out: int, bias: float = 0.0) -> nn.Sequential:
    head = nn.Sequential(nn.Conv2d(c_in, 64, 3, padding=1), nn.SiLU(inplace=True),
                         nn.Conv2d(64, c_out, 1))
    nn.init.constant_(head[-1].bias, bias)
    return head


class CenterNetLite(nn.Module):
    def __init__(self, num_classes: int, width: int = 32, neck_channels: int = 96):
        super().__init__()
        self.backbone = Backbone(width)
        self.neck = FPNLite(self.backbone.channels, neck_channels)
        self.heatmap = make_head(neck_channels, num_classes, bias=-2.19)  # prior p ~ 0.1
        self.size = make_head(neck_channels, 2)
        self.offset = make_head(neck_channels, 2)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None and m.kernel_size == (3, 3):
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.neck(self.backbone(x))
        return {"hm": self.heatmap(feat), "wh": self.size(feat), "reg": self.offset(feat)}


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def gather_feature(feat: torch.Tensor, ind: torch.Tensor) -> torch.Tensor:
    """(B,C,H,W) + flat indices (B,K) -> (B,K,C)."""
    flat = feat.flatten(2).transpose(1, 2)
    return flat.gather(1, ind.unsqueeze(2).expand(-1, -1, flat.size(2)))


def penalty_reduced_focal_loss(logits: torch.Tensor, gt: torch.Tensor,
                               alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    pred = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    pos_loss = torch.log(pred) * (1 - pred) ** alpha * pos
    neg_loss = torch.log(1 - pred) * pred ** alpha * (1 - gt) ** beta * (1 - pos)
    return -(pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1.0)


class CenterLoss(nn.Module):
    """Focal heatmap loss + masked L1 on size and sub-pixel offset."""

    def __init__(self, w_hm: float = 1.0, w_wh: float = 0.1, w_off: float = 1.0):
        super().__init__()
        self.w_hm, self.w_wh, self.w_off = w_hm, w_wh, w_off

    @staticmethod
    def _masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(2)
        return F.l1_loss(pred * m, target * m, reduction="sum") / (m.sum() * 2 + 1e-4)

    def forward(self, out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]
                ) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = {k: v.float() for k, v in out.items()}  # loss always in fp32
        l_hm = penalty_reduced_focal_loss(out["hm"], batch["heatmap"])
        l_wh = self._masked_l1(gather_feature(out["wh"], batch["ind"]), batch["wh"],
                               batch["reg_mask"])
        l_off = self._masked_l1(gather_feature(out["reg"], batch["ind"]), batch["reg"],
                                batch["reg_mask"])
        total = self.w_hm * l_hm + self.w_wh * l_wh + self.w_off * l_off
        return total, {"hm": l_hm.detach(), "wh": l_wh.detach(), "off": l_off.detach()}


# --------------------------------------------------------------------------- #
# Decoding + mAP@0.5
# --------------------------------------------------------------------------- #
@torch.no_grad()
def decode_detections(out: Dict[str, torch.Tensor], stride: int = 4, topk: int = 50,
                      score_thresh: float = 0.05) -> List[Dict[str, np.ndarray]]:
    heat = torch.sigmoid(out["hm"].float())
    heat = heat * (F.max_pool2d(heat, 3, stride=1, padding=1) == heat).float()  # peak NMS
    b, c, h, w = heat.shape
    scores, idx = torch.topk(heat.view(b, -1), topk)
    classes = idx // (h * w)
    pix = idx % (h * w)
    wh = gather_feature(out["wh"].float(), pix)
    reg = gather_feature(out["reg"].float(), pix)
    xs = (pix % w).float() + reg[..., 0]
    ys = (pix // w).float() + reg[..., 1]
    boxes = torch.stack([xs - wh[..., 0] / 2, ys - wh[..., 1] / 2,
                         xs + wh[..., 0] / 2, ys + wh[..., 1] / 2], dim=-1) * stride
    results = []
    for i in range(b):
        keep = scores[i] >= score_thresh
        results.append({"boxes": boxes[i][keep].cpu().numpy(),
                        "scores": scores[i][keep].cpu().numpy(),
                        "labels": classes[i][keep].cpu().numpy()})
    return results


def box_iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    ix0, iy0 = np.maximum(box[0], boxes[:, 0]), np.maximum(box[1], boxes[:, 1])
    ix1, iy1 = np.minimum(box[2], boxes[:, 2]), np.minimum(box[3], boxes[:, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area_a = (box[2] - box[0]) * (box[3] - box[1])
    area_b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def average_precision(tp: np.ndarray, num_gt: int) -> float:
    """All-point interpolated AP from a score-sorted TP/FP vector."""
    if num_gt == 0:
        return float("nan")
    if tp.size == 0:
        return 0.0
    cum_tp, cum_fp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = cum_tp / num_gt
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    steps = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[steps + 1] - mrec[steps]) * mpre[steps + 1]))


def evaluate_map(preds: List[Dict[str, np.ndarray]], gt_boxes: List[np.ndarray],
                 gt_labels: List[np.ndarray], num_classes: int, iou_thr: float = 0.5
                 ) -> Tuple[float, List[float]]:
    per_class = []
    for cls in range(num_classes):
        records = []  # (score, image_idx, box)
        for i, p in enumerate(preds):
            for s, b in zip(p["scores"][p["labels"] == cls], p["boxes"][p["labels"] == cls]):
                records.append((float(s), i, b))
        records.sort(key=lambda r: -r[0])
        gts = {i: gt_boxes[i][gt_labels[i] == cls] for i in range(len(preds))}
        used = {i: np.zeros(len(g), bool) for i, g in gts.items()}
        num_gt = sum(len(g) for g in gts.values())
        tp = np.zeros(len(records))
        for r, (_, i, box) in enumerate(records):
            if len(gts[i]) == 0:
                continue
            ious = box_iou_one_to_many(box, gts[i])
            j = int(np.argmax(ious))
            if ious[j] >= iou_thr and not used[i][j]:
                used[i][j], tp[r] = True, 1.0
        per_class.append(average_precision(tp, num_gt))
    valid = [a for a in per_class if not np.isnan(a)]
    return (float(np.mean(valid)) if valid else 0.0), per_class


# --------------------------------------------------------------------------- #
# Early stopping, tracking
# --------------------------------------------------------------------------- #
class EarlyStopping:
    def __init__(self, patience: int, min_delta: float = 0.0, mode: str = "min"):
        self.patience, self.min_delta, self.mode = patience, min_delta, mode
        self.best: Optional[float] = None
        self.bad_epochs = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        """Returns True if ``value`` is a new best."""
        sign = 1.0 if self.mode == "min" else -1.0
        improved = self.best is None or sign * (value - self.best) < -self.min_delta
        if improved:
            self.best, self.bad_epochs = value, 0
        else:
            self.bad_epochs += 1
            self.should_stop = self.bad_epochs >= self.patience
        return improved


class Tracker:
    """No-op tracker; subclasses log to TensorBoard or W&B."""

    def log_scalars(self, values: Dict[str, float], step: int) -> None: ...
    def log_image(self, tag: str, image_rgb: np.ndarray, step: int) -> None: ...
    def close(self) -> None: ...


class TensorBoardTracker(Tracker):
    def __init__(self, run_dir: Path):
        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(str(run_dir / "tensorboard"))

    def log_scalars(self, values: Dict[str, float], step: int) -> None:
        for k, v in values.items():
            self.writer.add_scalar(k, v, step)

    def log_image(self, tag: str, image_rgb: np.ndarray, step: int) -> None:
        self.writer.add_image(tag, image_rgb, step, dataformats="HWC")

    def close(self) -> None:
        self.writer.close()


class WandbTracker(Tracker):
    def __init__(self, project: str, run_dir: Path, config: dict):
        import wandb
        self.wandb = wandb
        self.run = wandb.init(project=project, name=run_dir.name, config=config,
                              dir=str(run_dir))

    def log_scalars(self, values: Dict[str, float], step: int) -> None:
        self.wandb.log(values, step=step)

    def log_image(self, tag: str, image_rgb: np.ndarray, step: int) -> None:
        self.wandb.log({tag: self.wandb.Image(image_rgb)}, step=step)

    def close(self) -> None:
        self.run.finish()


def build_tracker(cfg: TrainConfig, run_dir: Path) -> Tracker:
    if cfg.tracker == "tensorboard":
        return TensorBoardTracker(run_dir)
    if cfg.tracker == "wandb":
        return WandbTracker(cfg.wandb_project, run_dir, asdict(cfg))
    return Tracker()


# --------------------------------------------------------------------------- #
# Train / validate
# --------------------------------------------------------------------------- #
def to_device(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: CenterLoss,
                    optimizer: torch.optim.Optimizer, scheduler, scaler: torch.amp.GradScaler,
                    device: torch.device, grad_clip: float, use_amp: bool) -> Dict[str, float]:
    model.train()
    sums = {"loss": 0.0, "hm": 0.0, "wh": 0.0, "off": 0.0}
    seen = 0
    for batch in loader:
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            out = model(batch["image"])
        loss, parts = criterion(out, batch)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)                       # clip true (unscaled) gradients
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()                                 # OneCycle: per-iteration
        n = batch["image"].size(0)
        seen += n
        sums["loss"] += loss.item() * n
        for k, v in parts.items():
            sums[k] += v.item() * n
    return {k: v / max(seen, 1) for k, v in sums.items()}


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, criterion: CenterLoss,
             device: torch.device, num_classes: int) -> Dict[str, float]:
    model.eval()
    total, seen = 0.0, 0
    preds, gt_b, gt_l = [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        out = model(batch["image"])
        loss, _ = criterion(out, batch)
        n = batch["image"].size(0)
        total, seen = total + loss.item() * n, seen + n
        preds += decode_detections(out)
        gt_b += [b.numpy() for b in batch["gt_boxes"]]
        gt_l += [l.numpy() for l in batch["gt_labels"]]
    map50, _ = evaluate_map(preds, gt_b, gt_l, num_classes)
    return {"loss": total / max(seen, 1), "map50": map50}


def tile_images(images: Sequence[np.ndarray], cols: int = 4) -> np.ndarray:
    rows = [np.concatenate(list(images[i:i + cols]) + [np.zeros_like(images[0])] *
                           (cols - len(images[i:i + cols])), axis=1)
            for i in range(0, len(images), cols)]
    return np.concatenate(rows, axis=0)


def log_epoch_images(tracker: Tracker, model: nn.Module, train_ds: CocoDetectionDataset,
                     val_ds: CocoDetectionDataset, device: torch.device, epoch: int,
                     num_vis: int) -> None:
    """Augmented training samples (with GT boxes) + validation predictions."""
    names = train_ds.class_names
    aug = []
    for i in range(min(num_vis, len(train_ds))):
        s = train_ds[i]
        aug.append(draw_boxes(denormalize_image(s["image"].numpy()), s["gt_boxes"].numpy(),
                              s["gt_labels"].numpy(), names))
    tracker.log_image("samples/train_augmented", tile_images(aug), epoch)

    model.eval()
    vis = []
    with torch.no_grad():
        for i in range(min(num_vis, len(val_ds))):
            s = val_ds[i]
            det = decode_detections(model(s["image"].unsqueeze(0).to(device)),
                                    score_thresh=0.25)[0]
            img = denormalize_image(s["image"].numpy())
            img = draw_boxes(img, s["gt_boxes"].numpy(), s["gt_labels"].numpy(), names)
            vis.append(draw_boxes(img, det["boxes"], det["labels"], names, (255, 0, 0),
                                  det["scores"]))
    tracker.log_image("samples/val_predictions", tile_images(vis), epoch)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(TrainConfig):
        flag = "--" + f.name.replace("_", "-")
        default = f.default
        if isinstance(default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=default)
        else:
            parser.add_argument(flag, type=type(default), default=default)
    return TrainConfig(**vars(parser.parse_args()))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = parse_args()
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.amp and device.type == "cuda"
    run_dir = Path(cfg.out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    metrics_path = run_dir / "metrics_log.jsonl"
    metrics_path.write_text("")

    train_ids, val_ids = split_image_ids(cfg.ann, cfg.val_fraction, cfg.seed)
    if cfg.max_samples > 0:
        train_ids, val_ids = train_ids[:cfg.max_samples], val_ids[:max(1, cfg.max_samples // 4)]
    common = dict(coco_json=cfg.ann, image_dir=cfg.images,
                  input_size=cfg.img_size, seed=cfg.seed)
    train_ds = CocoDetectionDataset(image_ids=train_ids, train=True, **common)
    val_ds = CocoDetectionDataset(image_ids=val_ids, train=False, **common)
    LOGGER.info("train=%d val=%d classes=%s device=%s", len(train_ds), len(val_ds),
                train_ds.class_names, device)

    gen = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(train_ds, batch_size=min(cfg.batch_size, len(train_ds)),
                              shuffle=True, drop_last=len(train_ds) > cfg.batch_size,
                              num_workers=cfg.num_workers, collate_fn=collate_fn,
                              pin_memory=device.type == "cuda", generator=gen)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, collate_fn=collate_fn,
                            pin_memory=device.type == "cuda")

    model = CenterNetLite(train_ds.num_classes, cfg.width).to(device)
    LOGGER.info("parameters: %.2fM", sum(p.numel() for p in model.parameters()) / 1e6)
    criterion = CenterLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.lr, total_steps=cfg.epochs * len(train_loader), pct_start=0.1,
        anneal_strategy="cos")
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    stopper = EarlyStopping(cfg.patience, cfg.min_delta, mode="min")
    tracker = build_tracker(cfg, run_dir)

    best_epoch, best_row, last_row = 0, {}, {}
    for epoch in range(1, cfg.epochs + 1):
        start = time.time()
        train_ds.set_epoch(epoch)  # new (but reproducible) augmentations each epoch
        tr = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler,
                             device, cfg.grad_clip, use_amp)
        va = validate(model, val_loader, criterion, device, train_ds.num_classes)
        lr = optimizer.param_groups[0]["lr"]
        row = {"epoch": epoch, "train_loss": tr["loss"], "train_hm_loss": tr["hm"],
               "train_wh_loss": tr["wh"], "train_off_loss": tr["off"],
               "val_loss": va["loss"], "val_map50": va["map50"], "lr": lr,
               "seconds": time.time() - start}
        with open(metrics_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        tracker.log_scalars({"loss/train": tr["loss"], "loss/val": va["loss"],
                             "metric/val_map50": va["map50"], "lr": lr}, epoch)
        log_epoch_images(tracker, model, train_ds, val_ds, device, epoch, cfg.num_vis)

        improved = stopper.step(va["loss"])
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "epoch": epoch, "config": asdict(cfg),
                 "class_names": train_ds.class_names}
        torch.save(state, run_dir / "last.pt")
        last_row = row
        if improved:
            best_epoch, best_row = epoch, row
            torch.save(state, run_dir / "best.pt")
        LOGGER.info("epoch %3d | train %.4f | val %.4f | mAP@.5 %.3f | lr %.2e%s", epoch,
                    tr["loss"], va["loss"], va["map50"], lr, " *" if improved else "")
        if stopper.should_stop:
            LOGGER.info("early stopping at epoch %d (best epoch %d)", epoch, best_epoch)
            break
    tracker.close()
    summary = {"epochs_run": last_row.get("epoch", 0), "best_epoch": best_epoch,
               "best_val_loss": best_row.get("val_loss"), "best_val_map50": best_row.get("val_map50"),
               "final": last_row, "device": str(device), "train_images": len(train_ds),
               "val_images": len(val_ds), "classes": train_ds.class_names,
               "parameters": sum(p.numel() for p in model.parameters())}
    (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
