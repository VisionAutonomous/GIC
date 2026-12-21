"""Train the three-class GIC detector on KITTI."""

from __future__ import annotations

import argparse
import hashlib
import math
import random
from collections import defaultdict
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from PIL import Image
from torch.optim import Optimizer
from torch.utils.data import DataLoader, Dataset

from model import (
    CLASSES,
    CameraBatch,
    build_model,
    calibration,
    gic_loss,
    kitti_dir,
    preprocess,
    restore,
    split_ids,
)


def train_step(model, criterion, optimizer, batch, ema, epoch):
    """Apply the detector losses and GIC to a single forward pass."""
    x, P, A, sizes, scales, flips, targets = batch
    device = next(model.parameters()).device
    x, P, A, sizes, scales, flips = [v.to(device) for v in (x, P, A, sizes, scales, flips)]
    targets = [{key: v.to(device) for key, v in t.items()} for t in targets]
    camera = CameraBatch(P, A, scales)
    optimizer.zero_grad(set_to_none=True)
    outputs, dn, meta, *updated = model(x, P, targets, sizes, *ema)
    residual = outputs.pop("depth_residual")
    losses = criterion(outputs, targets, outputs_dn=dn, dn_meta=meta)
    native = sum(
        losses[key] * criterion.weight_dict[key] for key in losses if key in criterion.weight_dict
    )
    geometry, stats = gic_loss(
        outputs,
        targets,
        camera,
        sizes[:, 0],
        flips,
        residual,
        criterion.matcher,
        regular_queries=model.num_queries,
    )
    weight = 0.2 * min(1.0, epoch / 5.0)
    loss = native + weight * geometry
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    optimizer.step()
    ema = [v.detach() if v is not None else None for v in updated]
    return float(loss.detach()), float(geometry.detach()), stats, ema


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(_):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="KITTI object detection root")
    parser.add_argument("--init", type=Path, help="Optional compatible three-class detector checkpoint")
    parser.add_argument("--output", type=Path, default=Path("gic.pth"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=11)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.25e-5)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--limit", type=int, help="Use only the first N training images for a quick check"
    )
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0 or not (0 < args.lr < math.inf):
        parser.error("Invalid training settings")
    if args.output.exists():
        parser.error(f"{args.output} exists. Use a new --output path.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model, criterion = build_model(args.device)
    ema = restore(model, args.init, criterion) if args.init else [None] * 4
    model.requires_grad_(True)
    model.train()
    criterion.train()
    optimizer = build_optimizer(model, dict(lr=args.lr, weight_decay=1e-4))
    data = TrainingSet(args.data, args.limit)
    loader = DataLoader(
        data,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=args.workers,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(args.seed),
    )
    print(f"Training on {len(data)} images, device {args.device}", flush=True)
    for epoch in range(1, args.epochs + 1):
        total = steps = empty = 0
        for index, batch in enumerate(loader, 1):
            if not any(len(t["labels"]) for t in batch[-1]):
                # Denoising queries need at least one annotated object in the batch.
                empty += 1
                continue
            key = f"{args.seed}:{epoch}:{index}:model".encode()
            seed_all(int.from_bytes(hashlib.sha256(key).digest()[:4], "big"))
            loss, aux, stats, ema = train_step(model, criterion, optimizer, batch, ema, epoch)
            total += loss
            steps += 1
            if index % 20 == 0 or index == len(loader):
                print(
                    f"epoch {epoch}  step {index}/{len(loader)}  loss {loss:.4f}  "
                    f"GIC {aux:.5f}  active {stats['rescuable']}/{stats['eligible']}",
                    flush=True,
                )
        if not steps:
            raise RuntimeError("No labeled training batches. Check the KITTI input.")
        print(f"epoch {epoch}  mean loss {total / steps:.4f}  empty batches {empty}", flush=True)
    with TemporaryDirectory(dir=args.output.parent) as folder:
        tmp = Path(folder) / "weights.pth"
        torch.save(model.state_dict(), tmp)
        tmp.replace(args.output)
    print("Saved", args.output)


# KITTI targets in the original camera frame and the augmented input frame.


def distort(image):
    """Use the photometric augmentation order of the detector."""
    r = np.random
    a = np.asarray(image, dtype=np.float32).copy()
    if r.randint(2):
        a += r.uniform(-32, 32)
    early_contrast = r.randint(2)
    if early_contrast and r.randint(2):
        a *= r.uniform(0.5, 1.5)
    hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    if r.randint(2):
        hsv[:, :, 1] *= r.uniform(0.5, 1.5)
    if r.randint(2):
        hue = hsv[:, :, 0]
        hue += r.uniform(-18, 18)
        hue[hue > 360] -= 360
        hue[hue < 0] += 360
    a = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if not early_contrast and r.randint(2):
        a *= r.uniform(0.5, 1.5)
    if r.randint(2):
        a = a[:, :, list(permutations(range(3)))[r.randint(6)]]
    return Image.fromarray(a.astype(np.uint8))


def encode(lines, P, size, transform, flipped, scale):
    """Keep at most 50 valid objects. Preserve pre-augmentation centers and yaw for GIC."""
    resolution = np.array([1280, 384])
    region = np.zeros((384, 1280), bool)
    dims = {
        "boxes": 4,
        "boxes_3d": 6,
        "depth": 1,
        "size_3d": 3,
        "heading_bin": 1,
        "heading_res": 1,
        "center_camera": 3,
        "dimensions_camera": 3,
    }
    targets = {
        key: np.zeros((50, count), np.int64 if key == "heading_bin" else np.float32)
        for key, count in dims.items()
    }
    targets["labels"] = np.zeros(50, dtype=np.int64)
    targets["yaw_camera"] = np.zeros(50, dtype=np.float32)
    count = 0
    for line in lines:
        row = line.split()
        if not row or row[0] not in CLASSES:
            continue
        rect = np.asarray(row[4:8], np.float32)
        h, w, length = map(float, row[8:11])
        pos = np.asarray(row[11:14], np.float32)
        yaw = float(row[14])
        if (
            float(row[1]) > 0.5
            or float(row[2]) > 2
            or rect[3] - rect[1] + 1 < 25
            or not 2 <= pos[2] <= 65
        ):
            continue
        if flipped:
            rect[[0, 2]] = size[0] - rect[[2, 0]]
        midpoint = (rect[0] + rect[2]) / 2
        for j in (0, 2):
            rect[j : j + 2] = transform @ np.array([*rect[j : j + 2], 1], np.float32)
        x1, y1, x2, y2 = rect
        left, top = max(int(x1), 0), max(int(y1), 0)
        right, bottom = min(int(x2), 1280), min(int(y2), 384)
        if right > left and bottom > top:
            region[top:bottom, left:right] = 1
        center = pos + np.array([0, -h / 2, 0], np.float32)
        uv = (P @ np.array([*center, 1], np.float32))[:2] / center[2]
        if flipped:
            uv[0] = size[0] - uv[0]
        point = transform @ np.array([*uv, 1], np.float32)
        if (point < 0).any() or (point >= resolution).any():
            continue
        u, v = point / resolution
        rect[:2] /= resolution
        rect[2:] /= resolution
        extents = (u - rect[0], rect[2] - u, v - rect[1], rect[3] - v)
        if min(extents) < 0 or count == 50:
            continue
        theta = np.pi - yaw if flipped else yaw
        alpha = theta - np.arctan2(midpoint - P[0, 2], P[0, 0])
        heading, residual = angle2class(alpha)
        t = count
        count += 1
        targets["labels"][t] = CLASSES.index(row[0])
        targets["boxes"][t] = [
            (x1 + x2) / 2 / 1280,
            (y1 + y2) / 2 / 384,
            (x2 - x1) / 1280,
            (y2 - y1) / 384,
        ]
        targets["boxes_3d"][t] = [u, v, *extents]
        targets["depth"][t] = pos[2] * scale
        targets["size_3d"][t] = [h, w, length]
        targets["heading_bin"][t] = heading
        targets["heading_res"][t] = residual
        targets["center_camera"][t] = center
        targets["dimensions_camera"][t] = [h, w, length]
        targets["yaw_camera"][t] = yaw
    result = {key: torch.from_numpy(value[:count]) for key, value in targets.items()}
    result["obj_region"] = torch.from_numpy(region)
    return result


def angle2class(angle):
    angle = angle % (2 * np.pi)
    assert angle >= 0 and angle <= 2 * np.pi
    angle_per_class = 2 * np.pi / 12.0
    shifted_angle = (angle + angle_per_class / 2) % (2 * np.pi)
    class_id = int(shifted_angle / angle_per_class)
    residual_angle = shifted_angle - (class_id * angle_per_class + angle_per_class / 2)
    return (class_id, residual_angle)


class TrainingSet(Dataset):
    """Mix training frames only when P2 and original image sizes coincide."""

    def __init__(self, root, limit=None):
        self.ids = split_ids("train")
        if limit is not None:
            if not 1 <= limit <= len(self.ids):
                raise ValueError("Invalid number of training images")
            self.ids = self.ids[:limit]
        self.images = kitti_dir(root, "image_2", "train")
        self.labels = kitti_dir(root, "label_2", "train")
        self.cameras = {}
        self.groups = defaultdict(list)
        calibs = kitti_dir(root, "calib", "train")
        for sid in self.ids:
            P = calibration(calibs / f"{sid:06d}.txt")
            self.cameras[sid] = P
            with Image.open(self.images / f"{sid:06d}.png") as im:
                self.groups[P.tobytes(), im.size].append(sid)

    def __len__(self):
        return len(self.ids)

    def image(self, sid):
        with Image.open(self.images / f"{sid:06d}.png") as im:
            return im.convert("RGB")

    def annotations(self, sid):
        return (self.labels / f"{sid:06d}.txt").read_text().splitlines()

    def __getitem__(self, index):
        sid = self.ids[index]
        image = self.image(sid)
        lines = self.annotations(sid)
        P = self.cameras[sid]
        if np.random.random() < 0.5:
            pool = [i for i in self.groups[P.tobytes(), image.size] if i != sid]
            for _ in range(min(50, len(pool))):
                partner = pool[np.random.randint(len(pool))]
                other = self.annotations(partner)
                if len(lines) + len(other) < 50:
                    image = Image.blend(image, self.image(partner), 0.5)
                    lines.extend(other)
                    break
        size = np.asarray(image.size)
        np.random.random()  # Preserve the detector's random draw before photometric augmentation.
        image = distort(image)
        flipped = np.random.random() < 0.5
        if flipped:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        center = size / 2.0
        scale = 1.0
        if np.random.random() < 0.5:
            scale = float(np.clip(np.random.randn() * 0.05 + 1, 0.95, 1.05))
            center += size * np.clip(np.random.randn(2) * 0.05, -0.1, 0.1)
        x, A, transform = preprocess(image, center, size[0] * scale)
        if flipped:
            A = A @ np.array([[-1, 0, size[0]], [0, 1, 0], [0, 0, 1]], np.float32)
        targets = encode(lines, P, size, transform, flipped, scale)
        return x, P, A, size.astype(np.float32), np.float32(scale), np.bool_(flipped), targets


def collate(samples):
    *columns, targets = zip(*samples)
    return (*[torch.from_numpy(np.stack(column)) for column in columns], targets)


# MonoDLGD AdamW update with separate bias and weight decay groups.


class NativeCompatAdamW(Optimizer):
    def __init__(self, params, lr=0.0002, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.0001):
        if (
            not all(math.isfinite(float(v)) for v in (lr, eps, weight_decay, *betas))
            or lr < 0
            or eps <= 0
            or (weight_decay < 0)
        ):
            raise ValueError("Invalid optimizer hyperparameter")
        if not (0 <= betas[0] < 1 and 0 <= betas[1] < 1):
            raise ValueError("Invalid betas")
        super().__init__(
            params,
            dict(lr=float(lr), betas=tuple(betas), eps=float(eps), weight_decay=float(weight_decay)),
        )

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        with torch.no_grad():
            return self._step_no_grad(loss)

    def _step_no_grad(self, loss):
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("NativeCompatAdamW does not support sparse gradients")
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                exp_avg, exp_avg_sq = (state["exp_avg"], state["exp_avg_sq"])
                state["step"] += 1
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                denom = exp_avg_sq.sqrt().add_(group["eps"])
                bc1 = 1 - beta1 ** state["step"]
                bc2 = 1 - beta2 ** state["step"]
                step_size = group["lr"] * math.sqrt(bc2) / bc1
                update = p.mul(group["weight_decay"]).addcdiv(exp_avg, denom, value=1.0)
                p.add_(update, alpha=-step_size)
        return loss


def build_optimizer(model, cfg):
    biases, weights = ([], [])
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in seen:
            raise RuntimeError(f"Duplicate trainable parameter object: {name}")
        seen.add(id(p))
        (biases if "bias" in name else weights).append(p)
    if not biases and (not weights):
        raise RuntimeError("No trainable parameters")
    groups = []
    if biases:
        groups.append({"params": biases, "weight_decay": 0.0})
    if weights:
        groups.append({"params": weights, "weight_decay": float(cfg["weight_decay"])})
    return NativeCompatAdamW(groups, lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))


if __name__ == "__main__":
    main()
