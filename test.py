"""Export detections from KITTI testing images and camera calibration."""

import argparse
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from model import (
    CLASSES,
    CameraBatch,
    build_model,
    calibration,
    canonical_native_yaw,
    kitti_dir,
    original_pixels,
    preprocess,
    split_ids,
    unproject,
)


class Images(Dataset):
    """Label-free input to the detector for validation or testing."""

    def __init__(self, root, split, ids):
        self.images = kitti_dir(root, "image_2", split)
        self.calib = kitti_dir(root, "calib", split)
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        sid = self.ids[index]
        P = calibration(self.calib / f"{sid:06d}.txt")
        with Image.open(self.images / f"{sid:06d}.png") as im:
            size = np.asarray(im.size, dtype=np.float32)
            x, A, _ = preprocess(im.convert("RGB"))
        return sid, x, P, A, size


# Select the 50 highest scoring query-class pairs across all three classes.


@torch.no_grad()
def native_topk_detections(outputs: dict, topk: int):
    logits = outputs["pred_logits"]
    if logits.ndim != 3 or logits.shape[-1] != 3:
        raise ValueError("Expected B,Q,3 native logits")
    b, q, _ = logits.shape
    if isinstance(topk, bool) or not isinstance(topk, int) or (not 1 <= topk <= q * 3):
        raise ValueError("topk must be an integer within the flattened query/class count")
    for key, width in (("pred_boxes", 6), ("pred_depth", 2), ("pred_3d_dim", 3), ("pred_angle", 24)):
        t = outputs[key]
        if t.shape != (b, q, width) or t.device != logits.device or t.dtype != logits.dtype:
            raise ValueError(f"Invalid native {key} shape/dtype/device")
        if not bool(torch.isfinite(t).all()):
            raise FloatingPointError(f"Nonfinite native {key}")
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError("Nonfinite native class logits")
    scores, flat = torch.topk(logits.sigmoid().view(b, -1), topk, dim=1)
    queries, labels = (flat // 3, flat % 3)

    def gather(key):
        x = outputs[key]
        return x.gather(1, queries[..., None].expand(-1, -1, x.shape[-1]))

    boxes = gather("pred_boxes")
    lo = boxes[..., :2] - boxes[..., [2, 4]]
    hi = boxes[..., :2] + boxes[..., [3, 5]]
    mid, wh = ((lo + hi) / 2, hi - lo)
    depth = gather("pred_depth")
    dets = torch.cat(
        (
            labels[..., None].to(logits),
            scores[..., None],
            mid,
            wh,
            depth[..., :1],
            gather("pred_angle"),
            gather("pred_3d_dim"),
            boxes[..., :2],
            torch.exp(-depth[..., 1:2]),
        ),
        dim=-1,
    )
    if not bool(torch.isfinite(dets).all()):
        raise FloatingPointError("Nonfinite native top-k detections, including uncertainty score")
    return dets


# Recover original pixel bounds, 3D bottom centers, orientations and calibrated scores.


@torch.no_grad()
def decode_camera_detections(dets, cam, original_width, flipped, image_ids, threshold):
    if dets.ndim != 3 or dets.shape[-1] != 37:
        raise ValueError("Expected native detection tensor B,K,37")
    if not bool(torch.isfinite(dets).all()):
        raise FloatingPointError("Nonfinite native top-k detections")
    if len(image_ids) != dets.shape[0] or len(set(map(int, image_ids))) != len(image_ids):
        raise ValueError("Invalid/duplicate image IDs in decode batch")
    cls = dets[..., 0].long()
    if not bool(((cls >= 0) & (cls < 3) & (dets[..., 0] == cls)).all()):
        raise ValueError("Invalid native class indices")
    mid, wh = (dets[..., 2:4], dets[..., 4:6])
    uv3 = dets[..., 34:36]
    lo, hi = (mid - wh / 2, mid + wh / 2)
    six = torch.cat(
        [
            uv3,
            torch.stack(
                [
                    uv3[..., 0] - lo[..., 0],
                    hi[..., 0] - uv3[..., 0],
                    uv3[..., 1] - lo[..., 1],
                    hi[..., 1] - uv3[..., 1],
                ],
                -1,
            ),
        ],
        -1,
    )
    if bool((six[..., 2:] < -2e-06).any()):
        raise ValueError("Inconsistent extracted box extents")
    six[..., 2:] = six[..., 2:].clamp_min(0)
    yaw = canonical_native_yaw(dets[..., 7:31], six, cam, original_width, flipped)
    pixels = original_pixels(torch.stack([lo, hi], -2), cam)
    bbox = torch.cat([pixels.amin(-2), pixels.amax(-2)], -1)
    xyz = unproject(uv3, dets[..., 6], cam)
    dims = dets[..., 31:34]
    bottom = xyz.clone()
    bottom[..., 1] += dims[..., 0] / 2
    u_mid = (bbox[..., 0] + bbox[..., 2]) / 2
    alpha = yaw - torch.atan2(u_mid - cam.P[:, None, 0, 2], cam.P[:, None, 0, 0])
    alpha = torch.atan2(alpha.sin(), alpha.cos())
    score = dets[..., 1] * dets[..., -1]
    if not bool(torch.isfinite(score).all()):
        raise FloatingPointError("Nonfinite final detection score")
    candidate = dets[..., 1] >= float(threshold)
    physical = (dims > 0).all(-1) & (xyz[..., 2] > 0) & (wh > 0).all(-1)
    rows = torch.cat(
        [cls[..., None].to(dets), alpha[..., None], bbox, dims, bottom, yaw[..., None], score[..., None]],
        -1,
    )
    if not bool(torch.isfinite(rows).all()):
        raise FloatingPointError("Nonfinite camera-decoded row")
    output = {
        int(sid): rows[b, candidate[b] & physical[b]].cpu().tolist() for b, sid in enumerate(image_ids)
    }
    return output


def prediction_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, required=True, help="KITTI object detection root")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Process only the first N images for a quick check")
    return parser


@torch.inference_mode()
def predict(args, split):
    ids = split_ids(split)
    if args.limit is not None:
        if not 1 <= args.limit <= len(ids):
            raise ValueError(f"Expected --limit in [1, {len(ids)}]")
        ids = ids[: args.limit]
    device = torch.device(args.device)
    net, _ = build_model(device, args.weights)
    net.eval()
    loader = DataLoader(Images(args.data, split, ids), batch_size=args.batch_size, shuffle=False)
    for i, (batch_ids, x, P, A, sizes) in enumerate(loader):
        x, P, A, sizes = [v.to(device) for v in (x, P, A, sizes)]
        camera = CameraBatch(P, A, x.new_ones(len(x)))
        out = net(x, P, None, sizes)
        detections = native_topk_detections(out, 50)
        flipped = torch.zeros(len(x), dtype=torch.bool, device=device)
        result = decode_camera_detections(
            detections, camera, sizes[:, 0], flipped, batch_ids.tolist(), 0.2
        )
        yield from result.items()
        if (i + 1) % 100 == 0 or i + 1 == len(loader):
            print(f"{split} {min(len(ids), (i + 1) * args.batch_size)}/{len(ids)}", flush=True)


def kitti_text(rows):
    lines = []
    for cls, *values in rows:
        fields = " ".join(f"{v:.6f}" for v in values)
        lines.append(f"{CLASSES[int(cls)]} -1 -1 {fields}\n")
    return "".join(lines)


def main():
    parser = prediction_args(__doc__)
    parser.add_argument("--output", type=Path, default=Path("test.zip"), help="ZIP of KITTI text files")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error(f"{args.output} exists. Use a new --output path.")
    with TemporaryDirectory(dir=args.output.parent) as folder:
        tmp = Path(folder) / "detections.zip"
        with zipfile.ZipFile(tmp, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for sid, rows in predict(args, "test"):
                archive.writestr(f"{sid:06d}.txt", kitti_text(rows))
        tmp.replace(args.output)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
