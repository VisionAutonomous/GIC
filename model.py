"""GIC for monocular 3D detection on KITTI.

build_model() constructs the detector and its training criterion.
gic_loss() supervises the final regular depth residuals during training.
The inference graph uses only the detector. See LICENSE for attribution.
"""

from __future__ import annotations

import copy
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torchvision
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.init import constant_, normal_, xavier_uniform_
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops.boxes import box_area

CLASSES = ("Pedestrian", "Car", "Cyclist")
CONFIG = {
    "num_classes": 3,
    "return_intermediate_dec": True,
    "backbone": "resnet50",
    "train_backbone": True,
    "num_feature_levels": 4,
    "dilation": False,
    "masks": False,
    "num_depth_bins": 80,
    "depth_min": 1e-3,
    "depth_max": 60.0,
    "with_box_refine": True,
    "init_box": False,
    "enc_layers": 3,
    "dec_layers": 3,
    "hidden_dim": 256,
    "dim_feedforward": 256,
    "dropout": 0.1,
    "nheads": 8,
    "num_queries": 50,
    "group_num": 11,
    "enc_n_points": 4,
    "dec_n_points": 4,
    "dn": {
        "enabled": True,
        "dn_number": 7,
        "dn_box_noise_scale": 0.4,
        "dn_label_noise_ratio": 0.5,
        "depth_noise_scale": 0.8,
    },
    "aux_loss": True,
    "cls_loss_coef": 2,
    "focal_alpha": 0.25,
    "bbox_loss_coef": 5,
    "giou_loss_coef": 2,
    "3dcenter_loss_coef": 10,
    "dim_loss_coef": 1,
    "angle_loss_coef": 1,
    "depth_loss_coef": 1,
    "depth_map_loss_coef": 1,
    "region_loss_coef": 1,
    "set_cost_class": 2,
    "set_cost_bbox": 5,
    "set_cost_giou": 2,
    "set_cost_3dcenter": 10,
}


def build_model(device="cpu", weights=None):
    """Return the GIC detector and criterion, optionally restoring detector weights."""
    model, criterion = _build(CONFIG)
    if weights is not None:
        restore(model, weights)
    return model.to(device), criterion.to(device)


def restore(model, path, criterion=None):
    """Load a state dict or a full training checkpoint. Return denoising statistics."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    state = saved.get("state", saved)
    model.load_state_dict(state.get("native", state.get("model", state)), strict=True)
    if criterion is not None and "criterion" in state:
        criterion.load_state_dict(state["criterion"], strict=True)
    device = next(model.parameters()).device
    return [v.to(device) if v is not None else None for v in saved.get("ema", [None] * 4)]


# Camera geometry. A maps original KITTI pixels to the augmented network input.


@dataclass(frozen=True)
class CameraBatch:
    P: Tensor
    A: Tensor
    depth_scale: Tensor
    input_hw: tuple[int, int] = (384, 1280)

    def validate(self, batch):
        if (
            self.P.shape != (batch, 3, 4)
            or self.A.shape != (batch, 3, 3)
            or self.depth_scale.shape != (batch,)
        ):
            raise ValueError("Invalid camera batch dimensions")
        if not all(torch.isfinite(t).all() for t in (self.P, self.A, self.depth_scale)):
            raise ValueError("Nonfinite camera data")
        if not (self.depth_scale > 0).all():
            raise ValueError("Invalid depth scale")

    def projection_matrix(self):
        # KITTI's rectified projection divides by camera Z.
        proj = self.P.clone()
        proj[:, 2, :] = proj.new_tensor([0.0, 0.0, 1.0, 0.0])
        return proj


def validate_native_camera(camera, original_width, flipped):
    B = camera.P.shape[0]
    camera.validate(B)
    forbidden = torch.stack(
        [
            camera.P[:, 0, 1],
            camera.P[:, 1, 0],
            camera.P[:, 2, 0],
            camera.P[:, 2, 1],
            camera.A[:, 0, 1],
            camera.A[:, 1, 0],
            camera.A[:, 2, 0],
            camera.A[:, 2, 1],
        ],
        -1,
    )
    if not bool(
        (forbidden.abs() < 1e-06).all()
        and ((camera.P[:, 2, 2] - 1).abs() < 1e-06).all()
        and ((camera.A[:, 2, 2] - 1).abs() < 1e-06).all()
    ):
        raise ValueError("Native yaw requires rectified P and axis-aligned affine A")
    if not bool(
        (camera.P[:, 0, 0] > 0).all() and (camera.P[:, 1, 1] > 0).all() and (camera.A[:, 1, 1] > 0).all()
    ):
        raise ValueError(
            "Native focal lengths and vertical scale must be positive; vertical flips are unsupported"
        )
    if not isinstance(original_width, Tensor) or original_width.shape != (B,):
        raise ValueError("Need original_width tensor with shape B")
    if original_width.dtype != camera.P.dtype or original_width.device != camera.P.device:
        raise ValueError("original_width must match camera dtype/device")
    if not bool(torch.isfinite(original_width).all() and (original_width > 0).all()):
        raise ValueError("Invalid original width")
    if not isinstance(flipped, Tensor) or flipped.shape != (B,) or flipped.dtype != torch.bool:
        raise ValueError("Need Boolean flipped tensor with shape B")
    if flipped.device != camera.P.device:
        raise ValueError("flipped must be on camera device")
    if not torch.equal(camera.A[:, 0, 0] < 0, flipped):
        raise ValueError("Flip metadata disagrees with image affine transform")


def original_pixels(uv_norm: Tensor, cam: CameraBatch):
    B = uv_norm.shape[0]
    cam.validate(B)
    if uv_norm.shape[-1] != 2 or uv_norm.dtype != cam.P.dtype or uv_norm.device != cam.P.device:
        raise ValueError("Invalid pixel coordinates or camera dtype/device")
    if not bool(torch.isfinite(uv_norm).all()):
        raise ValueError("Nonfinite pixel coordinates")
    uv = uv_norm.reshape(B, -1, 2) * uv_norm.new_tensor([cam.input_hw[1], cam.input_hw[0]])
    row = cam.A[:, 2, :]
    if bool((row - cam.A.new_tensor([0.0, 0.0, 1.0])).abs().le(1e-12).all()):
        rhs = uv - cam.A[:, None, :2, 2]
        xy = torch.linalg.solve(cam.A[:, :2, :2], rhs.transpose(1, 2)).transpose(1, 2)
    else:
        aug = torch.cat([uv, torch.ones_like(uv[..., :1])], -1)
        raw = torch.linalg.solve(cam.A, aug.transpose(1, 2)).transpose(1, 2)
        if not bool((raw[..., 2].abs() > 1e-08).all()):
            raise ValueError("Invalid inverse image transform")
        xy = raw[..., :2] / raw[..., 2:3]
    return xy.reshape(*uv_norm.shape)


def unproject(uv_norm: Tensor, z_native: Tensor, cam: CameraBatch):
    B = uv_norm.shape[0]
    cam.validate(B)
    if (
        uv_norm.dtype != cam.P.dtype
        or z_native.dtype != cam.P.dtype
        or uv_norm.device != cam.P.device
        or (z_native.device != cam.P.device)
    ):
        raise ValueError("Unprojection inputs and camera dtype/device differ")
    if not bool(torch.isfinite(uv_norm).all() and torch.isfinite(z_native).all()):
        raise ValueError("Nonfinite unprojection input")
    if uv_norm.shape[:-1] != z_native.shape or uv_norm.shape[-1] != 2:
        raise ValueError("uv / depth shape mismatch")
    uv = original_pixels(uv_norm, cam).reshape(B, -1, 2)
    Z = z_native.reshape(B, -1) / cam.depth_scale[:, None]
    P = cam.projection_matrix()[:, None]
    left = P[..., :2, :2] - uv[..., None] * P[..., 2:3, :2]
    rhs = (uv * P[..., 2, 2:3] - P[..., :2, 2]) * Z[..., None] + uv * P[..., 2, 3:4] - P[..., :2, 3]
    if not bool((torch.linalg.det(left).abs() > 1e-08).all()):
        raise ValueError("Singular unprojection at this pixel")
    XY = torch.linalg.solve(left, rhs[..., None]).squeeze(-1)
    return torch.cat([XY, Z[..., None]], -1).reshape(*uv_norm.shape[:-1], 3)


def canonical_native_yaw(pred_angle, boxes, cam: CameraBatch, original_width, flipped):
    if not isinstance(boxes, torch.Tensor) or boxes.ndim != 3 or boxes.shape[-1] != 6:
        raise ValueError("Native boxes must have shape B,Q,6")
    B, Q, _ = boxes.shape
    validate_native_camera(cam, original_width, flipped)
    if not isinstance(pred_angle, torch.Tensor) or pred_angle.shape != (B, Q, 24):
        raise ValueError("Need pred_angle with shape B,Q,24")
    for name, value in (("pred_angle", pred_angle), ("pred_boxes", boxes)):
        if value.dtype != cam.P.dtype or value.device != cam.P.device:
            raise ValueError(f"{name} must match camera dtype/device")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"Nonfinite {name}, including unselected heading bins")
    if not bool((boxes[..., 2:] >= 0).all()):
        raise ValueError("Native pred_boxes l/r/t/b extents must be nonnegative")
    rect_center = boxes[..., :2] + 0.5 * (boxes[..., [3, 5]] - boxes[..., [2, 4]])
    u = original_pixels(rect_center, cam)[..., 0]
    after_flip = torch.where(flipped[:, None], original_width[:, None] - u, u)
    bins = pred_angle[..., :12].argmax(-1)
    alpha = bins * (2 * math.pi / 12) + pred_angle[..., 12:].gather(-1, bins[..., None]).squeeze(-1)
    yaw_aug = alpha + torch.atan2(after_flip - cam.P[:, None, 0, 2], cam.P[:, None, 0, 0])
    yaw = torch.where(flipped[:, None], math.pi - yaw_aug, yaw_aug)
    return torch.atan2(yaw.sin(), yaw.cos())


# GIC supervision for the Car class. All candidate geometry is detached.


@dataclass(frozen=True)
class GICSettings:
    aux_classes: tuple[int, ...] = (1,)
    min_iou2d: float = 0.5
    margin: float = 0.02
    huber_beta: float = 0.25
    bound_steps: float = 4.0
    grid_points: int = 33
    refine_steps: int = 10
    target_chunk: int = 128


def aligned_iou2d(a, b):
    if a.shape != b.shape or a.shape[-1] != 4:
        raise ValueError("Expected paired xyxy boxes")
    inter = (
        (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2]))
        .clamp_min(0)
        .prod(-1)
    )
    aa = (a[..., 2:] - a[..., :2]).clamp_min(0).prod(-1)
    bb = (b[..., 2:] - b[..., :2]).clamp_min(0).prod(-1)
    return inter / (aa + bb - inter).clamp_min(1e-12)


def gic_loss(
    outputs,
    targets,
    cam,
    widths,
    flipped,
    error_output,
    matcher,
    settings=GICSettings(),
    *,
    regular_queries=50,
):
    """Match only the first regular group and train the residual of feasible boxes."""
    depth = outputs["pred_depth"]
    if depth.ndim != 3 or depth.shape[-1] != 2 or depth.shape[1] < regular_queries:
        raise ValueError("Invalid regular native depth tensor")
    if error_output.shape != depth.shape:
        raise ValueError("Native error-head alignment differs")
    zero = error_output[..., 0].sum() * 0.0
    stats = dict(eligible=0, rescuable=0)
    if len(targets) != depth.shape[0]:
        raise ValueError("Batch/target mismatch")
    with torch.no_grad():
        view = {k: outputs[k][:, :regular_queries].detach() for k in ("pred_logits", "pred_boxes")}
        if not all(bool(torch.isfinite(v).all()) for v in view.values()):
            raise FloatingPointError("Nonfinite input to native matcher")
        indices = matcher(view, targets, group_num=1)
        if len(indices) != len(targets):
            raise ValueError("Matcher returned wrong batch length")
        batches = []
        queries = []
        gt = []
        gd = []
        gy = []
        labels = []
        gt2 = []
        for b, (qi, ti) in enumerate(indices):
            qi = qi.to(device=depth.device, dtype=torch.long)
            ti = ti.to(device=depth.device, dtype=torch.long)
            if qi.ndim != 1 or ti.shape != qi.shape or len(qi.unique()) != len(qi):
                raise ValueError("Invalid or duplicate auxiliary query assignment")
            if bool(((qi < 0) | (qi >= regular_queries)).any()):
                raise ValueError("Auxiliary matching crossed into another group/DN")
            if bool(((ti < 0) | (ti >= len(targets[b]["labels"]))).any()):
                raise ValueError("Invalid target assignment")
            t = targets[b]
            take = torch.zeros_like(t["labels"][ti], dtype=torch.bool)
            for label in settings.aux_classes:
                take |= t["labels"][ti] == label
            qi, ti = qi[take], ti[take]
            if len(qi) == 0:
                continue
            batches.append(torch.full_like(qi, b))
            queries.append(qi)
            for collection, key in (
                (gt, "center_camera"),
                (gd, "dimensions_camera"),
                (gy, "yaw_camera"),
                (labels, "labels"),
                (gt2, "boxes"),
            ):
                collection.append(t[key][ti])
        if not queries:
            return zero, stats
        bi, qi = torch.cat(batches), torch.cat(queries)
        gt, gd, gy, labels, gt2 = [torch.cat(x) for x in (gt, gd, gy, labels, gt2)]
        boxes = outputs["pred_boxes"][:, :regular_queries].detach()
        centers = unproject(boxes[..., :2], depth[:, :regular_queries, 0].detach(), cam)
        # Derivative with respect to camera depth, including Y and the P2 translation.
        zero_z = torch.zeros_like(depth[:, :regular_queries, 0])
        origin = unproject(boxes[..., :2], zero_z, cam)
        unit = unproject(boxes[..., :2], cam.depth_scale[:, None].expand_as(zero_z), cam)
        rays = unit - origin
        yaw = canonical_native_yaw(
            outputs["pred_angle"][:, :regular_queries].detach(), boxes, cam, widths, flipped
        )
        c, d, y, r = centers[bi, qi], outputs["pred_3d_dim"][bi, qi].detach(), yaw[bi, qi], rays[bi, qi]
        lo = boxes[bi, qi, :2] - boxes[bi, qi][:, [2, 4]]
        hi = boxes[bi, qi, :2] + boxes[bi, qi][:, [3, 5]]
        gtxyxy = torch.cat((gt2[:, :2] - gt2[:, 2:] / 2, gt2[:, :2] + gt2[:, 2:] / 2), -1)
        overlap = aligned_iou2d(torch.cat((lo, hi), -1), gtxyxy)
        physical = (
            (d > 0).all(-1) & (c[:, 2] > 0.5) & torch.isfinite(d).all(-1) & torch.isfinite(c).all(-1)
        )
        if not bool(
            torch.isfinite(gt).all()
            and torch.isfinite(gd).all()
            and torch.isfinite(gy).all()
            and (gd > 0).all()
        ):
            raise ValueError("Invalid canonical TRAIN ground truth")
        eligible = physical & (overlap >= settings.min_iou2d)
        if not bool(eligible.any()):
            return zero, stats
        bi, qi = bi[eligible], qi[eligible]
        c, d, y, r, gt, gd, gy, labels = [x[eligible] for x in (c, d, y, r, gt, gd, gy, labels)]
        tau = torch.where(labels == 1, c.new_tensor(0.7), c.new_tensor(0.5))
        target = build_targets(
            c,
            d,
            y,
            gt,
            gd,
            gy,
            r,
            tau,
            margin=settings.margin,
            bound_steps=settings.bound_steps,
            grid_points=settings.grid_points,
            refine_steps=settings.refine_steps,
            chunk=settings.target_chunk,
        )
    # Route the auxiliary gradient through the depth residual alone.
    e = error_output[bi, qi, 0]
    z = (depth[bi, qi, 0].detach() + (e - e.detach())) / cam.depth_scale[bi]
    anchor = z.detach()
    error = (z - (anchor + target.shift_z)) / target.scale_z
    per = F.smooth_l1_loss(error, torch.zeros_like(error), beta=settings.huber_beta, reduction="none")
    per = per * target.rescuable.to(per)
    # All eligible matches contribute to the denominator.
    loss = per.sum() / len(per)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("Nonfinite GIC loss")
    stats.update(eligible=len(per), rescuable=int(target.rescuable.sum()))
    return loss, stats


# Search along each camera ray for the nearest sampled feasible depth correction.


@dataclass
class CorridorTargets:
    shift_z: torch.Tensor
    scale_z: torch.Tensor
    iou_before: torch.Tensor
    iou_target: torch.Tensor
    native_good: torch.Tensor
    rescuable: torch.Tensor
    no_feasible_sample: torch.Tensor
    at_search_boundary: torch.Tensor


def _validate(c, d, y, g, gd, gy, ray, tau):
    n = c.shape[0] if c.ndim == 2 else -1
    for key, value, shape in [
        ("center", c, (n, 3)),
        ("dimensions", d, (n, 3)),
        ("yaw", y, (n,)),
        ("GT center", g, (n, 3)),
        ("GT dimensions", gd, (n, 3)),
        ("GT yaw", gy, (n,)),
        ("depth ray", ray, (n, 3)),
        ("IoU threshold", tau, (n,)),
    ]:
        if value.shape != shape or value.dtype != c.dtype or value.device != c.device:
            raise ValueError(f"Invalid {key} shape/dtype/device")
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError("Nonfinite " + key)
    if c.dtype not in (torch.float32, torch.float64):
        raise TypeError("Use FP32 or FP64 geometry")
    if not bool((d > 0).all() and (gd > 0).all()):
        raise ValueError("Dimensions must be positive; never repair them silently")
    if not bool(((tau > 0) & (tau < 1)).all()):
        raise ValueError("IoU thresholds must be (0,1)")
    if not bool(torch.allclose(ray[:, 2], torch.ones_like(ray[:, 2]), atol=1e-5, rtol=0)):
        raise ValueError("Ray is derivative d(center)/d(original camera Z), not unit XZ vector")


@torch.no_grad()
def translation_tolerance(ray, dimensions, yaw, tau):
    """Find the equal-shape translation tolerance by bisection."""
    co, si = yaw.cos(), yaw.sin()
    local = torch.stack((co * ray[:, 0] - si * ray[:, 2], ray[:, 1], si * ray[:, 0] + co * ray[:, 2]), -1)
    speed = local.abs() / dimensions[:, [2, 0, 1]]
    hi = 1 / speed.amax(-1).clamp_min(1e-12)
    lo = torch.zeros_like(hi)
    required = 2 * tau / (1 + tau)
    for _ in range(32):
        mid = (lo + hi) / 2
        fraction = (1 - mid[:, None] * speed).clamp_min(0).prod(-1)
        lo = torch.where(fraction >= required, mid, lo)
        hi = torch.where(fraction >= required, hi, mid)
    return ((lo + hi) / 2).clamp_min(0.02)


@torch.no_grad()
def _search(c, d, y, g, gd, gy, ray, tau, *, margin, bound_steps, grid_points, refine_steps):
    scale = translation_tolerance(ray, gd, gy, tau)
    before = aligned_iou3d(c, d, y, g, gd, gy)
    good = before >= tau
    ticks = torch.linspace(-bound_steps, bound_steps, grid_points, device=c.device, dtype=c.dtype)
    shifts = scale[:, None] * ticks
    # Add center projection to reduce the chance of missing a narrow feasible band.
    projected = ((g - c) * ray).sum(-1) / ray.square().sum(-1)
    projected = projected.maximum(-bound_steps * scale).minimum(bound_steps * scale)
    shifts = torch.cat((shifts, projected[:, None]), -1)
    boxes = c[:, None, :] + shifts[..., None] * ray[:, None, :]
    values = aligned_iou3d(boxes, d[:, None, :], y[:, None], g[:, None, :], gd[:, None, :], gy[:, None])
    feasible = (values >= tau[:, None] + margin) & (boxes[..., 2] > 0.5)
    costs = torch.where(feasible, shifts.abs(), torch.full_like(shifts, float("inf")))
    index = costs.argmin(-1)
    available = feasible.any(-1)
    active = (~good) & available
    selected = shifts.gather(-1, index[:, None]).squeeze(-1)
    selected = torch.where(active, selected, torch.zeros_like(selected))
    # Refine the interval between zero shift and the verified feasible endpoint.
    bad = torch.zeros_like(selected)
    best = selected.clone()
    for _ in range(refine_steps):
        mid = (bad + best) / 2
        box = c + mid[:, None] * ray
        iou = aligned_iou3d(box, d, y, g, gd, gy)
        passes = (iou >= tau + margin) & (box[:, 2] > 0.5)
        best = torch.where(active & passes, mid, best)
        bad = torch.where(active & ~passes, mid, bad)
    after = aligned_iou3d(c + best[:, None] * ray, d, y, g, gd, gy)
    if bool((active & (after + 1e-6 < tau + margin)).any()):
        raise RuntimeError("Geometry target lost its verified feasible endpoint")
    if bool((good & (best != 0)).any()):
        raise RuntimeError("Good native box was assigned a nonzero target")
    return CorridorTargets(
        best,
        scale,
        before,
        after,
        good,
        active,
        (~good) & (~available),
        active & (best.abs() >= 0.98 * bound_steps * scale),
    )


@torch.no_grad()
def build_targets(
    c,
    d,
    y,
    g,
    gd,
    gy,
    ray,
    tau,
    *,
    margin=0.02,
    bound_steps=4.0,
    grid_points=33,
    refine_steps=10,
    chunk=128,
):
    _validate(c, d, y, g, gd, gy, ray, tau)
    if (
        not 0 <= margin < 0.1
        or not 0 < bound_steps <= 8
        or type(grid_points) is not int
        or grid_points < 5
        or grid_points % 2 != 1
    ):
        raise ValueError("Invalid search parameters")
    if (
        type(refine_steps) is not int
        or not 1 <= refine_steps <= 24
        or type(chunk) is not int
        or chunk < 1
    ):
        raise ValueError("Invalid refinement/chunk settings")
    if len(c) == 0:
        e = c.new_empty(0)
        b = torch.empty(0, dtype=torch.bool, device=c.device)
        return CorridorTargets(e, e.clone(), e.clone(), e.clone(), b, b.clone(), b.clone(), b.clone())
    parts = []
    for start in range(0, len(c), chunk):
        s = slice(start, start + chunk)
        parts.append(
            _search(
                c[s],
                d[s],
                y[s],
                g[s],
                gd[s],
                gy[s],
                ray[s],
                tau[s],
                margin=margin,
                bound_steps=bound_steps,
                grid_points=grid_points,
                refine_steps=refine_steps,
            )
        )
    return CorridorTargets(
        **{k: torch.cat([getattr(p, k) for p in parts]) for k in CorridorTargets.__dataclass_fields__}
    )


# Aligned 3D IoU from the intersection polygon and vertical overlap.


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _corners(center, dims, yaw):
    signs = center.new_tensor([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])
    p = signs * dims[..., None, [2, 1]] / 2
    co, si = yaw.cos()[..., None], yaw.sin()[..., None]
    return (
        torch.stack((co * p[..., 0] + si * p[..., 1], -si * p[..., 0] + co * p[..., 1]), -1)
        + center[..., None, :]
    )


def _inside(points, center, dims, yaw):
    p = points - center[..., None, :]
    co, si = yaw.cos()[..., None], yaw.sin()[..., None]
    local = torch.stack((co * p[..., 0] - si * p[..., 1], si * p[..., 0] + co * p[..., 1]), -1)
    return (local.abs() <= dims[..., None, [2, 1]] / 2 + 1e-6).all(-1)


@torch.no_grad()
def aligned_iou3d(center_a, hwl_a, yaw_a, center_b, hwl_b, yaw_b):
    """Broadcast paired boxes, returning IoU with their broadcast batch shape.

    Reject nonfinite/nonpositive input. Callers filter invalid predictions FIRST;
    dimensions are never repaired to create a misleading quality target.
    """
    values = (center_a, hwl_a, yaw_a, center_b, hwl_b, yaw_b)
    if any(not isinstance(v, torch.Tensor) for v in values):
        raise TypeError("IoU inputs must be tensors")
    if any(v.dtype != center_a.dtype or v.device != center_a.device for v in values):
        raise ValueError("IoU inputs must share floating dtype/device")
    if center_a.dtype not in (torch.float32, torch.float64):
        raise ValueError("IoU target calculation requires FP32 or FP64")
    if any(v.shape[-1:] != (3,) for v in (center_a, hwl_a, center_b, hwl_b)):
        raise ValueError("Centers/dimensions must end in 3")
    if not all(bool(torch.isfinite(v).all()) for v in values):
        raise ValueError("Nonfinite box")
    if not bool((hwl_a > 0).all() and (hwl_b > 0).all()):
        raise ValueError("Nonpositive box dimension")
    shape = torch.broadcast_shapes(
        center_a.shape[:-1],
        hwl_a.shape[:-1],
        yaw_a.shape,
        center_b.shape[:-1],
        hwl_b.shape[:-1],
        yaw_b.shape,
    )
    ca, da, cb, db = [v.expand(*shape, 3) for v in (center_a, hwl_a, center_b, hwl_b)]
    ya, yb = yaw_a.expand(shape), yaw_b.expand(shape)
    origin = ca[..., [0, 2]]
    zero = torch.zeros_like(origin)
    diff = cb[..., [0, 2]] - origin
    a, b = _corners(zero, da, ya), _corners(diff, db, yb)
    va, vb = _inside(a, diff, db, yb), _inside(b, zero, da, ya)
    p, q = a[..., :, None, :], b[..., None, :, :]
    r = (a.roll(-1, -2) - a)[..., :, None, :]
    s = (b.roll(-1, -2) - b)[..., None, :, :]
    den = _cross(r, s)
    not_parallel = den.abs() > 1e-8
    safe = torch.where(not_parallel, den, torch.ones_like(den))
    t, u = _cross(q - p, s) / safe, _cross(q - p, r) / safe
    vi = not_parallel & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    pts = torch.cat((a, b, (p + t[..., None] * r).flatten(-3, -2)), -2)
    valid = torch.cat((va, vb, vi.flatten(-2, -1)), -1)
    pts = torch.where(valid[..., None], pts, torch.zeros_like(pts))
    count = valid.sum(-1)
    mid = pts.sum(-2) / count.clamp_min(1)[..., None]
    relative = pts - mid[..., None, :]
    angle = torch.atan2(relative[..., 1], relative[..., 0])
    angle = angle.masked_fill(~valid, 10.0)
    order = angle.argsort(dim=-1, stable=True)
    ordered = pts.gather(-2, order[..., None].expand(*shape, 24, 2))
    ix = torch.arange(24, device=ca.device).expand(*shape, 24)
    nxt = (ix + 1).remainder(count.clamp_min(1)[..., None])
    following = ordered.gather(-2, nxt[..., None].expand(*shape, 24, 2))
    area = (_cross(ordered, following) * (ix < count[..., None])).sum(-1).abs() / 2
    area = torch.where(count >= 3, area, torch.zeros_like(area))
    area = area.clamp_min(0).minimum((da[..., 1] * da[..., 2]).minimum(db[..., 1] * db[..., 2]))
    lo = torch.maximum(ca[..., 1] - da[..., 0] / 2, cb[..., 1] - db[..., 0] / 2)
    hi = torch.minimum(ca[..., 1] + da[..., 0] / 2, cb[..., 1] + db[..., 0] / 2)
    inter = area * (hi - lo).clamp_min(0)
    union = da.prod(-1) + db.prod(-1) - inter
    return (inter / union.clamp_min(1e-12)).clamp(0, 1)


# ResNet-50 backbone and position encoding. Adapted from MonoDLGD and DETR.


class NestedTensor:
    def __init__(self, tensors, mask: Tensor | None):
        self.tensors = tensors
        self.mask = mask

    def to(self, device):
        cast_tensor = self.tensors.to(device)
        mask = self.mask
        if mask is not None:
            assert mask is not None
            cast_mask = mask.to(device)
        else:
            cast_mask = None
        return NestedTensor(cast_tensor, cast_mask)

    def decompose(self):
        return (self.tensors, self.mask)

    def __repr__(self):
        return str(self.tensors)


def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


@torch.no_grad()
def accuracy(output, target, topk=(1,)):
    if target.numel() == 0:
        return [torch.zeros([], device=output.device)]
    maxk = max(topk)
    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def inverse_sigmoid(x, eps=1e-05):
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


class PositionEmbeddingSine(nn.Module):
    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, tensor_list: NestedTensor):
        x = tensor_list.tensors
        mask = tensor_list.mask
        assert mask is not None
        not_mask = ~mask
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-06
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)
        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos


class FrozenBatchNorm2d(torch.nn.Module):
    def __init__(self, n, eps=1e-05):
        super().__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))
        self.eps = eps

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        num_batches_tracked_key = prefix + "num_batches_tracked"
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, x):
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        eps = self.eps
        scale = w * (rv + eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias


class BackboneBase(nn.Module):
    def __init__(self, backbone: nn.Module, train_backbone: bool, return_interm_layers: bool):
        super().__init__()
        for name, parameter in backbone.named_parameters():
            if not train_backbone or (
                "layer2" not in name and "layer3" not in name and ("layer4" not in name)
            ):
                parameter.requires_grad_(False)
        if return_interm_layers:
            return_layers = {"layer2": "0", "layer3": "1", "layer4": "2"}
            self.strides = [8, 16, 32]
            self.num_channels = [512, 1024, 2048]
        else:
            return_layers = {"layer4": "0"}
            self.strides = [32]
            self.num_channels = [2048]
        self.body = IntermediateLayerGetter(backbone, return_layers=return_layers)

    def forward(self, images):
        xs = self.body(images)
        out = {}
        for name, x in xs.items():
            m = torch.zeros(x.shape[0], x.shape[2], x.shape[3]).to(torch.bool).to(x.device)
            out[name] = NestedTensor(x, m)
        return out


class Backbone(BackboneBase):
    def __init__(self, name: str, train_backbone: bool, return_interm_layers: bool, dilation: bool):
        norm_layer = FrozenBatchNorm2d
        backbone = getattr(torchvision.models, name)(
            replace_stride_with_dilation=[False, False, dilation], weights=None, norm_layer=norm_layer
        )
        assert name not in ("resnet18", "resnet34"), "number of channels are hard coded"
        super().__init__(backbone, train_backbone, return_interm_layers)
        if dilation:
            self.strides[-1] = self.strides[-1] // 2


class Joiner(nn.Sequential):
    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)
        self.strides = backbone.strides
        self.num_channels = backbone.num_channels

    def forward(self, images):
        xs = self[0](images)
        out: list[NestedTensor] = []
        pos = []
        for name, x in sorted(xs.items()):
            out.append(x)
        for x in out:
            pos.append(self[1](x).to(x.tensors.dtype))
        return (out, pos)


def build_backbone(cfg):
    position_embedding = PositionEmbeddingSine(cfg["hidden_dim"] // 2, normalize=True)
    return_interm_layers = cfg["masks"] or cfg["num_feature_levels"] > 1
    backbone = Backbone(cfg["backbone"], cfg["train_backbone"], return_interm_layers, cfg["dilation"])
    model = Joiner(backbone, position_embedding)
    return model


# Multi-scale deformable attention using differentiable PyTorch grid sampling.


def ms_deform_attn_core_pytorch(value, value_spatial_shapes, sampling_locations, attention_weights):
    N, _, heads, dim = value.shape
    _, queries, _, levels, points, _ = sampling_locations.shape
    shapes = [(int(h), int(w)) for h, w in value_spatial_shapes.detach().cpu().tolist()]
    pieces = value.split([h * w for h, w in shapes], dim=1)
    grids = 2 * sampling_locations - 1
    sampled = []
    for level, (h, w) in enumerate(shapes):
        v = pieces[level].flatten(2).transpose(1, 2).reshape(N * heads, dim, h, w)
        grid = grids[:, :, :, level].transpose(1, 2).flatten(0, 1)
        sampled.append(F.grid_sample(v, grid, mode="bilinear", padding_mode="zeros", align_corners=False))
    weights = attention_weights.transpose(1, 2).reshape(N * heads, 1, queries, levels * points)
    result = (torch.stack(sampled, -2).flatten(-2) * weights).sum(-1).reshape(N, heads * dim, queries)
    return result.transpose(1, 2).contiguous()


def _is_power_of_2(n):
    if not isinstance(n, int) or n < 0:
        raise ValueError(f"invalid input for _is_power_of_2: {n} (type: {type(n)})")
    return n & n - 1 == 0 and n != 0


class MSDeformAttn(nn.Module):
    def __init__(self, d_model=256, n_levels=4, n_heads=8, n_points=4, conditional=False):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model must be divisible by n_heads, but got {d_model} and {n_heads}")
        _d_per_head = d_model // n_heads
        if not _is_power_of_2(_d_per_head):
            warnings.warn(
                "You'd better set d_model in MSDeformAttn to make the dimension of each attention head a power of 2 which is more efficient in our CUDA implementation."
            )
        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points
        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_points)
        self.conditional = conditional
        if conditional:
            self.value_proj = nn.Linear(d_model // 2, d_model // 2)
            self.output_proj = nn.Linear(d_model // 2, d_model // 2)
        else:
            self.value_proj = nn.Linear(d_model, d_model)
            self.output_proj = nn.Linear(d_model, d_model)
        self._reset_parameters()

    def _reset_parameters(self):
        constant_(self.sampling_offsets.weight.data, 0.0)
        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (2.0 * math.pi / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (
            (grid_init / grid_init.abs().max(-1, keepdim=True)[0])
            .view(self.n_heads, 1, 1, 2)
            .repeat(1, self.n_levels, self.n_points, 1)
        )
        for i in range(self.n_points):
            grid_init[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))
        constant_(self.attention_weights.weight.data, 0.0)
        constant_(self.attention_weights.bias.data, 0.0)
        xavier_uniform_(self.value_proj.weight.data)
        constant_(self.value_proj.bias.data, 0.0)
        xavier_uniform_(self.output_proj.weight.data)
        constant_(self.output_proj.bias.data, 0.0)

    def forward(
        self,
        query,
        reference_points,
        input_flatten,
        input_spatial_shapes,
        input_level_start_index,
        input_padding_mask=None,
    ):
        N, Len_q, _ = query.shape
        N, Len_in, _ = input_flatten.shape
        assert (input_spatial_shapes[:, 0] * input_spatial_shapes[:, 1]).sum() == Len_in
        value = self.value_proj(input_flatten)
        if input_padding_mask is not None:
            value = value.masked_fill(input_padding_mask[..., None], float(0))
        if self.conditional:
            value = value.view(N, Len_in, self.n_heads, self.d_model // 2 // self.n_heads)
        else:
            value = value.view(N, Len_in, self.n_heads, self.d_model // self.n_heads)
        sampling_offsets = self.sampling_offsets(query).view(
            N, Len_q, self.n_heads, self.n_levels, self.n_points, 2
        )
        attention_weights = self.attention_weights(query).view(
            N, Len_q, self.n_heads, self.n_levels * self.n_points
        )
        attention_weights = F.softmax(attention_weights, -1).view(
            N, Len_q, self.n_heads, self.n_levels, self.n_points
        )
        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.stack(
                [input_spatial_shapes[..., 1], input_spatial_shapes[..., 0]], -1
            )
            sampling_locations = (
                reference_points[:, :, None, :, None, :]
                + sampling_offsets / offset_normalizer[None, None, None, :, None, :]
            )
        elif reference_points.shape[-1] == 6:
            sampling_locations = (
                reference_points[:, :, None, :, None, :2]
                + sampling_offsets
                / self.n_points
                * (
                    reference_points[:, :, None, :, None, 2::2]
                    + reference_points[:, :, None, :, None, 3::2]
                )
                * 0.5
            )
        else:
            raise ValueError(
                f"Last dim of reference_points must be 2 or 4, but get {reference_points.shape[-1]} instead."
            )
        output = ms_deform_attn_core_pytorch(
            value, input_spatial_shapes, sampling_locations, attention_weights
        )
        output = self.output_proj(output)
        return output


# Visual encoder and depth-aware decoders.


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList((nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class Det2DTransformer(nn.Module):
    def __init__(
        self,
        d_model=256,
        nhead=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dim_feedforward=1024,
        dropout=0.1,
        activation="relu",
        return_intermediate_dec=False,
        num_feature_levels=4,
        dec_n_points=4,
        enc_n_points=4,
        group_num=1,
    ):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.group_num = group_num
        encoder_layer = VisualEncoderLayer(
            d_model, dim_feedforward, dropout, activation, num_feature_levels, nhead, enc_n_points
        )
        self.encoder = VisualEncoder(encoder_layer, num_encoder_layers)
        decoder_layer = TransformerDecoderLayer(
            d_model,
            dim_feedforward,
            dropout,
            activation,
            num_feature_levels,
            nhead,
            dec_n_points,
            group_num=group_num,
        )
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, return_intermediate_dec)
        self.level_embed = nn.Parameter(torch.Tensor(num_feature_levels, d_model))
        self.reference_points = nn.Linear(d_model, 10)
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MSDeformAttn):
                m._reset_parameters()
        xavier_uniform_(self.reference_points.weight.data[:2], gain=1.0)
        constant_(self.reference_points.bias.data[:2], 0.0)
        normal_(self.level_embed)

    def get_valid_ratio(self, mask):
        _, H, W = mask.shape
        valid_H = torch.sum(~mask[:, :, 0], 1)
        valid_W = torch.sum(~mask[:, 0, :], 1)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
        return valid_ratio

    def forward(
        self,
        srcs,
        masks,
        pos_embeds,
        query_embed=None,
        attn_mask=None,
        noised_label=None,
        noised_bbox=None,
        noised_error=None,
    ):
        src_flatten = []
        mask_flatten = []
        lvl_pos_embed_flatten = []
        spatial_shapes = []
        for lvl, (src, mask, pos_embed) in enumerate(zip(srcs, masks, pos_embeds)):
            bs, c, h, w = src.shape
            spatial_shape = (h, w)
            spatial_shapes.append(spatial_shape)
            src = src.flatten(2).transpose(1, 2)
            pos_embed = pos_embed.flatten(2).transpose(1, 2)
            lvl_pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)
            mask = mask.flatten(1)
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            src_flatten.append(src)
            mask_flatten.append(mask)
        src_flatten = torch.cat(src_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        mask_flatten = torch.cat(mask_flatten, 1)
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=srcs[0].device)
        level_start_index = torch.cat(
            (spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1])
        )
        valid_ratios = torch.stack([self.get_valid_ratio(m) for m in masks], 1)
        memory = self.encoder(
            src_flatten,
            spatial_shapes,
            level_start_index,
            valid_ratios,
            lvl_pos_embed_flatten,
            mask_flatten,
        )
        bs, _, c = memory.shape
        query_embed, tgt = torch.split(query_embed, c, dim=1)
        query_embed = query_embed.unsqueeze(0).expand(bs, -1, -1)
        tgt = tgt.unsqueeze(0).expand(bs, -1, -1)
        reference_points = self.reference_points(query_embed).sigmoid()
        init_reference_out = reference_points
        hs, inter_references, init_reference_out, reference_points_cat = self.decoder(
            tgt,
            reference_points,
            memory,
            spatial_shapes,
            level_start_index,
            valid_ratios,
            query_embed,
            mask_flatten,
            bs=bs,
            attn_mask=attn_mask,
            noised_label=noised_label,
            noised_bbox=noised_bbox,
            noised_error=noised_error,
        )
        inter_references_out = inter_references
        reference_points = inter_references[-1]
        intermediate_output = {
            "hs": hs,
            "init_reference_out": init_reference_out,
            "inter_references_out": inter_references_out,
            "reference_points": reference_points,
            "memory": memory,
            "spatial_shapes": spatial_shapes,
            "level_start_index": level_start_index,
            "valid_ratios": valid_ratios,
            "mask_flatten": mask_flatten,
            "reference_points_cat": reference_points_cat,
        }
        return intermediate_output


class VisualEncoderLayer(nn.Module):
    def __init__(
        self, d_model=256, d_ffn=1024, dropout=0.1, activation="relu", n_levels=4, n_heads=8, n_points=4
    ):
        super().__init__()
        self.self_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation)
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, src):
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
        src = src + self.dropout3(src2)
        src = self.norm2(src)
        return src

    def forward(self, src, pos, reference_points, spatial_shapes, level_start_index, padding_mask=None):
        src2 = self.self_attn(
            self.with_pos_embed(src, pos),
            reference_points,
            src,
            spatial_shapes,
            level_start_index,
            padding_mask,
        )
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src = self.forward_ffn(src)
        return src


class VisualEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers

    @staticmethod
    def get_reference_points(spatial_shapes, valid_ratios, device):
        reference_points_list = []
        for lvl, (H_, W_) in enumerate(spatial_shapes):
            ref_y, ref_x = torch.meshgrid(
                torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
                torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device),
                indexing="ij",
            )
            ref_y = ref_y.reshape(-1)[None] / (valid_ratios[:, None, lvl, 1] * H_)
            ref_x = ref_x.reshape(-1)[None] / (valid_ratios[:, None, lvl, 0] * W_)
            ref = torch.stack((ref_x, ref_y), -1)
            reference_points_list.append(ref)
        reference_points = torch.cat(reference_points_list, 1)
        reference_points = reference_points[:, :, None] * valid_ratios[:, None]
        return reference_points

    def forward(self, src, spatial_shapes, level_start_index, valid_ratios, pos=None, padding_mask=None):
        output = src
        reference_points = self.get_reference_points(spatial_shapes, valid_ratios, device=src.device)
        for _, layer in enumerate(self.layers):
            output = layer(output, pos, reference_points, spatial_shapes, level_start_index, padding_mask)
        return output


class TransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model=256,
        d_ffn=1024,
        dropout=0.1,
        activation="relu",
        n_levels=4,
        n_heads=8,
        n_points=4,
        group_num=1,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.group_num = 11
        self.pos_embed_layer = MLP(10, d_model, d_model, 3)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward(
        self,
        idx,
        tgt,
        query_pos,
        reference_points,
        reference_points_cat,
        src,
        src_spatial_shapes,
        level_start_index,
        src_padding_mask,
        bs,
        self_attn_mask=None,
    ):
        if idx == 0:
            tgt = self.pos_embed_layer(reference_points_cat)
        elif query_pos is None:
            query_pos = self.pos_embed_layer(reference_points_cat)
        q = k = self.with_pos_embed(tgt, query_pos)
        q = q.transpose(0, 1)
        k = k.transpose(0, 1)
        v = tgt.transpose(0, 1)
        num_queries = q.shape[0]
        if self.training:
            num_noise = num_queries - self.group_num * 50
            num_queries = self.group_num * 50
            q_noise = q[:num_noise].repeat(1, self.group_num, 1)
            k_noise = k[:num_noise].repeat(1, self.group_num, 1)
            v_noise = v[:num_noise].repeat(1, self.group_num, 1)
            q = q[num_noise:]
            k = k[num_noise:]
            v = v[num_noise:]
            q = torch.cat(q.split(num_queries // self.group_num, dim=0), dim=1)
            k = torch.cat(k.split(num_queries // self.group_num, dim=0), dim=1)
            v = torch.cat(v.split(num_queries // self.group_num, dim=0), dim=1)
            q = torch.cat([q_noise, q], dim=0)
            k = torch.cat([k_noise, k], dim=0)
            v = torch.cat([v_noise, v], dim=0)
        tgt2 = self.self_attn(q, k, v, attn_mask=self_attn_mask)[0]
        if self.training:
            tgt3 = torch.cat(tgt2[num_noise:].split(bs, dim=1), dim=0).transpose(0, 1)
            tgt4 = torch.stack(tgt2[:num_noise].split(bs, dim=1)).mean(dim=0).transpose(0, 1)
            tgt2 = torch.cat((tgt4, tgt3), dim=1)
        else:
            tgt2 = tgt2.transpose(0, 1)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt2 = self.cross_attn(
            self.with_pos_embed(tgt, query_pos),
            reference_points,
            src,
            src_spatial_shapes,
            level_start_index,
            src_padding_mask,
        )
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt = self.forward_ffn(tgt)
        return tgt


class TransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.return_intermediate = return_intermediate
        self.bbox_embed = None
        self.dim_embed = None
        self.class_embed = None
        self.depth_embed = None
        self.angle_embed = None

    def forward(
        self,
        tgt,
        reference_points,
        src,
        src_spatial_shapes,
        src_level_start_index,
        src_valid_ratios,
        query_pos=None,
        src_padding_mask=None,
        bs=None,
        attn_mask=None,
        noised_label=None,
        noised_bbox=None,
        noised_error=None,
    ):
        if noised_label is not None:
            noised_gt_proposals = torch.cat((noised_bbox, noised_error, noised_label), dim=-1)
            reference_points_cat = torch.cat((noised_gt_proposals, reference_points), dim=1)
        else:
            reference_points_cat = reference_points
        reference_points = reference_points_cat[..., :2]
        init_reference_out = reference_points_cat[..., :2]
        output = None
        intermediate = []
        intermediate_reference_points = []
        bs = src.shape[0]
        for lid, layer in enumerate(self.layers):
            if reference_points.shape[-1] == 6:
                reference_points_input = (
                    reference_points[:, :, None]
                    * torch.cat([src_valid_ratios, src_valid_ratios, src_valid_ratios], -1)[:, None]
                )
            else:
                assert reference_points.shape[-1] == 2
                reference_points_input = reference_points[:, :, None] * src_valid_ratios[:, None]
            output = layer(
                lid,
                output,
                None,
                reference_points_input,
                reference_points_cat,
                src,
                src_spatial_shapes,
                src_level_start_index,
                src_padding_mask,
                bs,
                attn_mask,
            )
            if self.bbox_embed is not None:
                tmp = self.bbox_embed[lid](output)
                if reference_points.shape[-1] == 6:
                    new_reference_points = tmp + inverse_sigmoid(reference_points)
                    new_reference_points = new_reference_points.sigmoid()
                else:
                    assert reference_points.shape[-1] == 2
                    new_reference_points = tmp
                    new_reference_points[..., :2] = tmp[..., :2] + inverse_sigmoid(reference_points)
                    new_reference_points = new_reference_points.sigmoid()
                reference_points = new_reference_points.detach()
                reference_class = self.class_embed[lid](output).sigmoid().detach()
                reference_error = self.depth_embed[lid](output)[:, :, 0:1].sigmoid().detach()
                reference_points_cat = torch.cat(
                    (reference_points, reference_error, reference_class), dim=-1
                )
            if self.return_intermediate:
                intermediate.append(output)
                intermediate_reference_points.append(reference_points)
        if self.return_intermediate:
            return (
                torch.stack(intermediate),
                torch.stack(intermediate_reference_points),
                init_reference_out,
                reference_points_cat,
            )
        return (output, reference_points)


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}.")


def build_det2d_transformer(cfg):
    return Det2DTransformer(
        d_model=cfg["hidden_dim"],
        dropout=cfg["dropout"],
        activation="relu",
        nhead=cfg["nheads"],
        dim_feedforward=cfg["dim_feedforward"],
        num_encoder_layers=cfg["enc_layers"],
        num_decoder_layers=cfg["dec_layers"],
        return_intermediate_dec=cfg["return_intermediate_dec"],
        num_feature_levels=cfg["num_feature_levels"],
        dec_n_points=cfg["dec_n_points"],
        enc_n_points=cfg["enc_n_points"],
    )


class Det3DTransformer(nn.Module):
    def __init__(
        self,
        d_model=256,
        nhead=8,
        num_decoder_layers=6,
        dim_feedforward=1024,
        dropout=0.1,
        activation="relu",
        return_intermediate_dec=False,
        num_feature_levels=4,
        dec_n_points=4,
        group_num=1,
    ):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.group_num = group_num
        decoder_layer = DepthAwareDecoderLayer(
            d_model,
            dim_feedforward,
            dropout,
            activation,
            num_feature_levels,
            nhead,
            dec_n_points,
            group_num=group_num,
        )
        self.decoder = DepthAwareDecoder(decoder_layer, num_decoder_layers, return_intermediate_dec)
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MSDeformAttn):
                m._reset_parameters()

    def get_valid_ratio(self, mask):
        _, H, W = mask.shape
        valid_H = torch.sum(~mask[:, :, 0], 1)
        valid_W = torch.sum(~mask[:, 0, :], 1)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
        return valid_ratio

    def forward(self, intermediate_output, query_embeds, depth_pos_embed, attn_mask):
        memory = intermediate_output["memory"]
        reference_points = intermediate_output["reference_points"]
        spatial_shapes = intermediate_output["spatial_shapes"]
        level_start_index = intermediate_output["level_start_index"]
        valid_ratios = intermediate_output["valid_ratios"]
        mask_flatten = intermediate_output["mask_flatten"]
        reference_points_cat = intermediate_output["reference_points_cat"]
        bs, _, c = memory.shape
        tgt = query_embeds
        init_reference_out = reference_points
        depth_pos_embed = depth_pos_embed.flatten(2).permute(2, 0, 1)
        mask_depth = None
        query_embeds = None
        hs, inter_references = self.decoder(
            tgt,
            reference_points,
            memory,
            spatial_shapes,
            level_start_index,
            valid_ratios,
            query_embeds,
            mask_flatten,
            depth_pos_embed,
            mask_depth,
            bs=bs,
            reference_points_cat=reference_points_cat,
            attn_mask=attn_mask,
        )
        inter_references_out = inter_references
        return (hs, init_reference_out, inter_references_out)


class DepthAwareDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model=256,
        d_ffn=1024,
        dropout=0.1,
        activation="relu",
        n_levels=4,
        n_heads=8,
        n_points=4,
        group_num=1,
    ):
        super().__init__()
        self.cross_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attn_depth = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout_depth = nn.Dropout(dropout)
        self.norm_depth = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.group_num = 11
        self.pos_embed_layer = MLP(10, d_model, d_model, 3)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward(
        self,
        tgt,
        query_pos,
        reference_points,
        reference_points_cat,
        src,
        src_spatial_shapes,
        level_start_index,
        src_padding_mask,
        depth_pos_embed,
        mask_depth,
        bs,
        self_attn_mask,
    ):
        query_pos = self.pos_embed_layer(reference_points_cat)
        tgt2 = self.cross_attn_depth(
            tgt.transpose(0, 1), depth_pos_embed, depth_pos_embed, key_padding_mask=mask_depth
        )[0].transpose(0, 1)
        tgt = tgt + self.dropout_depth(tgt2)
        tgt = self.norm_depth(tgt)
        q = k = self.with_pos_embed(tgt, query_pos)
        q = q.transpose(0, 1)
        k = k.transpose(0, 1)
        v = tgt.transpose(0, 1)
        num_queries = q.shape[0]
        if self.training:
            num_noise = num_queries - self.group_num * 50
            num_queries = self.group_num * 50
            q_noise = q[:num_noise].repeat(1, self.group_num, 1)
            k_noise = k[:num_noise].repeat(1, self.group_num, 1)
            v_noise = v[:num_noise].repeat(1, self.group_num, 1)
            q = q[num_noise:]
            k = k[num_noise:]
            v = v[num_noise:]
            q = torch.cat(q.split(num_queries // self.group_num, dim=0), dim=1)
            k = torch.cat(k.split(num_queries // self.group_num, dim=0), dim=1)
            v = torch.cat(v.split(num_queries // self.group_num, dim=0), dim=1)
            q = torch.cat([q_noise, q], dim=0)
            k = torch.cat([k_noise, k], dim=0)
            v = torch.cat([v_noise, v], dim=0)
        tgt2 = self.self_attn(q, k, v, attn_mask=self_attn_mask)[0]
        if self.training:
            tgt3 = torch.cat(tgt2[num_noise:].split(bs, dim=1), dim=0).transpose(0, 1)
            tgt4 = torch.stack(tgt2[:num_noise].split(bs, dim=1)).mean(dim=0).transpose(0, 1)
            tgt2 = torch.cat((tgt4, tgt3), dim=1)
        else:
            tgt2 = tgt2.transpose(0, 1)
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.cross_attn(
            self.with_pos_embed(tgt, query_pos),
            reference_points,
            src,
            src_spatial_shapes,
            level_start_index,
            src_padding_mask,
        )
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt = self.forward_ffn(tgt)
        return tgt


class DepthAwareDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.return_intermediate = return_intermediate
        self.bbox_embed = None
        self.dim_embed = None
        self.class_embed = None
        self.depth_embed = None
        self.angle_embed = None

    def forward(
        self,
        tgt,
        reference_points,
        src,
        src_spatial_shapes,
        src_level_start_index,
        src_valid_ratios,
        query_pos=None,
        src_padding_mask=None,
        depth_pos_embed=None,
        mask_depth=None,
        bs=None,
        reference_points_cat=None,
        attn_mask=None,
    ):
        output = tgt
        intermediate = []
        intermediate_reference_points = []
        bs = src.shape[0]
        for lid, layer in enumerate(self.layers):
            if reference_points.shape[-1] == 6:
                reference_points_input = (
                    reference_points[:, :, None]
                    * torch.cat([src_valid_ratios, src_valid_ratios, src_valid_ratios], -1)[:, None]
                )
            else:
                assert reference_points.shape[-1] == 2
                reference_points_input = reference_points[:, :, None] * src_valid_ratios[:, None]
            output = layer(
                output,
                None,
                reference_points_input,
                reference_points_cat,
                src,
                src_spatial_shapes,
                src_level_start_index,
                src_padding_mask,
                depth_pos_embed,
                mask_depth,
                bs,
                attn_mask,
            )
            if self.bbox_embed is not None:
                tmp = self.bbox_embed[lid](output)
                if reference_points.shape[-1] == 6:
                    new_reference_points = tmp + inverse_sigmoid(reference_points)
                    new_reference_points = new_reference_points.sigmoid()
                else:
                    assert reference_points.shape[-1] == 2
                    new_reference_points = tmp
                    new_reference_points[..., :2] = tmp[..., :2] + inverse_sigmoid(reference_points)
                    new_reference_points = new_reference_points.sigmoid()
                reference_points = new_reference_points.detach()
                reference_class = self.class_embed[lid](output).sigmoid().detach()
                reference_error = self.depth_embed[lid](output)[:, :, 0:1].sigmoid().detach()
                reference_points_cat = torch.cat(
                    (reference_points, reference_error, reference_class), dim=-1
                )
            if self.return_intermediate:
                intermediate.append(output)
                intermediate_reference_points.append(reference_points)
        if self.return_intermediate:
            return (torch.stack(intermediate), torch.stack(intermediate_reference_points))
        return (output, reference_points)


def build_det3d_transformer(cfg):
    return Det3DTransformer(
        d_model=cfg["hidden_dim"],
        dropout=cfg["dropout"],
        activation="relu",
        nhead=cfg["nheads"],
        dim_feedforward=cfg["dim_feedforward"],
        num_decoder_layers=cfg["dec_layers"],
        return_intermediate_dec=cfg["return_intermediate_dec"],
        num_feature_levels=cfg["num_feature_levels"],
        dec_n_points=cfg["dec_n_points"],
    )


class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.fc1 = nn.Conv2d(channel, channel // reduction, kernel_size=1)
        self.fc2 = nn.Conv2d(channel // reduction, channel, kernel_size=1)

    def forward(self, x):
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.relu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class RegionSegHead(nn.Module):
    def __init__(self, n_levels=4, d_model=256, num_classes=1):
        super().__init__()
        input_proj_list = []
        pred_list = []
        for _ in range(n_levels):
            input_proj_list.append(
                nn.Sequential(nn.Conv2d(d_model, d_model, kernel_size=1), nn.GroupNorm(32, d_model))
            )
            pred_list.append(
                nn.Sequential(
                    nn.Conv2d(256, 256, 3, 1, 1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(256, num_classes, 3, 1, 1),
                )
            )
        self.input_proj = nn.ModuleList(input_proj_list)
        self.pred = nn.ModuleList(pred_list)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.deconv = nn.ModuleList(
            [nn.ConvTranspose2d(d_model, d_model, kernel_size=2, stride=2) for _ in range(n_levels - 1)]
        )
        self.attention = nn.ModuleList([SEBlock(d_model) for _ in range(n_levels)])

    def forward(self, features):
        p = [None] * len(features)
        p[-1] = self.input_proj[-1](features[-1])
        for i in range(len(features) - 2, -1, -1):
            p[i] = self.input_proj[i](features[i]) + self.upsample(p[i + 1])
        region_probs = []
        for i in range(len(features)):
            p[i] = self.attention[i](p[i])
            prob = torch.sigmoid(self.pred[i](p[i]))
            region_probs.append(torch.clamp(prob, 1e-05, 1 - 1e-05))
        enhanced_features = [feat * prob for feat, prob in zip(features, region_probs)]
        seg_embed = [
            torch.where(prob > 0.5, torch.ones_like(prob), torch.zeros_like(prob))
            for prob in region_probs
        ]
        return (enhanced_features, region_probs, seg_embed)


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src, src_key_padding_mask, pos):
        output = src
        for layer in self.layers:
            output = layer(output, src_key_padding_mask=src_key_padding_mask, pos=pos)
        if self.norm is not None:
            output = self.norm(output)
        return output


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu"):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation)

    def with_pos_embed(self, tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward(self, src, src_key_padding_mask, pos):
        q = k = self.with_pos_embed(src, pos)
        src2 = self.self_attn(q, k, value=src, key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src


class DepthPredictor(nn.Module):
    def __init__(self, model_cfg):
        super().__init__()
        depth_num_bins = int(model_cfg["num_depth_bins"])
        depth_min = float(model_cfg["depth_min"])
        depth_max = float(model_cfg["depth_max"])
        self.depth_max = depth_max
        bin_size = 2 * (depth_max - depth_min) / (depth_num_bins * (1 + depth_num_bins))
        bin_indice = torch.linspace(0, depth_num_bins - 1, depth_num_bins)
        bin_value = (bin_indice + 0.5).pow(2) * bin_size / 2 - bin_size / 8 + depth_min
        bin_value = torch.cat([bin_value, torch.tensor([depth_max])], dim=0)
        self.depth_bin_values = nn.Parameter(bin_value, requires_grad=False)
        d_model = model_cfg["hidden_dim"]
        self.downsample = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=(3, 3), stride=(2, 2), padding=1),
            nn.GroupNorm(32, d_model),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=(1, 1)), nn.GroupNorm(32, d_model)
        )
        self.upsample = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=(1, 1)), nn.GroupNorm(32, d_model)
        )
        self.depth_head = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=(3, 3), padding=1),
            nn.GroupNorm(32, num_channels=d_model),
            nn.ReLU(),
            nn.Conv2d(d_model, d_model, kernel_size=(3, 3), padding=1),
            nn.GroupNorm(32, num_channels=d_model),
            nn.ReLU(),
        )
        self.depth_classifier = nn.Conv2d(d_model, depth_num_bins + 1, kernel_size=(1, 1))
        depth_encoder_layer = TransformerEncoderLayer(d_model, nhead=8, dim_feedforward=256, dropout=0.1)
        self.depth_encoder = TransformerEncoder(depth_encoder_layer, 1)
        self.depth_pos_embed = nn.Embedding(int(self.depth_max) + 1, d_model)

    def forward(self, feature, mask, pos):
        src_16 = self.proj(feature[1])
        src_32 = self.upsample(F.interpolate(feature[2], size=src_16.shape[-2:], mode="bilinear"))
        src_8 = self.downsample(feature[0])
        src = (src_8 + src_16 + src_32) / 3
        src = self.depth_head(src)
        depth_logits = self.depth_classifier(src)
        depth_probs = F.softmax(depth_logits, dim=1)
        weighted_depth = (depth_probs * self.depth_bin_values.reshape(1, -1, 1, 1)).sum(dim=1)
        B, C, H, W = src.shape
        src = src.flatten(2).permute(2, 0, 1)
        mask = mask.flatten(1)
        pos = pos.flatten(2).permute(2, 0, 1)
        depth_embed = self.depth_encoder(src, mask, pos)
        depth_embed = depth_embed.permute(1, 2, 0).reshape(B, C, H, W)
        return (depth_logits, depth_embed, weighted_depth)


# Denoising queries and detector forward pass.


def prepare_for_cdn(
    dn_args,
    training,
    num_queries,
    num_classes,
    code_size=6,
    ema_min_bbox=None,
    ema_max_bbox=None,
    ema_momentum_bbox=0.9,
    ema_min_depth=None,
    ema_max_depth=None,
    ema_momentum_depth=0.9,
):
    if training:
        (
            target_label,
            targets_bbox,
            targets_error,
            target_3dcenter,
            dn_number,
            label_noise_ratio,
            box_noise_scale,
            depth_noise_scale,
            box_uncertainty,
            depth_uncertainty,
            nknown_bid,
            nmap_known_indice,
        ) = dn_args
        known = [torch.ones_like(t).to(target_label[0].device) for t in target_label]
        batch_size = len(known)
        known_num = [sum(k) for k in known]
        labels = torch.cat([t for t in target_label])
        boxes = torch.cat([t for t in targets_bbox])
        error = torch.cat([t for t in targets_error])
        batch_idx = torch.cat([torch.full_like(t.long(), i) for i, t in enumerate(target_label)])
        known_bid = batch_idx.repeat(2 * dn_number, 1).view(-1)
        known_labels = labels.repeat(2 * dn_number, 1).view(-1)
        known_bboxs = boxes.repeat(2 * dn_number, 1)
        known_error = error.repeat(2 * dn_number, 1)
        known_labels_expaned = known_labels.clone()
        known_bbox_expand = known_bboxs.clone()
        known_error_expand = known_error.clone()
        if label_noise_ratio > 0:
            p = torch.rand_like(known_labels_expaned.float())
            chosen_indice = torch.nonzero(p < label_noise_ratio * 0.5).view(-1)
            new_label = torch.randint_like(chosen_indice, 0, num_classes)
            known_labels_expaned = known_labels_expaned.to(new_label.dtype)
            known_labels_expaned.scatter_(0, chosen_indice, new_label)
        single_pad = int(max(known_num))
        pad_size = int(single_pad * 2 * dn_number)
        positive_idx = (
            torch.tensor(range(len(boxes)))
            .long()
            .to(target_label[0].device)
            .unsqueeze(0)
            .repeat(dn_number, 1)
        )
        positive_idx += (
            (torch.tensor(range(dn_number)) * len(boxes) * 2)
            .long()
            .to(target_label[0].device)
            .unsqueeze(1)
        )
        positive_idx = positive_idx.flatten()
        negative_idx = positive_idx + len(boxes)
        box_uncertainty_ = None
        if box_uncertainty is not None:
            if len(nknown_bid):
                box_uncertainty_ = box_uncertainty[nknown_bid.long(), nmap_known_indice]
        depth_uncertainty_ = None
        if depth_uncertainty is not None:
            if len(nknown_bid):
                depth_uncertainty_ = depth_uncertainty[nknown_bid.long(), nmap_known_indice]
        if box_noise_scale > 0:
            known_bbox_ = torch.zeros_like(known_bboxs[:, :4])
            known_bbox_[:, 0] = known_bboxs[:, 0] - known_bboxs[:, 2]
            known_bbox_[:, 1] = known_bboxs[:, 1] - known_bboxs[:, 4]
            known_bbox_[:, 2] = known_bboxs[:, 0] + known_bboxs[:, 3]
            known_bbox_[:, 3] = known_bboxs[:, 1] + known_bboxs[:, 5]
            diff = torch.zeros_like(known_bboxs[:, :4])
            diff[:, 0] = known_bboxs[:, 2]
            diff[:, 1] = known_bboxs[:, 4]
            diff[:, 2] = known_bboxs[:, 3]
            diff[:, 3] = known_bboxs[:, 5]
            if box_uncertainty_ is None:
                rand_part = torch.rand_like(known_bboxs[:, :4])
            else:
                box_uncertainty_reordered = torch.cat(
                    [
                        box_uncertainty_[:, 0:1],
                        box_uncertainty_[:, 2:3],
                        box_uncertainty_[:, 1:2],
                        box_uncertainty_[:, 3:4],
                    ],
                    dim=1,
                )
                sigma_raw = torch.exp(box_uncertainty_reordered)
                sigma_inv = 1 / (sigma_raw + 1e-08)
                min_val = sigma_inv.min(dim=0, keepdim=True).values
                max_val = sigma_inv.max(dim=0, keepdim=True).values
                if ema_min_bbox is None:
                    ema_min_bbox = min_val
                    ema_max_bbox = max_val
                else:
                    ema_min_bbox = ema_momentum_bbox * ema_min_bbox + (1 - ema_momentum_bbox) * min_val
                    ema_max_bbox = ema_momentum_bbox * ema_max_bbox + (1 - ema_momentum_bbox) * max_val
                rand_part = (sigma_inv - ema_min_bbox) / (ema_max_bbox - ema_min_bbox).clamp_min(1e-8)
            rand_sign = (
                torch.randint_like(known_bboxs[:, :4], low=0, high=2, dtype=torch.float32) * 2.0 - 1.0
            )
            rand_part[negative_idx] += 1.0
            rand_part *= rand_sign
            known_bbox_ = (
                known_bbox_ + torch.mul(rand_part, diff).to(target_label[0].device) * box_noise_scale
            )
            known_bbox_ = known_bbox_.clamp(min=0.0, max=1.0)
            known_bbox_expand[:, 0] = (known_bbox_[:, 0] + known_bbox_[:, 2]) * 0.5
            known_bbox_expand[:, 1] = (known_bbox_[:, 1] + known_bbox_[:, 3]) * 0.5
            known_bbox_expand[:, 2] = known_bbox_expand[:, 0] - known_bbox_[:, 0]
            known_bbox_expand[:, 3] = known_bbox_[:, 2] - known_bbox_expand[:, 0]
            known_bbox_expand[:, 4] = known_bbox_expand[:, 1] - known_bbox_[:, 1]
            known_bbox_expand[:, 5] = known_bbox_[:, 3] - known_bbox_expand[:, 1]
        if depth_noise_scale > 0:
            if depth_uncertainty_ is None:
                rand_part = torch.rand_like(known_error)
            else:
                sigma_raw = torch.exp(depth_uncertainty_)
                sigma_inv = 1 / (sigma_raw + 1e-08)
                min_val = sigma_inv.min()
                max_val = sigma_inv.max()
                if ema_min_depth is None:
                    ema_min_depth = min_val
                    ema_max_depth = max_val
                else:
                    ema_min_depth = (
                        ema_momentum_depth * ema_min_depth + (1 - ema_momentum_depth) * min_val
                    )
                    ema_max_depth = (
                        ema_momentum_depth * ema_max_depth + (1 - ema_momentum_depth) * max_val
                    )
                rand_part = (sigma_inv - ema_min_depth) / (ema_max_depth - ema_min_depth).clamp_min(1e-8)
            rand_sign = torch.randint_like(known_error, low=0, high=2, dtype=torch.float32) * 2.0 - 1.0
            rand_part *= rand_sign
            known_error_expand = (
                known_error_expand
                + torch.mul(rand_part, known_error).to(target_label[0].device) * depth_noise_scale
            )
        m = known_labels_expaned.long().to(target_label[0].device)
        input_label_embed = F.one_hot(m, num_classes=num_classes).float()
        input_bbox_embed = known_bbox_expand
        input_error_embed = known_error_expand
        padding_label = torch.zeros(pad_size, num_classes).to(target_label[0].device)
        padding_bbox = torch.zeros(pad_size, code_size).to(target_label[0].device)
        padding_error = torch.zeros(pad_size, 1).to(target_label[0].device)
        input_query_label = padding_label.repeat(batch_size, 1, 1)
        input_query_bbox = padding_bbox.repeat(batch_size, 1, 1)
        input_query_error = padding_error.repeat(batch_size, 1, 1)
        map_known_indice = torch.tensor([]).to(target_label[0].device)
        if len(known_num):
            map_known_indice = torch.cat([torch.tensor(range(num)) for num in known_num])
            map_known_indice = torch.cat(
                [map_known_indice + single_pad * i for i in range(2 * dn_number)]
            ).long()
        if len(known_bid):
            input_query_label[known_bid.long(), map_known_indice] = input_label_embed
            input_query_bbox[known_bid.long(), map_known_indice] = input_bbox_embed
            input_query_error[known_bid.long(), map_known_indice] = input_error_embed
        tgt_size = pad_size + num_queries
        attn_mask = torch.ones(tgt_size, tgt_size).to(target_label[0].device) < 0
        attn_mask[pad_size:, :pad_size] = True
        attn_mask[:pad_size, pad_size:] = True
        for i in range(dn_number):
            if i == 0:
                attn_mask[
                    single_pad * 2 * i : single_pad * 2 * (i + 1), single_pad * 2 * (i + 1) : pad_size
                ] = True
            if i == dn_number - 1:
                attn_mask[single_pad * 2 * i : single_pad * 2 * (i + 1), : single_pad * i * 2] = True
            else:
                attn_mask[
                    single_pad * 2 * i : single_pad * 2 * (i + 1), single_pad * 2 * (i + 1) : pad_size
                ] = True
                attn_mask[single_pad * 2 * i : single_pad * 2 * (i + 1), : single_pad * 2 * i] = True
        dn_meta = {"pad_size": pad_size, "num_dn_group": dn_number}
    else:
        input_query_label = None
        input_query_error = None
        input_query_bbox = None
        attn_mask = None
        dn_meta = None
    return (
        input_query_label,
        input_query_bbox,
        input_query_error,
        attn_mask,
        dn_meta,
        known_bid,
        map_known_indice,
        ema_min_bbox,
        ema_max_bbox,
        ema_min_depth,
        ema_max_depth,
    )


class GIC(nn.Module):
    """MonoDLGD with the final regular depth residual exposed during training."""

    def __init__(
        self,
        backbone,
        depth_predictor,
        det2d_transformer,
        det3d_transformer,
        num_classes,
        num_queries,
        num_feature_levels,
        aux_loss=True,
        with_box_refine=False,
        init_box=False,
        group_num=11,
        dn=None,
    ):
        super().__init__()
        self.dn = dn
        self.num_bins = 80
        self.group_num = group_num
        self.num_queries = num_queries
        self.det2d_transformer = det2d_transformer
        self.det3d_transformer = det3d_transformer
        self.depth_predictor = depth_predictor
        hidden_dim = det2d_transformer.d_model
        self.hidden_dim = hidden_dim
        self.region_head = RegionSegHead(d_model=hidden_dim)
        self.num_feature_levels = num_feature_levels
        self.class_embed = nn.Linear(hidden_dim, num_classes)
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.class_embed.bias.data = torch.ones(num_classes) * bias_value
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 6, 3)
        self.dim_embed_3d = MLP(hidden_dim, hidden_dim, 3, 2)
        self.angle_embed = MLP(hidden_dim, hidden_dim, 24, 2)
        self.depth_embed = MLP(hidden_dim, hidden_dim, 2, 2)
        self.uncertainty_noise_bbox = MLP(hidden_dim, hidden_dim, 4, 2)
        if init_box:
            nn.init.constant_(self.bbox_embed.layers[-1].weight.data, 0)
            nn.init.constant_(self.bbox_embed.layers[-1].bias.data, 0)
        self.query_embed = nn.Embedding(num_queries * group_num, hidden_dim * 2)
        if num_feature_levels > 1:
            num_backbone_outs = len(backbone.strides)
            input_proj_list = []
            for _ in range(num_backbone_outs):
                in_channels = backbone.num_channels[_]
                input_proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, hidden_dim, kernel_size=1), nn.GroupNorm(32, hidden_dim)
                    )
                )
            for _ in range(num_feature_levels - num_backbone_outs):
                input_proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
                        nn.GroupNorm(32, hidden_dim),
                    )
                )
                in_channels = hidden_dim
            self.input_proj = nn.ModuleList(input_proj_list)
        else:
            self.input_proj = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(backbone.num_channels[0], hidden_dim, kernel_size=1),
                        nn.GroupNorm(32, hidden_dim),
                    )
                ]
            )
        self.backbone = backbone
        self.aux_loss = aux_loss
        self.with_box_refine = with_box_refine
        self.num_classes = num_classes
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)
        num_pred = det3d_transformer.decoder.num_layers + 1
        if with_box_refine:
            self.class_embed = _get_clones(self.class_embed, num_pred)
            self.bbox_embed = _get_clones(self.bbox_embed, num_pred)
            nn.init.constant_(self.bbox_embed[0].layers[-1].bias.data[2:], -2.0)
            self.dim_embed_3d = _get_clones(self.dim_embed_3d, num_pred)
            self.angle_embed = _get_clones(self.angle_embed, num_pred)
            self.depth_embed = _get_clones(self.depth_embed, num_pred)
            self.uncertainty_noise_bbox = _get_clones(self.uncertainty_noise_bbox, num_pred)
            self.det2d_transformer.decoder.bbox_embed = self.bbox_embed
            self.det2d_transformer.decoder.class_embed = self.class_embed
            self.det2d_transformer.decoder.depth_embed = self.depth_embed
            self.det3d_transformer.decoder.bbox_embed = self.bbox_embed
            self.det3d_transformer.decoder.class_embed = self.class_embed
            self.det3d_transformer.decoder.depth_embed = self.depth_embed
        else:
            nn.init.constant_(self.bbox_embed.layers[-1].bias.data[2:], -2.0)
            self.class_embed = nn.ModuleList([self.class_embed for _ in range(num_pred)])
            self.bbox_embed = nn.ModuleList([self.bbox_embed for _ in range(num_pred)])
            self.dim_embed_3d = nn.ModuleList([self.dim_embed_3d for _ in range(num_pred)])
            self.angle_embed = nn.ModuleList([self.angle_embed for _ in range(num_pred)])
            self.depth_embed = nn.ModuleList([self.depth_embed for _ in range(num_pred)])
            self.depthaware_transformer.decoder.bbox_embed = None

    def forward(
        self,
        images,
        calibs,
        targets,
        img_sizes,
        ema_min_bbox=None,
        ema_max_bbox=None,
        ema_min_depth=None,
        ema_max_depth=None,
        dn_args=None,
    ):
        features, pos = self.backbone(images)
        srcs = []
        masks = []
        for level, feat in enumerate(features):
            src, mask = feat.decompose()
            srcs.append(self.input_proj[level](src))
            masks.append(mask)
            assert mask is not None
        if self.num_feature_levels > len(srcs):
            _len_srcs = len(srcs)
            for level in range(_len_srcs, self.num_feature_levels):
                if level == _len_srcs:
                    src = self.input_proj[level](features[-1].tensors)
                else:
                    src = self.input_proj[level](srcs[-1])
                m = torch.zeros(src.shape[0], src.shape[2], src.shape[3]).to(torch.bool).to(src.device)
                mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                srcs.append(src)
                masks.append(mask)
                pos.append(pos_l)
        enhanced_srcs, region_probs, seg_embed = self.region_head(srcs)
        if self.training:
            query_embeds = self.query_embed.weight
        else:
            query_embeds = self.query_embed.weight[: self.num_queries]
        srcs = enhanced_srcs
        pred_depth_map_logits, depth_pos_embed, weighted_depth = self.depth_predictor(
            srcs, masks[1], seg_embed[1] + pos[1]
        )
        if self.training and self.dn["enabled"] and (self.dn["dn_number"] > 0):
            targets_bbox = [t["boxes_3d"] for t in targets]
            targets_depth = [t["depth"] for t in targets]
            target_label = [t["labels"] for t in targets]
            target_size3d = [t["size_3d"] for t in targets]
            target_3dcenter = targets_bbox
            targets_error = []
            for i in range(len(targets)):
                box2d_height_norm = targets_bbox[i][:, 4] + targets_bbox[i][:, 5]
                box2d_height = torch.clamp(box2d_height_norm * img_sizes[i, 1:2], min=1.0)
                depth_geo = target_size3d[i][:, 0] / box2d_height * calibs[i, 0, 0]
                depth_error = targets_depth[i] - depth_geo.unsqueeze(-1)
                targets_error.append(depth_error)
            (
                nnoised_label,
                nnoised_bbox,
                nnoised_error,
                nattn_mask,
                ndn_meta,
                nknown_bid,
                nmap_known_indice,
                _,
                _,
                _,
                _,
            ) = prepare_for_cdn(
                dn_args=(
                    target_label,
                    targets_bbox,
                    targets_error,
                    target_3dcenter,
                    self.dn["dn_number"],
                    0,
                    0,
                    0,
                    None,
                    None,
                    None,
                    None,
                ),
                training=self.training,
                num_queries=self.num_queries,
                num_classes=3,
            )
            with torch.no_grad():
                nintermediate_output = self.det2d_transformer(
                    srcs, masks, pos, query_embeds, nattn_mask, nnoised_label, nnoised_bbox, nnoised_error
                )
                nhs_2d = nintermediate_output["hs"]
                nquery_embeds = nhs_2d[-1]
                nhs, ninit_reference, ninter_references = self.det3d_transformer(
                    nintermediate_output, nquery_embeds, depth_pos_embed, nattn_mask
                )
                out_nun_bboxes = []
                out_nun_geo_errs = []
                for lvl in range(nhs.shape[0]):
                    nun_geo_err = self.depth_embed[lvl](nhs[lvl])[:, :, 1:2]
                    out_nun_geo_errs.append(nun_geo_err)
                    nun_bbox = self.uncertainty_noise_bbox[lvl](nhs[lvl])
                    out_nun_bboxes.append(nun_bbox)
                out_nun_bbox = torch.stack(out_nun_bboxes)
                out_nun_bbox = out_nun_bbox.mean(dim=0)
                out_nun_geo_err = torch.stack(out_nun_geo_errs)
                out_nun_geo_err = out_nun_geo_err.mean(dim=0)
                box_uncertainty = out_nun_bbox[:, : ndn_meta["pad_size"], :]
                depth_uncertainty = out_nun_geo_err[:, : ndn_meta["pad_size"], :]
            (
                noised_label,
                noised_bbox,
                noised_error,
                attn_mask,
                dn_meta,
                _,
                _,
                ema_min_bbox,
                ema_max_bbox,
                ema_min_depth,
                ema_max_depth,
            ) = prepare_for_cdn(
                dn_args=(
                    target_label,
                    targets_bbox,
                    targets_error,
                    target_3dcenter,
                    self.dn["dn_number"],
                    self.dn["dn_label_noise_ratio"],
                    self.dn["dn_box_noise_scale"],
                    self.dn["depth_noise_scale"],
                    box_uncertainty,
                    depth_uncertainty,
                    nknown_bid,
                    nmap_known_indice,
                ),
                training=self.training,
                num_queries=self.num_queries,
                num_classes=3,
                ema_min_bbox=ema_min_bbox,
                ema_max_bbox=ema_max_bbox,
                ema_momentum_bbox=0.8,
                ema_min_depth=ema_min_depth,
                ema_max_depth=ema_max_depth,
                ema_momentum_depth=0.8,
            )
        else:
            noised_label = noised_bbox = attn_mask = dn_meta = noised_error = None
        intermediate_output = self.det2d_transformer(
            srcs, masks, pos, query_embeds, attn_mask, noised_label, noised_bbox, noised_error
        )
        hs_2d = intermediate_output["hs"]
        init_reference_2d = intermediate_output["init_reference_out"]
        inter_references_2d = intermediate_output["inter_references_out"]
        inter_coords = []
        inter_classes = []
        inter_un_bboxes = []
        for lvl in range(hs_2d.shape[0]):
            if lvl == 0:
                reference = init_reference_2d
            else:
                reference = inter_references_2d[lvl - 1]
            reference = inverse_sigmoid(reference)
            tmp = self.bbox_embed[lvl](hs_2d[lvl])
            if reference.shape[-1] == 6:
                tmp += reference
            else:
                assert reference.shape[-1] == 2
                tmp[..., :2] += reference
            inter_coord = tmp.sigmoid()
            inter_coords.append(inter_coord)
            inter_class = self.class_embed[lvl](hs_2d[lvl])
            inter_classes.append(inter_class)
            inter_un_bbox = self.uncertainty_noise_bbox[lvl](hs_2d[lvl])
            inter_un_bboxes.append(inter_un_bbox)
        inter_coord = torch.stack(inter_coords)
        inter_class = torch.stack(inter_classes)
        inter_un_bbox = torch.stack(inter_un_bboxes)
        query_embeds = hs_2d[-1]
        hs, init_reference, inter_references = self.det3d_transformer(
            intermediate_output, query_embeds, depth_pos_embed, attn_mask
        )
        outputs_coords = []
        outputs_classes = []
        outputs_3d_dims = []
        outputs_depths = []
        outputs_angles = []
        out_un_bboxes = []
        for lvl in range(hs.shape[0]):
            if lvl == 0:
                reference = init_reference
            else:
                reference = inter_references[lvl - 1]
            reference = inverse_sigmoid(reference)
            tmp = self.bbox_embed[lvl](hs[lvl])
            if reference.shape[-1] == 6:
                tmp += reference
            else:
                assert reference.shape[-1] == 2
                tmp[..., :2] += reference
            outputs_coord = tmp.sigmoid()
            outputs_coords.append(outputs_coord)
            outputs_class = self.class_embed[lvl](hs[lvl])
            outputs_classes.append(outputs_class)
            size3d = self.dim_embed_3d[lvl](hs[lvl])
            outputs_3d_dims.append(size3d)
            depth_geo_err = self.depth_embed[lvl](hs[lvl])
            box2d_height_norm = outputs_coord[:, :, 4] + outputs_coord[:, :, 5]
            box2d_height = torch.clamp(box2d_height_norm * img_sizes[:, 1:2], min=1.0)
            depth_geo = size3d[:, :, 0] / box2d_height * calibs[:, 0, 0].unsqueeze(1)
            depth_ave = torch.cat(
                [depth_geo.unsqueeze(-1) + depth_geo_err[:, :, 0:1], depth_geo_err[:, :, 1:2]], -1
            )
            outputs_depths.append(depth_ave)
            un_bbox = self.uncertainty_noise_bbox[lvl](hs[lvl])
            out_un_bboxes.append(un_bbox)
            outputs_angle = self.angle_embed[lvl](hs[lvl])
            outputs_angles.append(outputs_angle)
        outputs_coord = torch.stack(outputs_coords)
        outputs_class = torch.stack(outputs_classes)
        outputs_3d_dim = torch.stack(outputs_3d_dims)
        outputs_depth = torch.stack(outputs_depths)
        outputs_angle = torch.stack(outputs_angles)
        out_un_bbox = torch.stack(out_un_bboxes)
        out_dn = None
        if dn_meta and dn_meta["pad_size"] > 0:
            output_known_class = outputs_class[:, :, : dn_meta["pad_size"], :]
            output_known_coord = outputs_coord[:, :, : dn_meta["pad_size"], :]
            output_known_3d_dim = outputs_3d_dim[:, :, : dn_meta["pad_size"], :]
            output_known_depth = outputs_depth[:, :, : dn_meta["pad_size"], :]
            output_known_angle = outputs_angle[:, :, : dn_meta["pad_size"], :]
            out_known_un_bbox = out_un_bbox[:, :, : dn_meta["pad_size"], :]
            outputs_class = outputs_class[:, :, dn_meta["pad_size"] :, :]
            outputs_coord = outputs_coord[:, :, dn_meta["pad_size"] :, :]
            outputs_3d_dim = outputs_3d_dim[:, :, dn_meta["pad_size"] :, :]
            outputs_depth = outputs_depth[:, :, dn_meta["pad_size"] :, :]
            outputs_angle = outputs_angle[:, :, dn_meta["pad_size"] :, :]
            inter_known_class = inter_class[:, :, : dn_meta["pad_size"], :]
            inter_known_coord = inter_coord[:, :, : dn_meta["pad_size"], :]
            inter_known_un_bbox = inter_un_bbox[:, :, : dn_meta["pad_size"], :]
            inter_class = inter_class[:, :, dn_meta["pad_size"] :, :]
            inter_coord = inter_coord[:, :, dn_meta["pad_size"] :, :]
            out_dn = {
                "pred_logits": output_known_class[-1],
                "pred_boxes": output_known_coord[-1],
                "pred_3d_dim": output_known_3d_dim[-1],
                "pred_depth": output_known_depth[-1],
                "pred_angle": output_known_angle[-1],
                "pred_un_bbox": out_known_un_bbox[-1],
            }
            out_dn["inter_outputs"] = self._set_dn_inter_loss(
                inter_known_class, inter_known_coord, inter_known_un_bbox
            )
            if self.aux_loss:
                out_dn["aux_outputs"] = self._set_dn_aux_loss(
                    output_known_class,
                    output_known_coord,
                    output_known_3d_dim,
                    output_known_angle,
                    output_known_depth,
                    out_known_un_bbox,
                )
        out = dict()
        out["pred_logits"] = outputs_class[-1]
        out["pred_boxes"] = outputs_coord[-1]
        out["pred_3d_dim"] = outputs_3d_dim[-1]
        out["pred_depth"] = outputs_depth[-1]
        out["pred_angle"] = outputs_angle[-1]
        out["pred_depth_map_logits"] = pred_depth_map_logits
        out["pred_region_prob"] = region_probs
        out["inter_outputs"] = self._set_inter_loss(inter_class, inter_coord)
        if self.aux_loss:
            out["aux_outputs"] = self._set_aux_loss(
                outputs_class, outputs_coord, outputs_3d_dim, outputs_angle, outputs_depth
            )
        if self.training:
            # Strip the denoising prefix before GIC matching. No additional inference head.
            out["depth_residual"] = depth_geo_err[:, dn_meta["pad_size"] :]
            return (out, out_dn, dn_meta, ema_min_bbox, ema_max_bbox, ema_min_depth, ema_max_depth)
        else:
            return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord, outputs_3d_dim, outputs_angle, outputs_depth):
        return [
            {"pred_logits": a, "pred_boxes": b, "pred_3d_dim": c, "pred_angle": d, "pred_depth": e}
            for a, b, c, d, e in zip(
                outputs_class[:-1],
                outputs_coord[:-1],
                outputs_3d_dim[:-1],
                outputs_angle[:-1],
                outputs_depth[:-1],
            )
        ]

    @torch.jit.unused
    def _set_dn_aux_loss(
        self, outputs_class, outputs_coord, outputs_3d_dim, outputs_angle, outputs_depth, outputs_un_bbox
    ):
        return [
            {
                "pred_logits": a,
                "pred_boxes": b,
                "pred_3d_dim": c,
                "pred_angle": d,
                "pred_depth": e,
                "pred_un_bbox": f,
            }
            for a, b, c, d, e, f in zip(
                outputs_class[:-1],
                outputs_coord[:-1],
                outputs_3d_dim[:-1],
                outputs_angle[:-1],
                outputs_depth[:-1],
                outputs_un_bbox[:-1],
            )
        ]

    @torch.jit.unused
    def _set_inter_loss(self, outputs_class, outputs_coord):
        return [{"pred_logits": a, "pred_boxes": b} for a, b in zip(outputs_class, outputs_coord)]

    @torch.jit.unused
    def _set_dn_inter_loss(self, outputs_class, outputs_coord, outputs_un_bbox):
        return [
            {"pred_logits": a, "pred_boxes": b, "pred_un_bbox": c}
            for a, b, c in zip(outputs_class, outputs_coord, outputs_un_bbox)
        ]


# Hungarian matching and native detection losses.


def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [x_c - 0.5 * w, y_c - 0.5 * h, x_c + 0.5 * w, y_c + 0.5 * h]
    return torch.stack(b, dim=-1)


def box_cxcylrtb_to_xyxy(x):
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x_c, y_c, left, right, top, bottom = x.unbind(-1)
    bb = [x_c - left, y_c - top, x_c + right, y_c + bottom]
    return torch.stack(bb, dim=-1)


def box_xyxy_to_cxcywh(x):
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
    return torch.stack(b, dim=-1)


def box_iou(boxes1, boxes2):
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2 - inter
    iou = inter / union
    return (iou, union)


def generalized_box_iou(boxes1, boxes2):
    assert (boxes1[:, 2:] >= boxes1[:, :2]).all()
    assert (boxes2[:, 2:] >= boxes2[:, :2]).all()
    iou, union = box_iou(boxes1, boxes2)
    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    area = wh[:, :, 0] * wh[:, :, 1]
    return iou - (area - union) / area


class HungarianMatcher(nn.Module):
    def __init__(
        self, cost_class: float = 1, cost_3dcenter: float = 1, cost_bbox: float = 1, cost_giou: float = 1
    ):
        super().__init__()
        self.cost_class = cost_class
        self.cost_3dcenter = cost_3dcenter
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        assert cost_class != 0 or cost_bbox != 0 or cost_giou != 0, "all costs cant be 0"

    @torch.no_grad()
    def forward(self, outputs, targets, group_num=11):
        bs, num_queries = outputs["pred_boxes"].shape[:2]
        out_prob = outputs["pred_logits"].flatten(0, 1).sigmoid()
        tgt_ids = torch.cat([v["labels"] for v in targets]).long()
        alpha = 0.25
        gamma = 2.0
        neg_cost_class = (1 - alpha) * out_prob**gamma * -(1 - out_prob + 1e-08).log()
        pos_cost_class = alpha * (1 - out_prob) ** gamma * -(out_prob + 1e-08).log()
        cost_class = pos_cost_class[:, tgt_ids] - neg_cost_class[:, tgt_ids]
        out_3dcenter = outputs["pred_boxes"][:, :, 0:2].flatten(0, 1)
        tgt_3dcenter = torch.cat([v["boxes_3d"][:, 0:2] for v in targets])
        cost_3dcenter = torch.cdist(out_3dcenter, tgt_3dcenter, p=1)
        out_2dbbox = outputs["pred_boxes"][:, :, 2:6].flatten(0, 1)
        tgt_2dbbox = torch.cat([v["boxes_3d"][:, 2:6] for v in targets])
        cost_bbox = torch.cdist(out_2dbbox, tgt_2dbbox, p=1)
        out_bbox = outputs["pred_boxes"].flatten(0, 1)
        tgt_bbox = torch.cat([v["boxes_3d"] for v in targets])
        cost_giou = -generalized_box_iou(box_cxcylrtb_to_xyxy(out_bbox), box_cxcylrtb_to_xyxy(tgt_bbox))
        C = (
            self.cost_bbox * cost_bbox
            + self.cost_3dcenter * cost_3dcenter
            + self.cost_class * cost_class
            + self.cost_giou * cost_giou
        )
        C = C.view(bs, num_queries, -1).cpu()
        C = torch.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
        sizes = [len(v["boxes"]) for v in targets]
        indices = []
        g_num_queries = num_queries // group_num
        C_list = C.split(g_num_queries, dim=1)
        for g_i in range(group_num):
            C_g = C_list[g_i]
            indices_g = [linear_sum_assignment(c[i]) for i, c in enumerate(C_g.split(sizes, -1))]
            if g_i == 0:
                indices = indices_g
            else:
                indices = [
                    (
                        np.concatenate([indice1[0], indice2[0] + g_num_queries * g_i]),
                        np.concatenate([indice1[1], indice2[1]]),
                    )
                    for indice1, indice2 in zip(indices, indices_g)
                ]
        return [
            (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
            for i, j in indices
        ]


def build_matcher(cfg):
    return HungarianMatcher(
        cost_class=cfg["set_cost_class"],
        cost_bbox=cfg["set_cost_bbox"],
        cost_3dcenter=cfg["set_cost_3dcenter"],
        cost_giou=cfg["set_cost_giou"],
    )


def sigmoid_focal_loss(inputs, targets, num_boxes, alpha: float = 0.25, gamma: float = 2):
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * (1 - p_t) ** gamma
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    return loss.mean(1).sum() / num_boxes


def one_hot(
    labels: torch.Tensor,
    num_classes: int,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    eps: float = 1e-06,
) -> torch.Tensor:
    if not isinstance(labels, torch.Tensor):
        raise TypeError(f"Input labels type is not a torch.Tensor. Got {type(labels)}")
    if not labels.dtype == torch.int64:
        raise ValueError(f"labels must be of the same dtype torch.int64. Got: {labels.dtype}")
    if num_classes < 1:
        raise ValueError(f"The number of classes must be bigger than one. Got: {num_classes}")
    shape = labels.shape
    one_hot = torch.zeros((shape[0], num_classes) + shape[1:], device=device, dtype=dtype)
    return one_hot.scatter_(1, labels.unsqueeze(1), 1.0) + eps


def focal_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    alpha: float,
    gamma: float = 2.0,
    reduction: str = "none",
    eps: float | None = None,
) -> torch.Tensor:
    if eps is not None and (not torch.jit.is_scripting()):
        warnings.warn(
            "`focal_loss` has been reworked for improved numerical stability and the `eps` argument is no longer necessary",
            DeprecationWarning,
            stacklevel=2,
        )
    if not isinstance(input, torch.Tensor):
        raise TypeError(f"Input type is not a torch.Tensor. Got {type(input)}")
    if not len(input.shape) >= 2:
        raise ValueError(f"Invalid input shape, we expect BxCx*. Got: {input.shape}")
    if input.size(0) != target.size(0):
        raise ValueError(
            f"Expected input batch_size ({input.size(0)}) to match target batch_size ({target.size(0)})."
        )
    n = input.size(0)
    out_size = (n,) + input.size()[2:]
    if target.size()[1:] != input.size()[2:]:
        raise ValueError(f"Expected target size {out_size}, got {target.size()}")
    if not input.device == target.device:
        raise ValueError(
            f"input and target must be in the same device. Got: {input.device} and {target.device}"
        )
    input_soft: torch.Tensor = F.softmax(input, dim=1)
    log_input_soft: torch.Tensor = F.log_softmax(input, dim=1)
    target_one_hot: torch.Tensor = one_hot(
        target, num_classes=input.shape[1], device=input.device, dtype=input.dtype
    )
    weight = torch.pow(-input_soft + 1.0, gamma)
    focal = -alpha * weight * log_input_soft
    loss_tmp = torch.einsum("bc...,bc...->b...", (target_one_hot, focal))
    if reduction == "none":
        loss = loss_tmp
    elif reduction == "mean":
        loss = torch.mean(loss_tmp)
    elif reduction == "sum":
        loss = torch.sum(loss_tmp)
    else:
        raise NotImplementedError(f"Invalid reduction mode: {reduction}")
    return loss


class FocalLoss(nn.Module):
    def __init__(
        self, alpha: float, gamma: float = 2.0, reduction: str = "none", eps: float | None = None
    ) -> None:
        super().__init__()
        self.alpha: float = alpha
        self.gamma: float = gamma
        self.reduction: str = reduction
        self.eps: float | None = eps

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return focal_loss(input, target, self.alpha, self.gamma, self.reduction, self.eps)


class Balancer(nn.Module):
    def __init__(self, fg_weight, bg_weight, downsample_factor=1):
        super().__init__()
        self.fg_weight = fg_weight
        self.bg_weight = bg_weight
        self.downsample_factor = downsample_factor

    def forward(self, loss, gt_boxes2d, num_gt_per_img):
        fg_mask = compute_fg_mask(
            gt_boxes2d=gt_boxes2d,
            shape=loss.shape,
            num_gt_per_img=num_gt_per_img,
            downsample_factor=self.downsample_factor,
            device=loss.device,
        )
        bg_mask = ~fg_mask
        weights = self.fg_weight * fg_mask + self.bg_weight * bg_mask
        num_pixels = fg_mask.sum() + bg_mask.sum()
        loss *= weights
        fg_loss = loss[fg_mask].sum() / num_pixels
        bg_loss = loss[bg_mask].sum() / num_pixels
        loss = fg_loss + bg_loss
        return loss


def compute_fg_mask(gt_boxes2d, shape, num_gt_per_img, downsample_factor=1, device=torch.device("cpu")):
    fg_mask = torch.zeros(shape, dtype=torch.bool, device=device)
    gt_boxes2d /= downsample_factor
    gt_boxes2d[:, :2] = torch.floor(gt_boxes2d[:, :2])
    gt_boxes2d[:, 2:] = torch.ceil(gt_boxes2d[:, 2:])
    gt_boxes2d = gt_boxes2d.long()
    gt_boxes2d = gt_boxes2d.split(num_gt_per_img, dim=0)
    B = len(gt_boxes2d)
    for b in range(B):
        for n in range(gt_boxes2d[b].shape[0]):
            u1, v1, u2, v2 = gt_boxes2d[b][n]
            fg_mask[b, v1:v2, u1:u2] = True
    return fg_mask


class DDNLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, fg_weight=13, bg_weight=1, downsample_factor=1):
        super().__init__()

        self.balancer = Balancer(
            downsample_factor=downsample_factor, fg_weight=fg_weight, bg_weight=bg_weight
        )
        self.alpha = alpha
        self.gamma = gamma
        self.sigma = 1.0
        self.loss_func = FocalLoss(alpha=self.alpha, gamma=self.gamma, reduction="none")

    def build_target_depth_from_3dcenter(self, depth_logits, gt_boxes2d, gt_center_depth, num_gt_per_img):
        B, _, H, W = depth_logits.shape
        depth_maps = torch.zeros((B, H, W), device=depth_logits.device, dtype=depth_logits.dtype)
        gt_boxes2d[:, :2] = torch.floor(gt_boxes2d[:, :2])
        gt_boxes2d[:, 2:] = torch.ceil(gt_boxes2d[:, 2:])
        gt_boxes2d = gt_boxes2d.long()
        gt_boxes2d = gt_boxes2d.split(num_gt_per_img, dim=0)
        gt_center_depth = gt_center_depth.split(num_gt_per_img, dim=0)
        B = len(gt_boxes2d)
        for b in range(B):
            center_depth_per_batch = gt_center_depth[b]
            center_depth_per_batch, sorted_idx = torch.sort(
                center_depth_per_batch, dim=0, descending=True
            )
            gt_boxes_per_batch = gt_boxes2d[b][sorted_idx]
            for n in range(gt_boxes_per_batch.shape[0]):
                u1, v1, u2, v2 = gt_boxes_per_batch[n]
                depth_maps[b, v1:v2, u1:u2] = center_depth_per_batch[n]
        return depth_maps

    def bin_depths(self, depth_map, mode="LID", depth_min=0.001, depth_max=60, num_bins=80, target=False):
        if mode == "UD":
            bin_size = (depth_max - depth_min) / num_bins
            indices = (depth_map - depth_min) / bin_size
        elif mode == "LID":
            bin_size = 2 * (depth_max - depth_min) / (num_bins * (1 + num_bins))
            indices = -0.5 + 0.5 * torch.sqrt(1 + 8 * (depth_map - depth_min) / bin_size)
        elif mode == "SID":
            indices = (
                num_bins
                * (torch.log(1 + depth_map) - math.log(1 + depth_min))
                / (math.log(1 + depth_max) - math.log(1 + depth_min))
            )
        else:
            raise NotImplementedError
        if target:
            mask = (indices < 0) | (indices > num_bins) | ~torch.isfinite(indices)
            indices[mask] = num_bins
            indices = indices.type(torch.int64)
        return indices

    def forward(self, depth_logits, gt_boxes2d, num_gt_per_img, gt_center_depth):
        depth_maps = self.build_target_depth_from_3dcenter(
            depth_logits, gt_boxes2d, gt_center_depth, num_gt_per_img
        )
        depth_target = self.bin_depths(depth_maps, target=True)
        cls_loss = self.loss_func(depth_logits, depth_target)
        cls_loss = self.balancer(loss=cls_loss, gt_boxes2d=gt_boxes2d, num_gt_per_img=num_gt_per_img)
        loss = cls_loss
        return loss


def prepare_dense_depth_targets(depth_logits: torch.Tensor, targets: list[dict]):
    if not isinstance(depth_logits, torch.Tensor) or depth_logits.ndim != 4:
        raise ValueError("Dense depth logits must be B,C,H,W")
    B, C, H, W = depth_logits.shape
    if min(B, C, H, W) < 1 or not depth_logits.is_floating_point():
        raise ValueError("Invalid dense depth logits shape/dtype")
    if len(targets) != B:
        raise ValueError("Dense depth targets must have one entry per image")
    scale = depth_logits.new_tensor([W, H, W, H])
    clipped_list, depth_list, counts = ([], [], [])
    for bi, target in enumerate(targets):
        boxes, depths = (target["boxes"], target["depth"])
        if (
            not isinstance(boxes, torch.Tensor)
            or boxes.ndim != 2
            or boxes.shape[1] != 4
            or (not isinstance(depths, torch.Tensor))
            or (depths.shape != (len(boxes), 1))
        ):
            raise ValueError(f"Image {bi}: need boxes N,4 and depth N,1")
        if any(x.dtype != depth_logits.dtype or x.device != depth_logits.device for x in (boxes, depths)):
            raise ValueError(f"Image {bi}: dense targets must match logits dtype/device")
        if not bool(torch.isfinite(boxes).all() and torch.isfinite(depths).all()):
            raise ValueError(f"Image {bi}: nonfinite dense-depth target")
        if not bool((boxes[:, 2:] > 0).all() and (depths > 0).all()):
            raise ValueError(f"Image {bi}: nonpositive target box/depth")
        scaled = boxes * scale
        mid, size = (scaled[:, :2], scaled[:, 2:])
        lo, hi = (mid - size / 2, mid + size / 2)
        limit = depth_logits.new_tensor([W, H])
        lo = torch.minimum(lo.clamp_min(0), limit)
        hi = torch.minimum(hi.clamp_min(0), limit)
        visible = (hi > lo).all(-1)
        clipped_list.append(torch.cat([lo, hi], -1)[visible])
        depth_list.append(depths[visible, 0])
        counts.append(int(visible.sum()))
    return (torch.cat(clipped_list, 0), counts, torch.cat(depth_list, 0))


class SetCriterion(nn.Module):
    def __init__(
        self,
        num_classes,
        matcher,
        weight_dict,
        focal_alpha,
        losses,
        inter_losses,
        dn_losses,
        group_num=11,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.inter_losses = inter_losses
        self.dn_losses = dn_losses
        self.focal_alpha = focal_alpha
        self.ddn_loss = DDNLoss()
        self.bce = nn.BCELoss()
        self.bce_noReduce = nn.BCELoss(reduction="none")
        self.group_num = group_num

    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        assert "pred_logits" in outputs
        src_logits = outputs["pred_logits"]
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(
            src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device
        )
        target_classes[idx] = target_classes_o.squeeze().long()
        target_classes_onehot = torch.zeros(
            [src_logits.shape[0], src_logits.shape[1], src_logits.shape[2] + 1],
            dtype=src_logits.dtype,
            layout=src_logits.layout,
            device=src_logits.device,
        )
        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)
        target_classes_onehot = target_classes_onehot[:, :, :-1]
        loss_ce = (
            sigmoid_focal_loss(
                src_logits, target_classes_onehot, num_boxes, alpha=self.focal_alpha, gamma=2
            )
            * src_logits.shape[1]
        )
        losses = {"loss_ce": loss_ce}
        if log:
            losses["class_error"] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
        return losses

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        pred_logits = outputs["pred_logits"]
        device = pred_logits.device
        tgt_lengths = torch.as_tensor([len(v["labels"]) for v in targets], device=device)
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        losses = {"cardinality_error": card_err}
        return losses

    def loss_3dcenter(self, outputs, targets, indices, num_boxes):
        idx = self._get_src_permutation_idx(indices)
        src_3dcenter = outputs["pred_boxes"][:, :, 0:2][idx]
        target_3dcenter = torch.cat(
            [t["boxes_3d"][:, 0:2][i] for t, (_, i) in zip(targets, indices)], dim=0
        )
        loss_3dcenter = F.l1_loss(src_3dcenter, target_3dcenter, reduction="none")
        if "pred_un_bbox" in outputs:
            bbox_log_variance = outputs["pred_un_bbox"][idx]
            center_x = (
                1.4142 * torch.exp(-bbox_log_variance[:, 0]) * loss_3dcenter[:, 0]
                + 1.4142 * torch.exp(-bbox_log_variance[:, 1]) * loss_3dcenter[:, 0]
            )
            center_y = (
                1.4142 * torch.exp(-bbox_log_variance[:, 2]) * loss_3dcenter[:, 1]
                + 1.4142 * torch.exp(-bbox_log_variance[:, 3]) * loss_3dcenter[:, 1]
            )
            loss_3dcenter_un = torch.stack([center_x, center_y], dim=1)
            loss_3dcenter = (loss_3dcenter * 8 + loss_3dcenter_un) * 0.1
        losses = {}
        losses["loss_center"] = loss_3dcenter.sum() / num_boxes
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        assert "pred_boxes" in outputs
        idx = self._get_src_permutation_idx(indices)
        src_2dboxes = outputs["pred_boxes"][:, :, 2:6][idx]
        target_2dboxes = torch.cat(
            [t["boxes_3d"][:, 2:6][i] for t, (_, i) in zip(targets, indices)], dim=0
        )
        loss_bbox = F.l1_loss(src_2dboxes, target_2dboxes, reduction="none")
        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat([t["boxes_3d"][i] for t, (_, i) in zip(targets, indices)], dim=0)
        loss_giou = 1 - torch.diag(
            generalized_box_iou(box_cxcylrtb_to_xyxy(src_boxes), box_cxcylrtb_to_xyxy(target_boxes))
        )
        losses = {}
        if "pred_un_bbox" in outputs:
            bbox_log_variance = outputs["pred_un_bbox"][idx]
            loss_bbox_un = 1.4142 * torch.exp(-bbox_log_variance) * loss_bbox + bbox_log_variance
            loss_bbox = (loss_bbox * 4 + loss_bbox_un) * 0.2
        losses["loss_bbox"] = loss_bbox.sum() / num_boxes
        losses["loss_giou"] = loss_giou.sum() / num_boxes
        return losses

    def loss_depths(self, outputs, targets, indices, num_boxes):
        idx = self._get_src_permutation_idx(indices)
        src_depths = outputs["pred_depth"][idx]
        target_depths = torch.cat([t["depth"][i] for t, (_, i) in zip(targets, indices)], dim=0).squeeze()
        depth_loss = 0
        depth_input, depth_log_variance = (src_depths[:, 0], src_depths[:, 1])
        depth_loss += (
            1.4142 * torch.exp(-depth_log_variance) * torch.abs(depth_input - target_depths)
            + depth_log_variance
        )
        losses = {}
        losses["loss_depth"] = depth_loss.sum() / num_boxes
        return losses

    def loss_dims(self, outputs, targets, indices, num_boxes):
        idx = self._get_src_permutation_idx(indices)
        pred = outputs["pred_3d_dim"][idx]
        gt = torch.cat([t["size_3d"][j] for t, (_, j) in zip(targets, indices)])
        if not pred.numel():
            return {"loss_dim": pred.sum() * 0}
        if not bool((gt > 0).all()):
            raise ValueError("Nonpositive GT dimensions")
        err = (pred - gt).abs()
        normalized = err / gt
        with torch.no_grad():
            den = normalized.mean()
            comp = torch.where(den > 0, err.mean() / den.clamp_min(1e-12), torch.ones_like(den))
        return {"loss_dim": (normalized * comp).sum() / max(float(num_boxes), 1.0)}

    def loss_angles(self, outputs, targets, indices, num_boxes):
        idx = self._get_src_permutation_idx(indices)
        heading_input = outputs["pred_angle"][idx]
        target_heading_cls = torch.cat(
            [t["heading_bin"][i] for t, (_, i) in zip(targets, indices)], dim=0
        )
        target_heading_res = torch.cat(
            [t["heading_res"][i] for t, (_, i) in zip(targets, indices)], dim=0
        )
        heading_input = heading_input.view(-1, 24)
        heading_target_cls = target_heading_cls.view(-1).long()
        heading_target_res = target_heading_res.view(-1)
        heading_input_cls = heading_input[:, 0:12]
        cls_loss = F.cross_entropy(heading_input_cls, heading_target_cls, reduction="none")
        heading_input_res = heading_input[:, 12:24]
        cls_onehot = (
            torch.zeros(heading_target_cls.shape[0], 12)
            .to(targets[0]["labels"].device)
            .scatter_(dim=1, index=heading_target_cls.view(-1, 1), value=1)
        )
        heading_input_res = torch.sum(heading_input_res * cls_onehot, 1)
        reg_loss = F.l1_loss(heading_input_res, heading_target_res, reduction="none")
        angle_loss = cls_loss + reg_loss
        losses = {}
        losses["loss_angle"] = angle_loss.sum() / num_boxes
        return losses

    def loss_depth_map(self, outputs, targets, indices, num_boxes):
        logits = outputs["pred_depth_map_logits"]
        boxes, counts, depths = prepare_dense_depth_targets(logits, targets)
        return {"loss_depth_map": self.ddn_loss(logits, boxes, counts, depths)}

    def loss_region(self, outputs, targets, indices, num_boxes):
        region_probs = outputs["pred_region_prob"]
        gt_region = torch.cat([t["obj_region"].unsqueeze(0) for t in targets], dim=0)
        loss = 0
        losses = dict()
        for region_prob in region_probs:
            gt_region_resized = F.interpolate(
                gt_region.unsqueeze(1).float(),
                size=region_prob.shape[2:],
                mode="bilinear",
                align_corners=True,
            )
            intersection = (region_prob * gt_region_resized).sum()
            total = region_prob.sum() + gt_region_resized.sum()
            dice_coef = (2.0 * intersection + 1) / (total + 1)
            dice_loss = 1 - dice_coef
            loss += dice_loss
        losses["loss_region"] = loss
        return losses

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for src, _ in indices])
        return (batch_idx, src_idx)

    def _get_tgt_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for _, tgt in indices])
        return (batch_idx, tgt_idx)

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            "labels": self.loss_labels,
            "cardinality": self.loss_cardinality,
            "boxes": self.loss_boxes,
            "depths": self.loss_depths,
            "dims": self.loss_dims,
            "angles": self.loss_angles,
            "center": self.loss_3dcenter,
            "depth_map": self.loss_depth_map,
            "region": self.loss_region,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets, mask_dict=None, outputs_dn=None, dn_meta=None):
        group_num = self.group_num if self.training else 1
        num_dn_groups, pad_size = (dn_meta["num_dn_group"], dn_meta["pad_size"])
        assert pad_size % num_dn_groups == 0
        single_pad = pad_size // num_dn_groups
        scalar = num_dn_groups
        dn_pos_idx = []
        for i in range(len(targets)):
            if len(targets[i]["labels"]) > 0:
                t = torch.arange(0, len(targets[i]["labels"]) - 1).long().to(targets[0]["labels"].device)
                t = t.unsqueeze(0).repeat(scalar, 1)
                tgt_idx = t.flatten()
                output_idx = (torch.tensor(range(scalar)) * single_pad).long().to(
                    targets[0]["labels"].device
                ).unsqueeze(1) + t
                output_idx = output_idx.flatten()
            else:
                output_idx = tgt_idx = torch.tensor([]).long().to(targets[0]["labels"].device)
            dn_pos_idx.append((output_idx, tgt_idx))
        indices_dn = dn_pos_idx
        num_boxes = sum(len(t["labels"]) for t in targets) * group_num
        num_boxes = torch.as_tensor(
            [num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device
        )
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()
        losses = {}
        for i, inter_outputs in enumerate(outputs["inter_outputs"]):
            indices = self.matcher(inter_outputs, targets, group_num=group_num)
            for loss in self.inter_losses:
                l_dict = self.get_loss(loss, inter_outputs, targets, indices, num_boxes)
                l_dict = {k + f"_inter_{i}": v for k, v in l_dict.items()}
                losses.update(l_dict)
        if outputs_dn is not None:
            for i, inter_outputs in enumerate(outputs_dn["inter_outputs"]):
                for loss in self.inter_losses:
                    l_dict = self.get_loss(
                        loss, inter_outputs, targets, indices_dn, num_boxes // group_num * scalar
                    )
                    l_dict = {k + f"_inter_{i}_dn": v for k, v in l_dict.items()}
                    losses.update(l_dict)
        outputs_without_aux = {
            k: v for k, v in outputs.items() if k != "aux_outputs" and k != "inter_outputs"
        }
        indices = self.matcher(outputs_without_aux, targets, group_num=group_num)
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))
        if outputs_dn is not None:
            for loss in self.dn_losses:
                l_dict = self.get_loss(
                    loss, outputs_dn, targets, indices_dn, num_boxes // group_num * scalar
                )
                l_dict = {k + "_dn": v for k, v in l_dict.items()}
                losses.update(l_dict)
        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                indices = self.matcher(aux_outputs, targets, group_num=group_num)
                for loss in self.losses:
                    if loss == "depth_map" or loss == "region":
                        continue
                    kwargs = {}
                    if loss == "labels":
                        kwargs = {"log": False}
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)
                    l_dict = {k + f"_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)
            if outputs_dn is not None:
                for i, aux_outputs_dn in enumerate(outputs_dn["aux_outputs"]):
                    for loss in self.dn_losses:
                        kwargs = {}
                        if loss == "labels":
                            kwargs = {"log": False}
                        l_dict = self.get_loss(
                            loss,
                            aux_outputs_dn,
                            targets,
                            indices_dn,
                            num_boxes // group_num * scalar,
                            **kwargs,
                        )
                        l_dict = {k + f"_{i}_dn": v for k, v in l_dict.items()}
                        losses.update(l_dict)
        return losses


def _build(cfg):
    backbone = build_backbone(cfg)
    det2d_transformer = build_det2d_transformer(cfg)
    det3d_transformer = build_det3d_transformer(cfg)
    depth_predictor = DepthPredictor(cfg)
    model = GIC(
        backbone=backbone,
        depth_predictor=depth_predictor,
        det2d_transformer=det2d_transformer,
        det3d_transformer=det3d_transformer,
        num_classes=cfg["num_classes"],
        num_queries=cfg["num_queries"],
        aux_loss=cfg["aux_loss"],
        num_feature_levels=cfg["num_feature_levels"],
        with_box_refine=cfg["with_box_refine"],
        init_box=cfg["init_box"],
        group_num=cfg["group_num"],
        dn=cfg["dn"],
    )
    matcher = build_matcher(cfg)
    weight_dict = {"loss_ce": cfg["cls_loss_coef"], "loss_bbox": cfg["bbox_loss_coef"]}
    weight_dict["loss_giou"] = cfg["giou_loss_coef"]
    weight_dict["loss_dim"] = cfg["dim_loss_coef"]
    weight_dict["loss_angle"] = cfg["angle_loss_coef"]
    weight_dict["loss_depth"] = cfg["depth_loss_coef"]
    weight_dict["loss_center"] = cfg["3dcenter_loss_coef"]
    weight_dict["loss_depth_map"] = cfg["depth_map_loss_coef"]
    weight_dict["loss_region"] = cfg["region_loss_coef"]
    if cfg["aux_loss"]:
        aux_weight_dict = {}
        for i in range(cfg["dec_layers"] - 1):
            aux_weight_dict.update({k + f"_{i}": v for k, v in weight_dict.items()})
            aux_weight_dict.update({k + f"_{i}_dn": v for k, v in weight_dict.items()})
        aux_weight_dict.update({k + "_enc": v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)
    inter_weight_dict = {}
    inter_keys = ["loss_ce", "loss_bbox", "loss_center", "loss_giou", "loss_bbox_un"]
    layers = cfg["dec_layers"]
    for i in range(layers):
        inter_weight_dict.update(
            {k + f"_inter_{i}": v for k, v in weight_dict.items() if k in inter_keys}
        )
        inter_weight_dict.update(
            {k + f"_inter_{i}_dn": v for k, v in weight_dict.items() if k in inter_keys}
        )
    weight_dict.update(inter_weight_dict)
    weight_dict["loss_ce_dn"] = cfg["cls_loss_coef"]
    weight_dict["loss_bbox_dn"] = cfg["bbox_loss_coef"]
    weight_dict["loss_giou_dn"] = cfg["giou_loss_coef"]
    weight_dict["loss_dim_dn"] = cfg["dim_loss_coef"]
    weight_dict["loss_angle_dn"] = cfg["angle_loss_coef"]
    weight_dict["loss_depth_dn"] = cfg["depth_loss_coef"]
    weight_dict["loss_center_dn"] = cfg["3dcenter_loss_coef"]
    inter_losses = ["labels", "boxes", "center"]
    dn_losses = ["depths", "labels", "boxes", "center"]
    losses = [
        "labels",
        "boxes",
        "cardinality",
        "depths",
        "dims",
        "angles",
        "center",
        "depth_map",
        "region",
    ]
    criterion = SetCriterion(
        cfg["num_classes"],
        matcher=matcher,
        weight_dict=weight_dict,
        focal_alpha=cfg["focal_alpha"],
        losses=losses,
        inter_losses=inter_losses,
        dn_losses=dn_losses,
        group_num=cfg["group_num"],
    )
    return (model, criterion)


# KITTI input shared by training, validation and test.


def split_ids(split):
    """The validation set is the complement of the training set among labeled frames."""
    if split == "test":
        return list(range(7518))
    if split not in ("train", "val"):
        raise ValueError("Expected train, val or test")
    ids = [int(line) for line in Path(__file__).with_name("train_ids.txt").read_text().splitlines()]
    selected = set(ids)
    if len(ids) != 3712 or len(selected) != len(ids) or not selected.issubset(range(7481)):
        raise ValueError("Invalid KITTI training IDs")
    return ids if split == "train" else [i for i in range(7481) if i not in selected]


def kitti_dir(root, folder, split):
    """Accept either the extracted KITTI downloads or a merged object dataset."""
    part = "testing" if split == "test" else "training"
    root = Path(root)
    for base in (root / ("data_object_" + folder), root):
        path = base / part / folder
        if path.is_dir():
            return path
    raise FileNotFoundError(f"Missing {part}/{folder} under {root}")


def calibration(path):
    for line in path.read_text().splitlines():
        if line.startswith("P2:"):
            P = np.asarray(line.split()[1:], dtype=np.float32).reshape(3, 4)
            if not np.isfinite(P).all() or min(P[0, 0], P[1, 1]) <= 0:
                raise ValueError(f"Invalid P2 in {path}")
            return P
    raise ValueError(f"Missing P2 in {path}")


def preprocess(image, center=None, crop_width=None):
    """Resize using the detector's width-based affine and preserve the pixel transform."""
    if center is None:
        center = np.asarray(image.size) / 2.0
    width = crop_width if crop_width is not None else image.width
    a = np.array([center, center + [0.0, -width / 2]], np.float32)
    delta = a[0] - a[1]
    src = np.vstack([a, a[1] + np.array([-delta[1], delta[0]], np.float32)])
    dst = np.array([[640, 192], [640, -448], [0, -448]], np.float32)
    affine = cv2.getAffineTransform(src, dst)
    inverse = cv2.getAffineTransform(dst, src)
    warped = image.transform(
        (1280, 384), Image.Transform.AFFINE, tuple(inverse.ravel()), Image.Resampling.BILINEAR
    )
    x = np.asarray(warped, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    A = np.eye(3, dtype=np.float32)
    A[:2] = affine
    return ((x - mean) / std).transpose(2, 0, 1), A, affine
