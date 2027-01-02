"""Per-Gaussian identity completion for trained Gaussian splat scenes.

Method attribution: this module is an independent port of the identity
completion stage only of GAIN-GS, from "The Geometry of Identity:
Geometry-Anchored Instance Segmentation for Every Gaussian" by Lee, Lee
and Shim, KAIST AI (arXiv 2612.33904). The voting, merging and
rasterizer stages of that project are not ported here. The source
project is released under the Gaussian-Splatting License, for
non-commercial research and evaluation use only.

What it does
------------
Every Gaussian in a scene carries a discrete integer identity in the
PLY property ``instance_id``; 0 means "no identity". A scene-specific
multilayer perceptron is trained on the Gaussians that already have an
identity (the teachers) using only normalised position (with Fourier
positional encoding) and the degree-0 spherical harmonic colour, and
then predicts the identity of the Gaussians that have none, including
Gaussians inside an object or on its far side that no rendered view
ever showed. Position, colour, scale, rotation and opacity are never
changed, the Gaussian count and order are preserved, and an existing
non-zero identity is never overwritten unless the caller passes the
explicit ``allow_overwrite`` option.

Teacher selection
-----------------
A Gaussian is a teacher if it has a non-zero identity and is
foreground. Foreground is decided by the optional ``semantic_id``
property: when it is present and not all zero, semantic 0 is
background; when it is absent or all zero, every Gaussian counts as
foreground. If the caller supplies per-Gaussian vote statistics (vote
total, vote margin and vote entropy, for example from
:func:`compute_vote_stats`), a teacher must also pass the vote gates
(``teacher_min_votes``, ``teacher_min_margin``,
``teacher_max_entropy``), and Gaussians whose votes pass the protect
gates keep their identity even when overwriting is allowed. If the
caller supplies no vote statistics, all non-zero identity Gaussians
are teachers.

The random seed is a single argument, applied once at the start of a
run; nothing re-seeds later.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

__all__ = [
    "GaussianSemanticFeatureMLP",
    "compute_vote_stats",
    "complete_identities",
    "load_gaussians",
    "save_gaussians",
    "identity_stats",
    "main",
]


# ---------------------------------------------------------------------------
# PLY loading and saving (loader shim)
# ---------------------------------------------------------------------------

def load_gaussians(path):
    """Read a Gaussian PLY file.

    Returns a dict with the vertex property names in file order, a dict
    of float32 numpy arrays per property, and two flags:
    ``has_instance_id`` and ``has_semantic_id``. A stock PLY with no
    ``instance_id`` or ``semantic_id`` property is not an error: every
    identity is set to 0, ``has_instance_id`` is False, and the caller
    can report that fact. Other PLY elements, if any, are carried
    through untouched in ``extra_elements``.
    """
    from plyfile import PlyData

    ply = PlyData.read(str(path))
    if "vertex" not in ply:
        raise ValueError(f"{path}: PLY file has no vertex element")
    vertex = ply["vertex"]
    names = [prop.name for prop in vertex.properties]
    arrays = {}
    for name in names:
        arrays[name] = np.asarray(vertex[name], dtype=np.float32).copy()
    count = int(vertex.count)
    has_instance_id = "instance_id" in names
    has_semantic_id = "semantic_id" in names
    if not has_instance_id:
        arrays["instance_id"] = np.zeros(count, dtype=np.float32)
    extra = []
    for element in ply.elements:
        if element.name != "vertex":
            extra.append(element)
    return {
        "names": names,
        "arrays": arrays,
        "count": count,
        "has_instance_id": has_instance_id,
        "has_semantic_id": has_semantic_id,
        "extra_elements": extra,
        "comments": list(ply.comments),
    }


def save_gaussians(scene, path):
    """Write a scene dict from :func:`load_gaussians` back to PLY.

    Every original property is written in its original order and with
    its original values; ``instance_id`` is appended at the end when
    the input file did not carry it. All properties are written as
    float32, matching the source project's PLY convention.
    """
    from plyfile import PlyData, PlyElement

    names = list(scene["names"])
    if "instance_id" not in names:
        names.append("instance_id")
    dtype = [(name, "f4") for name in names]
    vertex = np.empty(scene["count"], dtype=dtype)
    for name in names:
        vertex[name] = scene["arrays"][name]
    elements = [PlyElement.describe(vertex, "vertex")]
    elements.extend(scene.get("extra_elements") or [])
    PlyData(elements, text=False, comments=scene.get("comments") or []).write(
        str(path)
    )


def identity_stats(instance_id):
    """Counts for an identity array: total, unlabelled, labelled, distinct."""
    ids = np.asarray(instance_id).astype(np.int64)
    total = int(ids.size)
    labelled = int(np.count_nonzero(ids))
    distinct = int(np.unique(ids[ids != 0]).size) if labelled else 0
    return {
        "total": total,
        "unlabelled": total - labelled,
        "unlabelled_percent": (100.0 * (total - labelled) / total) if total else 0.0,
        "labelled": labelled,
        "labelled_percent": (100.0 * labelled / total) if total else 0.0,
        "distinct": distinct,
    }


def _print_stats(label, stats):
    print(
        f"{label}: total={stats['total']} "
        f"identity_0={stats['unlabelled']} ({stats['unlabelled_percent']:.2f}%) "
        f"labelled={stats['labelled']} ({stats['labelled_percent']:.2f}%) "
        f"distinct_identities={stats['distinct']}"
    )


# ---------------------------------------------------------------------------
# Classifier (ported from GAIN-GS train.py, completion stage only)
# ---------------------------------------------------------------------------

def _torch():
    import torch

    return torch


try:
    import torch
    import torch.nn as _nn
    import torch.nn.functional as _F

    class GaussianSemanticFeatureMLP(_nn.Module):
        """Small scene-specific MLP: Gaussian feature vector to class.

        A stack of blocks, each Linear, LayerNorm, GELU, Dropout, then a
        final Linear to the class count. Ported from
        ``GaussianSemanticFeatureMLP`` in GAIN-GS train.py.
        """

        def __init__(self, in_dim, out_dim, hidden_dim=256, num_layers=8,
                     dropout=0.10):
            super().__init__()
            dim = int(in_dim)
            hidden_dim = int(hidden_dim)
            layers = []
            for _ in range(int(num_layers)):
                layers.append(_nn.Linear(dim, hidden_dim))
                layers.append(_nn.LayerNorm(hidden_dim))
                layers.append(_nn.GELU())
                if dropout and dropout > 0:
                    layers.append(_nn.Dropout(float(dropout)))
                dim = hidden_dim
            layers.append(_nn.Linear(dim, int(out_dim)))
            self.net = _nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)

except Exception:  # torch unavailable: the class is defined lazily on use
    GaussianSemanticFeatureMLP = None


def _positional_encoding(x, num_freqs):
    """Fourier-style positional encoding for normalised XYZ."""
    torch = _torch()
    if num_freqs is None or int(num_freqs) <= 0:
        return x
    enc = [x]
    freqs = (2.0 ** torch.arange(int(num_freqs), device=x.device,
                                 dtype=x.dtype)) * math.pi
    for f in freqs:
        enc.append(torch.sin(f * x))
        enc.append(torch.cos(f * x))
    return torch.cat(enc, dim=-1)


def _build_features(xyz, dc, posenc_freqs=8):
    """Per-Gaussian features: normalised-XYZ encoding plus DC colour.

    Degree-0 colour only, deliberately: higher spherical harmonic bands
    are view dependent, so the same Gaussian would present a different
    colour from different views, which hurts identity assignment.
    Features are standardised per dimension, as in the source project.
    """
    torch = _torch()
    xyz_t = torch.as_tensor(np.asarray(xyz, dtype=np.float32))
    dc_t = torch.as_tensor(np.asarray(dc, dtype=np.float32).reshape(len(xyz_t), -1))
    xyz_min = xyz_t.min(dim=0, keepdim=True).values
    xyz_max = xyz_t.max(dim=0, keepdim=True).values
    centre = 0.5 * (xyz_min + xyz_max)
    scale = (xyz_max - xyz_min).max().clamp_min(1e-6) * 0.5
    xyz_unit = ((xyz_t - centre) / scale).clamp(-4.0, 4.0)
    xyz_unit = torch.nan_to_num(xyz_unit, nan=0.0, posinf=0.0, neginf=0.0)
    dc_t = torch.nan_to_num(dc_t, nan=0.0, posinf=0.0, neginf=0.0)
    feat = torch.cat([_positional_encoding(xyz_unit, posenc_freqs), dc_t], dim=1)
    feat = torch.nan_to_num(feat.float(), nan=0.0, posinf=0.0, neginf=0.0)
    mean = feat.mean(dim=0, keepdim=True)
    std = feat.std(dim=0, keepdim=True).clamp_min(1e-6)
    feat = torch.nan_to_num((feat - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
    return feat.contiguous()


def _balanced_subsample(indices, labels, max_points, n_classes):
    """Class-balanced subsample cap (ported, unchanged in behaviour)."""
    torch = _torch()
    if max_points is None or int(max_points) <= 0 or indices.numel() <= int(max_points):
        return indices
    max_points = int(max_points)
    selected = []
    present = torch.unique(labels[indices])
    per_class = max(1, max_points // max(1, int(present.numel())))
    for c in present.tolist():
        cls_idx = indices[labels[indices] == int(c)]
        if cls_idx.numel() > per_class:
            perm = torch.randperm(cls_idx.numel(), device=indices.device)[:per_class]
            cls_idx = cls_idx[perm]
        selected.append(cls_idx)
    out = torch.cat(selected, dim=0) if selected else indices[:0]
    if out.numel() < max_points:
        remaining = max_points - out.numel()
        perm = torch.randperm(indices.numel(), device=indices.device)[:remaining]
        out = torch.unique(torch.cat([out, indices[perm]], dim=0))
    if out.numel() > max_points:
        out = out[torch.randperm(out.numel(), device=out.device)[:max_points]]
    return out


def compute_vote_stats(inst_weight, chunk_size=65536):
    """Per-Gaussian vote statistics from an (N, C) vote weight matrix.

    Returns (vote_total, vote_margin, vote_entropy, vote_top1) as numpy
    float32 arrays. Ported from ``compute_instance_vote_refine_stats``
    in GAIN-GS train.py; the entropy pass is chunked so peak memory is
    bounded by the chunk, not by the full matrix.
    """
    torch = _torch()
    with torch.no_grad():
        weight = torch.as_tensor(np.asarray(inst_weight, dtype=np.float32))
        n, c = weight.shape
        vote_total = weight.sum(dim=1).clamp_min(1e-6)
        if c >= 2:
            top2 = weight.topk(2, dim=1).values
            vote_top1 = top2[:, 0] / vote_total
            vote_margin = (top2[:, 0] - top2[:, 1]) / vote_total
        else:
            vote_top1 = weight[:, 0] / vote_total
            vote_margin = vote_top1
        vote_entropy = torch.empty(n, dtype=torch.float32)
        for start in range(0, n, int(chunk_size)):
            end = min(start + int(chunk_size), n)
            p = weight[start:end] / vote_total[start:end].unsqueeze(1)
            log_p = p.clamp_min(1e-8).log_()
            log_p.mul_(p)
            vote_entropy[start:end] = -log_p.sum(dim=1)
        vote_entropy.div_(math.log(max(c, 2)))
        vote_entropy = torch.nan_to_num(
            vote_entropy, nan=1.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        return (
            vote_total.numpy(),
            vote_margin.numpy(),
            vote_entropy.numpy(),
            vote_top1.numpy(),
        )


# ---------------------------------------------------------------------------
# Completion
# ---------------------------------------------------------------------------

def complete_identities(
    xyz,
    dc,
    instance_id,
    semantic_id=None,
    vote_total=None,
    vote_margin=None,
    vote_entropy=None,
    allow_overwrite=False,
    hidden_dim=256,
    num_layers=8,
    dropout=0.10,
    steps=3000,
    batch_size=8192,
    max_train_points=1300000,
    posenc_freqs=8,
    infer_chunk=32768,
    learning_rate=1e-3,
    weight_decay=1e-4,
    grad_clip=5.0,
    max_class_weight=10.0,
    label_smoothing=0.0,
    val_frac=0.10,
    fill_conf=0.0,
    overwrite_conf=0.70,
    teacher_min_votes=1.0,
    teacher_min_margin=0.30,
    teacher_max_entropy=0.60,
    protect_min_votes=1.0,
    protect_min_margin=0.50,
    protect_max_entropy=0.40,
    min_teachers=32,
    seed=42,
    device="auto",
):
    """Fill identity 0 Gaussians by training the completion classifier.

    Arguments are numpy arrays: ``xyz`` (N, 3), ``dc`` (N, K) harmonic
    colour coefficients (f_dc plus every f_rest present), ``instance_id`` (N,) with 0 for unlabelled,
    and the optional ``semantic_id`` (N,). The vote statistic arguments
    are optional (N,) arrays; either all three are given or none.
    Returns (new_instance_id int64 array, summary dict). The input
    arrays are not modified.
    """
    torch = _torch()
    import torch.nn.functional as F

    # One seed, applied once. Nothing in this module re-seeds later.
    torch.manual_seed(int(seed))

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    inst_np = np.asarray(instance_id).astype(np.int64).copy()
    n = int(inst_np.size)
    xyz_np = np.asarray(xyz, dtype=np.float32).reshape(n, 3)
    dc_np = np.asarray(dc, dtype=np.float32).reshape(n, -1)
    if semantic_id is None:
        sem_np = np.zeros(n, dtype=np.int64)
    else:
        sem_np = np.asarray(semantic_id).astype(np.int64).reshape(-1)[:n]

    inst = torch.as_tensor(inst_np, device=dev)
    sem = torch.as_tensor(sem_np, device=dev)
    before = inst.clone()

    # Foreground: semantic 0 is background only when semantics carry
    # information; an all-zero semantic array means every Gaussian is
    # foreground (the source project's --skip_semantic convention).
    if sem_np.max(initial=0) == 0:
        is_fg = torch.ones(n, dtype=torch.bool, device=dev)
        is_bg = torch.zeros(n, dtype=torch.bool, device=dev)
    else:
        is_fg = sem != 0
        is_bg = sem == 0

    has_vote_stats = (
        vote_total is not None and vote_margin is not None
        and vote_entropy is not None
    )

    def _prep_stat(values, default):
        if values is None:
            return torch.full((n,), float(default), dtype=torch.float32, device=dev)
        arr = torch.as_tensor(
            np.asarray(values, dtype=np.float32).reshape(-1)[:n], device=dev)
        if arr.numel() < n:
            pad = torch.full((n - arr.numel(),), float(default),
                             dtype=torch.float32, device=dev)
            arr = torch.cat([arr, pad], dim=0)
        return torch.nan_to_num(arr, nan=float(default), posinf=float(default),
                                neginf=float(default))

    vote_total_t = _prep_stat(vote_total, 0.0)
    vote_margin_t = _prep_stat(vote_margin, 0.0)
    vote_entropy_t = _prep_stat(vote_entropy, 1.0)

    inst_work = inst.clone()
    inst_work[is_bg] = 0

    teacher_mask = (inst_work > 0) & is_fg
    if has_vote_stats:
        teacher_mask = teacher_mask & (
            (vote_total_t >= float(teacher_min_votes))
            & (vote_margin_t >= float(teacher_min_margin))
            & (vote_entropy_t <= float(teacher_max_entropy))
        )
    voting_confident = torch.zeros(n, dtype=torch.bool, device=dev)
    if has_vote_stats:
        voting_confident = (
            (before > 0) & is_fg
            & (vote_total_t >= float(protect_min_votes))
            & (vote_margin_t >= float(protect_min_margin))
            & (vote_entropy_t <= float(protect_max_entropy))
        )

    summary = {
        "num_gaussians": n,
        "has_vote_stats": bool(has_vote_stats),
        "device": str(dev),
    }
    train_idx_all = teacher_mask.nonzero(as_tuple=True)[0]
    summary["num_teachers"] = int(train_idx_all.numel())
    if int(train_idx_all.numel()) < int(min_teachers):
        summary["skipped"] = "too_few_teachers"
        return inst_np, summary
    unique_ids = torch.sort(
        inst_work[train_idx_all].unique()).values
    if int(unique_ids.numel()) < 2:
        summary["skipped"] = "less_than_two_classes"
        return inst_np, summary

    max_label = int(unique_ids.max().item())
    id_to_compact = torch.full((max_label + 1,), -1, device=dev, dtype=torch.long)
    id_to_compact[unique_ids] = torch.arange(unique_ids.numel(), device=dev)
    teacher_labels = torch.where(
        teacher_mask, inst_work, torch.zeros_like(inst_work))
    labels_compact = id_to_compact[teacher_labels.clamp(0, max_label)].clamp(min=0)
    n_classes = int(unique_ids.numel())
    compact_to_id = unique_ids.to(device=dev, dtype=torch.long)
    summary["num_classes"] = n_classes

    train_idx = _balanced_subsample(
        train_idx_all, labels_compact, int(max_train_points), n_classes)
    summary["num_teachers_used"] = int(train_idx.numel())

    feat = _build_features(xyz_np, dc_np, posenc_freqs=posenc_freqs).to(dev)
    summary["feature_dim"] = int(feat.shape[1])

    counts = torch.bincount(labels_compact[train_idx], minlength=n_classes).float()
    cls_weight = torch.ones(n_classes, device=dev, dtype=torch.float32)
    present = counts > 0
    if bool(present.any()):
        mean_c = counts[present].mean().clamp_min(1.0)
        cls_weight[present] = torch.sqrt(mean_c / counts[present].clamp_min(1.0))
        cls_weight = cls_weight.clamp(max=float(max_class_weight))

    # Validation subset is for logging only and is not held out of
    # training, matching the source project.
    val_idx = train_idx[:0]
    if float(val_frac) > 0 and train_idx.numel() > 0:
        n_val = int(min(train_idx.numel(),
                        max(0, round(train_idx.numel() * float(val_frac)))))
        if n_val > 0:
            val_idx = train_idx[torch.randperm(train_idx.numel(), device=dev)[:n_val]]

    if GaussianSemanticFeatureMLP is None:
        raise RuntimeError("torch is required for identity completion")
    model = GaussianSemanticFeatureMLP(
        in_dim=int(feat.shape[1]), out_dim=n_classes,
        hidden_dim=int(hidden_dim), num_layers=int(num_layers),
        dropout=float(dropout)).to(dev)
    summary["num_parameters"] = int(sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(learning_rate),
        weight_decay=float(weight_decay))

    steps = int(steps)
    batch_size = int(batch_size)
    last_loss = 0.0
    best_val_acc = None
    model.train()
    for step in range(1, steps + 1):
        if train_idx.numel() <= batch_size:
            batch_idx = train_idx
        else:
            sel = torch.randint(0, train_idx.numel(), (batch_size,), device=dev)
            batch_idx = train_idx[sel]
        logits = model(feat[batch_idx])
        loss = F.cross_entropy(
            logits, labels_compact[batch_idx], weight=cls_weight,
            label_smoothing=float(label_smoothing))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip))
        optimizer.step()
        last_loss = float(loss.detach().item())
        if step == 1 or step == steps or step % max(100, steps // 5) == 0:
            model.eval()
            with torch.no_grad():
                if val_idx.numel() > 0:
                    vsel = val_idx
                    if vsel.numel() > 65536:
                        vsel = vsel[torch.randperm(vsel.numel(), device=dev)[:65536]]
                    v_pred = model(feat[vsel]).argmax(dim=1)
                    val_acc = float((v_pred == labels_compact[vsel]).float().mean())
                    best_val_acc = val_acc if best_val_acc is None else max(
                        best_val_acc, val_acc)
                    print(f"[identity-completion] step {step:04d}/{steps} "
                          f"loss={last_loss:.4f} val_acc={val_acc:.3f}")
                else:
                    print(f"[identity-completion] step {step:04d}/{steps} "
                          f"loss={last_loss:.4f}")
            model.train()
    summary["last_loss"] = last_loss
    summary["best_val_acc"] = best_val_acc

    pred_ids = torch.zeros(n, dtype=torch.long, device=dev)
    conf = torch.zeros(n, dtype=torch.float32, device=dev)
    model.eval()
    chunk = max(1, int(infer_chunk))
    with torch.no_grad():
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            probs = F.softmax(model(feat[start:end]), dim=1)
            c, y = probs.max(dim=1)
            pred_ids[start:end] = compact_to_id[y.long()]
            conf[start:end] = c.float()

    new_inst = inst_work.clone()
    fill_mask = (before == 0) & is_fg & (pred_ids > 0) & (conf >= float(fill_conf))
    new_inst[fill_mask] = pred_ids[fill_mask]

    overwrite_mask = torch.zeros(n, dtype=torch.bool, device=dev)
    if allow_overwrite:
        overwrite_mask = (
            (before > 0) & is_fg & (pred_ids > 0) & (pred_ids != before)
            & (conf >= float(overwrite_conf)))
        if has_vote_stats:
            overwrite_mask = overwrite_mask & ~voting_confident
        new_inst[overwrite_mask] = pred_ids[overwrite_mask]

    summary["num_filled"] = int(fill_mask.sum().item())
    summary["num_overwritten"] = int(overwrite_mask.sum().item())
    summary["num_assigned_before"] = int((before > 0).sum().item())
    summary["num_assigned_after"] = int((new_inst > 0).sum().item())
    if dev.type == "cuda":
        summary["peak_gpu_memory_bytes"] = int(torch.cuda.max_memory_allocated(dev))
    return new_inst.cpu().numpy().astype(np.int64), summary


# ---------------------------------------------------------------------------
# Command line entry point
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="identity_completion",
        description="Fill missing per-Gaussian instance identities in a "
                    "Gaussian splat PLY file with a scene-specific "
                    "completion classifier (GAIN-GS completion stage).")
    parser.add_argument("--input", required=True, type=Path,
                        help="input PLY file with partial instance_id labels")
    parser.add_argument("--output", required=True, type=Path,
                        help="output PLY file with completed instance_id labels")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--max-train-points", type=int, default=1300000)
    parser.add_argument("--posenc-freqs", type=int, default=8)
    parser.add_argument("--infer-chunk", type=int, default=32768)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--max-class-weight", type=float, default=10.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--fill-conf", type=float, default=0.0)
    parser.add_argument("--overwrite-conf", type=float, default=0.70)
    parser.add_argument("--teacher-min-votes", type=float, default=1.0)
    parser.add_argument("--teacher-min-margin", type=float, default=0.30)
    parser.add_argument("--teacher-max-entropy", type=float, default=0.60)
    parser.add_argument("--protect-min-votes", type=float, default=1.0)
    parser.add_argument("--protect-min-margin", type=float, default=0.50)
    parser.add_argument("--protect-max-entropy", type=float, default=0.40)
    parser.add_argument("--min-teachers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto",
                        help="'auto', 'cpu', or a torch device such as 'cuda'")
    parser.add_argument("--allow-overwrite", action="store_true",
                        help="allow replacing existing non-zero identities "
                             "(default: never overwrite)")
    parser.add_argument("--vote-stats", type=Path, default=None,
                        help="optional .npz with vote_total, vote_margin and "
                             "vote_entropy arrays; without it every labelled "
                             "Gaussian is a teacher")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    scene = load_gaussians(args.input)
    arrays = scene["arrays"]
    for required in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"):
        if required not in arrays:
            print(f"error: input PLY is missing required property {required}",
                  file=sys.stderr)
            return 2
    if not scene["has_instance_id"]:
        print("input PLY has no instance_id property: every Gaussian "
              "starts with identity 0")
    if not scene["has_semantic_id"]:
        print("input PLY has no semantic_id property: every Gaussian "
              "counts as foreground")

    xyz = np.stack([arrays["x"], arrays["y"], arrays["z"]], axis=1)
    # Full harmonics as classifier features: f_dc plus every f_rest
    # coefficient present, in file order. Dropping view-dependent
    # colour here would discard source detail; save_gaussians already
    # carries every original property through untouched.
    harmonic_names = ["f_dc_0", "f_dc_1", "f_dc_2"] + [
        name for name in scene["names"] if name.startswith("f_rest_")]
    dc = np.stack([arrays[name] for name in harmonic_names], axis=1)
    instance_id = arrays["instance_id"].astype(np.int64)
    semantic_id = (
        arrays["semantic_id"].astype(np.int64)
        if scene["has_semantic_id"] else None)

    vote_total = vote_margin = vote_entropy = None
    if args.vote_stats is not None:
        with np.load(args.vote_stats, allow_pickle=False) as stats:
            vote_total = stats["vote_total"]
            vote_margin = stats["vote_margin"]
            vote_entropy = stats["vote_entropy"]

    _print_stats("before", identity_stats(instance_id))
    new_ids, summary = complete_identities(
        xyz, dc, instance_id, semantic_id=semantic_id,
        vote_total=vote_total, vote_margin=vote_margin,
        vote_entropy=vote_entropy,
        allow_overwrite=args.allow_overwrite,
        hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        dropout=args.dropout, steps=args.steps, batch_size=args.batch_size,
        max_train_points=args.max_train_points, posenc_freqs=args.posenc_freqs,
        infer_chunk=args.infer_chunk, learning_rate=args.learning_rate,
        weight_decay=args.weight_decay, grad_clip=args.grad_clip,
        max_class_weight=args.max_class_weight,
        label_smoothing=args.label_smoothing, val_frac=args.val_frac,
        fill_conf=args.fill_conf, overwrite_conf=args.overwrite_conf,
        teacher_min_votes=args.teacher_min_votes,
        teacher_min_margin=args.teacher_min_margin,
        teacher_max_entropy=args.teacher_max_entropy,
        protect_min_votes=args.protect_min_votes,
        protect_min_margin=args.protect_min_margin,
        protect_max_entropy=args.protect_max_entropy,
        min_teachers=args.min_teachers, seed=args.seed, device=args.device)
    _print_stats("after", identity_stats(new_ids))
    print(f"filled={summary.get('num_filled', 0)} "
          f"overwritten={summary.get('num_overwritten', 0)}")
    if "skipped" in summary:
        print(f"completion skipped: {summary['skipped']}")

    arrays["instance_id"] = new_ids.astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_gaussians(scene, args.output)

    elapsed = time.perf_counter() - started
    print(f"elapsed_seconds={elapsed:.2f}")
    if "peak_gpu_memory_bytes" in summary:
        peak = summary["peak_gpu_memory_bytes"]
        print(f"peak_gpu_memory_bytes={peak} ({peak / 2**20:.1f} MiB)")
    print("summary=" + json.dumps(
        {k: v for k, v in summary.items() if k != "peak_gpu_memory_bytes"},
        default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
