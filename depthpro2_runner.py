"""Depth Pro 2 runner: adapter depth bundles plus validation gating.

Runs the shared Depth Pro 2 adapter over a folder of scene images and
writes the result in this repository's saved-intermediates format (the
same layout the TSDF stage writes under a run's ``depths/`` folder):
one ``.depth.npy`` / ``.sky.npy`` pair per view and an ``index.json``.
Depth is float32 metres; the sky mask is boolean, true where depth is
not finite.

The bundle can then be gated against splat-rendered depth through
:mod:`depth_validation_gating`, in the two restricted roles that
monocular depth is allowed in this pipeline:

- validation: cross-check splat depth on high-opacity pixels and flag
  likely floaters;
- gated fill: fill only pixels whose splat opacity is below 0.5,
  where the Depth Pro 2 depth is inside the scene range and the pixel
  is not sky, under ONE global scale reconciled across all views.

Splat-rendered depth stays the primary TSDF fusion source wherever it
covers a pixel. Depth Pro 2 supplies no confidence map, so confidence
is 1.0 where its depth is finite and positive and 0.0 elsewhere; its
validity map is the same finite-and-positive mask, and the adapter sky
mask is passed to the gating unchanged.

The adapter is an optional dependency (the ``depthpro2`` extra in
``pyproject.toml``), pinned to one commit of the shared adapter
repository. It is imported lazily, so importing this module and
running the tests requires neither the adapter, nor the upstream
Depth Pro 2 package, nor any model weights. No adapter or upstream
code is stored in this repository, and no weights are stored here
either; weights download at run time on the first real run. The
Depth Pro 2 model weights are licensed for research purposes only.
Model tiers are allowlisted in this module (``MODEL_TIERS``): each
tier names the checkpoint file the pinned upstream downloads, and
the default tier's checkpoint SHA-256, measured from the downloaded
weights, is pinned and verified whenever that file is present in
the torch hub cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

ADAPTER_COMMIT = "1f3833f2aa58ab507235d89ab7228fc43a8b43a6"
ADAPTER_DEPENDENCY = (
    "depth-pro-2-adapter @ git+https://github.com/coresapian/depth-pro-2-adapter@"
    + ADAPTER_COMMIT
)
INSTALL_MESSAGE = (
    "The Depth Pro 2 runner needs the shared adapter, which is not "
    "installed. Install this repository's optional dependency: "
    "pip install -e \".[depthpro2]\" "
    f"(which installs {ADAPTER_DEPENDENCY}; that repository is "
    "private, so the machine needs GitHub access to the coresapian "
    "organization, by SSH key or token). Real model runs also need "
    "the adapter's upstream extra: pip install "
    "\"depth-pro-2-adapter[upstream] @ "
    "git+https://github.com/coresapian/depth-pro-2-adapter@"
    f"{ADAPTER_COMMIT}\" (the upstream package is pinned inside the "
    "adapter). The gating stage's OpenCV dependency is included in "
    "the depthpro2 extra. Model weights download at run time from "
    "Apple's content delivery network (no credential needed) or the "
    "public Hugging Face repository apple/DepthPro2 (set HF_TOKEN "
    "only if your Hugging Face setup requires authentication); no "
    "weights are stored in this repository."
)

DEFAULT_MODEL = "depthpro2-s"
DEPTH_SOURCE = "depth-pro-2"

# The upstream model tiers (presets in the pinned upstream package),
# each with the checkpoint file that tier downloads. The SHA-256 is
# pinned where it has been measured from the downloaded weights in
# this project (currently the default tier and the shared focal
# checkpoint); a tier without a pinned hash records its checkpoint
# identity in the bundle index and is verified once a hash is added.
MODEL_TIERS = {
    "depthpro2-s": {
        "checkpoint": "depthpro2-s-bgcc6f8bg3.pt",
        "checkpoint_sha256": "23ce46c7b39678e2e9d6983fbcfa2366e0f691ffedc300f6cb3efa082f2fc590",
    },
    "depthpro2-b": {"checkpoint": "depthpro2-b-xb7m9egktw.pt", "checkpoint_sha256": None},
    "depthpro2-l": {"checkpoint": "depthpro2-l-tegstu7fim.pt", "checkpoint_sha256": None},
    "depthpro2-h": {"checkpoint": "depthpro2-h-eivtm5w7m5.pt", "checkpoint_sha256": None},
}
FOV_CHECKPOINT = "depthpro2-fov-ew55zg4kq7.pt"
FOV_CHECKPOINT_SHA256 = "37fd480f30883879bfed412716fc26e6f5fdd1dbc22fe7a3e37fa659a0a817c4"

# Bundle sanity caps: a depth or sky array is one image, and a
# bundle is one scene's views.
MAX_BUNDLE_PIXELS = 67_108_864
MAX_BUNDLE_VIEWS = 10_000
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def load_adapter(adapter_module=None):
    """Return the shared adapter module, importing it lazily.

    A caller (in practice, a test) may pass a module object to use
    instead of the installed package. A missing package raises
    RuntimeError with the install command.
    """
    if adapter_module is not None:
        return adapter_module
    try:
        import depth_pro_2_adapter
    except ImportError as exc:
        raise RuntimeError(INSTALL_MESSAGE) from exc
    return depth_pro_2_adapter


def _checked_bundle_array(array, label: str) -> np.ndarray:
    """Validate one bundle array: 2D, non-empty, under the pixel cap."""
    array = np.asarray(array)
    if array.ndim != 2:
        raise ValueError(f"Bundle {label} must be a 2D array, got shape {array.shape}.")
    if array.size == 0 or array.size > MAX_BUNDLE_PIXELS:
        raise ValueError(f"Bundle {label} has an implausible size {array.shape}.")
    return array


def _load_contained(base, name: str, label: str) -> np.ndarray:
    """Load one array file named by a bundle index.

    The name comes from the index, which is data: it must resolve
    inside the bundle folder (a crafted index must not be able to
    point a load anywhere on disk), and the load never unpickles.
    """
    base = Path(base).resolve()
    target = (base / name).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"Bundle {label} file {name!r} escapes its folder.")
    return _checked_bundle_array(np.load(target, allow_pickle=False), label)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _weights_provenance(model_name: str) -> dict:
    """The weights identity for one tier, verified when possible.

    The upstream downloads each tier's checkpoint into the torch
    hub cache. When a pinned SHA-256 exists and that file is
    present, it is checked: a mismatch refuses the run. When the
    file or torch is absent, the identity is recorded unverified.
    """
    tier = MODEL_TIERS[model_name]
    info = {
        "checkpoint": tier["checkpoint"],
        "checkpoint_sha256": tier["checkpoint_sha256"],
        "fov_checkpoint": FOV_CHECKPOINT,
        "fov_checkpoint_sha256": FOV_CHECKPOINT_SHA256,
        "verified": False,
    }
    try:
        import torch

        cache = Path(torch.hub.get_dir()) / "checkpoints"
    except Exception:
        return info
    expected = tier["checkpoint_sha256"]
    path = cache / tier["checkpoint"]
    if expected and path.exists():
        if _sha256_file(path) != expected:
            raise RuntimeError(
                f"Depth Pro 2 weights for {model_name} do not match the pinned "
                f"SHA-256 for {tier['checkpoint']}; refusing to write a bundle "
                "from unverified weights."
            )
        info["verified"] = True
    return info


def _view_stem(image_name: str) -> str:
    """Fold any directory part of an image name into its stem.

    Matches the TSDF stage's intermediate naming, so views in
    subdirectories (cam0/0001.jpg and cam1/0001.jpg) never overwrite
    each other.
    """
    return Path(image_name).with_suffix("").as_posix().replace("/", "_")


def run_depth_bundle(
    image_paths: Sequence,
    output_dir,
    model_name: str = DEFAULT_MODEL,
    model=None,
    adapter_module=None,
) -> dict:
    """Run Depth Pro 2 on unrelated images, one at a time.

    Each image keeps its own focal length; unrelated images are never
    batched as one clip. Writes ``<stem>.depth.npy`` (float32, metres)
    and ``<stem>.sky.npy`` per view into ``output_dir``, plus an
    ``index.json`` in the saved-intermediates shape, and returns the
    index record.
    """
    if model_name not in MODEL_TIERS:
        raise ValueError(
            f"Unknown Depth Pro 2 model tier {model_name!r}; "
            f"choose one of {', '.join(sorted(MODEL_TIERS))}."
        )
    adapter = load_adapter(adapter_module)
    paths = [Path(p) for p in image_paths]
    if not paths:
        raise ValueError("No images were given to run.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # One adapter run per image, each in its own folder: images are
    # never batched as a clip, and same-named images from different
    # subdirectories cannot overwrite each other.
    raw_root = output_dir / "_adapter"
    views = []
    used_stems: set = set()
    for position, path in enumerate(paths):
        raw_dir = raw_root / f"{position:05d}"
        raw = adapter.run_image(path, raw_dir, model_name=model_name, model=model)
        depth = _load_contained(raw_dir, raw["depth_file"], "depth").astype(np.float32)
        sky = _load_contained(raw_dir, raw["sky_file"], "sky").astype(bool)
        if depth.shape != sky.shape:
            raise ValueError(
                f"Adapter depth and sky shapes differ for {path.name}: "
                f"{depth.shape} vs {sky.shape}."
            )
        stem = _view_stem(path.name)
        # Fold the parent folder name in when two inputs share a file
        # name, so their bundle files cannot collide either.
        if sum(1 for other in paths if other.name == path.name) > 1:
            stem = _view_stem(f"{path.parent.name}/{path.name}")
        # Uniqueness is guaranteed, not just likely: a folded stem
        # can still meet an unrelated file name head-on.
        if stem in used_stems:
            stem = f"{stem}_{position:05d}"
        used_stems.add(stem)
        depth_file = f"{stem}.depth.npy"
        sky_file = f"{stem}.sky.npy"
        np.save(output_dir / depth_file, depth)
        np.save(output_dir / sky_file, sky)
        height, width = depth.shape
        views.append(
            {
                "image": path.name,
                "files": {"depth": depth_file, "sky": sky_file},
                "width": int(width),
                "height": int(height),
                "focallength_px": raw.get("focallength_px"),
                "depth_source": DEPTH_SOURCE,
                "model": model_name,
                "stats": raw.get("stats"),
            }
        )

    index = {
        "depth_source": DEPTH_SOURCE,
        "model": model_name,
        "weights": _weights_provenance(model_name),
        "depth_renderer": "Depth Pro 2 (monocular, via depth-pro-2-adapter)",
        "views": views,
    }
    (output_dir / "index.json").write_text(
        json.dumps(index, indent=2) + "\n", encoding="utf-8"
    )
    return index


def load_depth_bundle(bundle_dir) -> list[dict]:
    """Load a depth bundle written by :func:`run_depth_bundle`.

    Returns one dict per view with the image name, the float32 depth
    array in metres, the boolean sky mask, the focal length in pixels,
    and the bundle's depth source and model tier.
    """
    bundle_dir = Path(bundle_dir)
    index = json.loads((bundle_dir / "index.json").read_text(encoding="utf-8"))
    listed = index.get("views", [])
    if not listed:
        raise ValueError("The bundle index lists no views.")
    if len(listed) > MAX_BUNDLE_VIEWS:
        raise ValueError(f"The bundle index lists {len(listed)} views; the cap is {MAX_BUNDLE_VIEWS}.")
    views = []
    for view in listed:
        depth = _load_contained(bundle_dir, view["files"]["depth"], "depth").astype(np.float32)
        sky = _load_contained(bundle_dir, view["files"]["sky"], "sky").astype(bool)
        if depth.shape != sky.shape:
            raise ValueError(
                f"Bundle depth and sky shapes differ for {view.get('image')}: "
                f"{depth.shape} vs {sky.shape}."
            )
        views.append(
            {
                "image": view["image"],
                "depth": depth,
                "sky": sky,
                "focallength_px": view.get("focallength_px"),
                "depth_source": index.get("depth_source", DEPTH_SOURCE),
                "model": index.get("model", DEFAULT_MODEL),
            }
        )
    return views


def _resize_mask_nearest(mask: np.ndarray, shape) -> np.ndarray:
    """Resample a boolean mask to ``shape`` by nearest-neighbour sampling."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape == tuple(shape):
        return mask
    rows = np.arange(shape[0]) * mask.shape[0] // shape[0]
    cols = np.arange(shape[1]) * mask.shape[1] // shape[1]
    return mask[rows][:, cols]


def candidate_arrays(bundle_views: Sequence[dict]):
    """Convert bundle views to gating candidate arrays.

    Depth Pro 2 supplies no confidence map: confidence is 1.0 where
    depth is finite and positive, else 0.0, and validity is the same
    mask. Sky pixels are invalid regardless of their depth value.
    Returns (depths, confidences, valids, sky_masks) as lists aligned
    with ``bundle_views``.
    """
    depths, confs, valids, skies = [], [], [], []
    for position, view in enumerate(bundle_views):
        depth = np.asarray(view["depth"], dtype=np.float32)
        sky = np.asarray(view["sky"], dtype=bool)
        if depth.shape != sky.shape:
            raise ValueError(
                f"Bundle view {position} depth and sky shapes differ: "
                f"{depth.shape} vs {sky.shape}."
            )
        valid = np.isfinite(depth) & (depth > 0) & ~sky
        depths.append(np.where(valid, depth, 0.0).astype(np.float32))
        confs.append(valid.astype(np.float32))
        valids.append(valid)
        skies.append(sky)
    return depths, confs, valids, skies


def gate_depth_bundle(
    splat_depths: Sequence[np.ndarray],
    splat_opacities: Sequence[np.ndarray],
    bundle_views: Sequence[dict],
    gate_config=None,
    rng_seed: int = 42,
):
    """Gate a Depth Pro 2 bundle against splat depth.

    Runs the shared gating (validation plus gated fill) with the
    bundle as the candidate source and returns (bundles, metadata).
    The metadata records the depth source honestly as depth-pro-2,
    the model tier, and the gating summary (one global scale, floater
    and fill totals). Splat depth is never replaced outside the gated
    fill pixels.
    """
    if not bundle_views:
        raise ValueError("No bundle views were given to gate.")
    if not (len(splat_depths) == len(splat_opacities) == len(bundle_views)):
        raise ValueError(
            "Splat depths, splat opacities, and bundle views must have the "
            f"same length; got {len(splat_depths)}, {len(splat_opacities)}, "
            f"and {len(bundle_views)}."
        )
    from depth_validation_gating import GateConfig, validate_and_gate_all_views

    depths, confs, valids, skies = candidate_arrays(bundle_views)
    # The gating indexes sky masks at splat resolution, while the
    # bundle sky masks are at candidate resolution; the two differ
    # whenever the model output size differs from the splat render
    # size. Resample each sky mask to its splat view shape with
    # nearest-neighbour sampling so the gating can combine them.
    skies = [
        _resize_mask_nearest(sky, splat_depth.shape)
        for sky, splat_depth in zip(skies, splat_depths)
    ]
    cfg = gate_config if gate_config is not None else GateConfig()
    bundles, gating_meta = validate_and_gate_all_views(
        splat_depths,
        splat_opacities,
        depths,
        confs,
        valids,
        sky_masks=skies,
        cfg=cfg,
        rng_seed=rng_seed,
    )
    model = bundle_views[0]["model"] if bundle_views else DEFAULT_MODEL
    metadata = {
        "depth_source": DEPTH_SOURCE,
        "model": model,
        "gating": gating_meta,
    }
    return bundles, metadata


def _collect_images(folder: Path) -> list[Path]:
    return sorted(
        p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES
    )


def main(argv: list[str] | None = None) -> int:
    """Run Depth Pro 2 over a folder of images and write a depth bundle."""
    parser = argparse.ArgumentParser(
        prog="splat2world-depthpro2",
        description=(
            "Run Depth Pro 2 over a folder of scene images and write a "
            "depth bundle (per-view depth and sky mask, plus index.json) "
            "in the saved-intermediates format."
        ),
    )
    parser.add_argument("images", help="Folder holding the scene images.")
    parser.add_argument(
        "-o", "--output-dir", required=True, help="Depth bundle output folder."
    )
    parser.add_argument(
        "-m", "--model", default=DEFAULT_MODEL, choices=sorted(MODEL_TIERS),
        help="Depth Pro 2 model tier.",
    )
    args = parser.parse_args(argv)
    paths = _collect_images(Path(args.images))
    if not paths:
        print(f"error: no images found under {args.images}", file=sys.stderr)
        return 2
    index = run_depth_bundle(paths, args.output_dir, model_name=args.model)
    print(json.dumps(index, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
