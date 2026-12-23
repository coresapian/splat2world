"""Local text-prompted detection runner for accidental rulers.

This script is NOT run by the repository's own Python environment.
It is executed by the interpreter of the separate, optional detector
environment (see ACCIDENTAL_RULERS.md, "Ruler candidates"), which
has PyTorch and Transformers installed; the library in
accidental_rulers.py launches it as a subprocess and exchanges JSON
on stdout.  Keeping the heavyweight stack behind this process
boundary is what lets the module's core import and test cleanly
without it.

Model: IDEA-Research/grounding-dino-base (GroundingDINO, Apache
License 2.0), weights downloaded once from the Hugging Face hub into
the detector environment's local cache and run entirely on this
machine's CPU.  No image leaves the machine.

Usage:
    python detection_runner.py --check
    python detection_runner.py --image FRAME.jpg \
        --prompts laptop,keyboard [--threshold 0.25]
"""

from __future__ import annotations

import argparse
import json
import sys
import time

MODEL_ID = "IDEA-Research/grounding-dino-base"


def _load():
    import torch  # noqa: F401  (import is part of the check)
    from transformers import (AutoModelForZeroShotObjectDetection,
                              AutoProcessor)

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL_ID).eval()
    return processor, model, time.time() - t0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true",
                        help="load the model and report versions only")
    parser.add_argument("--image")
    parser.add_argument("--prompts", default="laptop,keyboard")
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()

    import torch
    import transformers

    processor, model, load_s = _load()
    if args.check:
        print(json.dumps({
            "ok": True, "model": MODEL_ID, "device": "cpu",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "load_s": round(load_s, 2),
        }))
        return 0

    from PIL import Image

    image = Image.open(args.image).convert("RGB")
    detections = {}
    for prompt in [p.strip() for p in args.prompts.split(",") if p.strip()]:
        inputs = processor(images=image, text=prompt, return_tensors="pt")
        t0 = time.time()
        with torch.no_grad():
            outputs = model(**inputs)
        infer_s = time.time() - t0
        result = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=args.threshold,
            text_threshold=args.threshold,
            target_sizes=[image.size[::-1]])[0]
        detections[prompt] = {
            "boxes": [[round(float(v), 1) for v in box]
                      for box in result["boxes"]],
            "scores": [round(float(s), 3) for s in result["scores"]],
            "infer_s": round(infer_s, 2),
        }
    print(json.dumps({
        "model": MODEL_ID, "device": "cpu",
        "load_s": round(load_s, 2),
        "image_size": list(image.size),
        "detections": detections,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
