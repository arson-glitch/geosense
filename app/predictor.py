"""Country predictors for the demo app.

A predictor has ``name: str``, ``demo: bool`` and
``predict(image, hint=None) -> np.ndarray`` (56 probabilities, sum 1, classes.json order).
``FinetunedPredictor`` is the team's final model (fine-tuned StreetCLIP); ``DemoPredictor`` gives fake
but deterministic probabilities, flagged as demo, when the checkpoint is not on the machine.
"""
from __future__ import annotations

import hashlib
import os
import sys
import threading
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

N_CLASSES = 56
DEMO_HIT_RATE = 0.75   # with a hint, the true country wins this often
CKPT = Path(os.environ.get("GEOSENSE_CKPT", "~/Downloads/geosense_ft/best.pt")).expanduser()
TEMPERATURE = 1.21     # temperature scaling fitted on val for run ft_lb2 (ECE 0.024 -> 0.010)


class Predictor(Protocol):
    name: str
    demo: bool

    def predict(self, image: Image.Image, hint: int | None = None) -> np.ndarray: ...


class DemoPredictor:
    """Fake model: one clear winner (35-90 %), a few runners-up, a long tail. Same image -> same output."""

    name = "demo"
    demo = True

    def predict(self, image: Image.Image, hint: int | None = None) -> np.ndarray:
        small = image.convert("RGB").resize((64, 64))
        seed = int.from_bytes(hashlib.sha256(small.tobytes()).digest()[:8], "little")
        rng = np.random.default_rng(seed)

        order = rng.permutation(N_CLASSES)           # order[0] = winner, order[1:4] = runners-up
        if hint is not None:
            if rng.random() < DEMO_HIT_RATE:
                winner = hint
            else:                                    # a wrong country, ideally one of the runners-up
                winner = int(order[0]) if order[0] != hint else int(order[1])
            order = np.concatenate([[winner], order[order != winner]])

        top = rng.uniform(0.35, 0.90)
        runners = rng.dirichlet(np.ones(3)) * (1 - top) * rng.uniform(0.6, 0.85)
        tail = rng.dirichlet(np.full(N_CLASSES - 4, 0.5)) * (1 - top - runners.sum())
        runners = np.minimum(np.sort(runners)[::-1], top * 0.95)

        probs = np.empty(N_CLASSES)
        probs[order] = np.concatenate([[top], runners, tail])
        return probs / probs.sum()


class FinetunedPredictor:
    """Fine-tuned StreetCLIP (geosense.finetune), same 336 px centre view as in training."""

    name = "streetclip_finetuned"
    demo = False

    def __init__(self, ckpt: Path):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")   # StreetCLIP comes from the local HF cache: no wifi needed
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # this checkout's geosense
        import torch
        from geosense.finetune import build_transforms, load_for_inference

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = load_for_inference(ckpt, self.device)
        self.tf = build_transforms(False, self.model.image_size, self.model.config["view_mode"])
        self.lock = threading.Lock()   # one image at a time on the GPU

    def predict(self, image: Image.Image, hint: int | None = None) -> np.ndarray:
        """``hint`` is ignored: the real model never sees the answer."""
        x = self.tf(image.convert("RGB")).unsqueeze(0).to(self.device)
        with self.lock, self.torch.no_grad():
            logits = self.model(x)[0].float().cpu()
        return (logits / TEMPERATURE).softmax(-1).numpy().astype(np.float64)


def load_predictor() -> Predictor:
    """The fine-tuned model if its checkpoint is on this machine (``GEOSENSE_CKPT``), else the demo one."""
    return FinetunedPredictor(CKPT) if CKPT.is_file() else DemoPredictor()
