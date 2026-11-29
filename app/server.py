"""GeoSense demo app: FastAPI backend (predict + Duel) serving the static frontend.

    python -m uvicorn app.server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import io
import json
import os
import random
import secrets
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from app.predictor import load_predictor

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
STATIC_DIR = Path(__file__).resolve().parent / "static"
DATA_ROOT = Path(os.environ.get("GEOSENSE_DATA", "~/Downloads/geosense_dataset/compressed_dataset")).expanduser()

# Same pixel margins as geosense.data.crop_ui (GeoGuessr compass on the left, score box + minimap on the right).
UI_LEFT_PX, UI_RIGHT_PX = 77, 276
MIN_CROP_WIDTH = 2 * (UI_LEFT_PX + UI_RIGHT_PX)   # narrower images are not GeoGuessr screenshots
MAX_UPLOAD = 15 * 1024 * 1024
DUEL_ROUNDS = 3
DUEL_SPLIT = "val"   # team rule: test is used once, for the final evaluation
MAX_ROUNDS_KEPT = 3000
DUEL_IMAGE_WIDTH = 1400

CLASSES: list[str] = json.loads((DATA_DIR / "classes.json").read_text())
CONTINENTS: dict[str, str] = json.loads((DATA_DIR / "continents.json").read_text())
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
DUEL_POOL = pd.read_csv(DATA_DIR / "splits.csv").query("split == @DUEL_SPLIT")
DUEL_BY_COUNTRY: dict[str, list[str]] = DUEL_POOL.groupby("country")["path"].apply(list).to_dict()

predictor = load_predictor()
rounds: OrderedDict[str, dict] = OrderedDict()   # round_id -> {"path", "truth", "ai"}

app = FastAPI(title="GeoSense demo")
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def remove_ui(img: Image.Image) -> Image.Image:
    """Remove the GeoGuessr interface from the left and right edges (copy of geosense.data.crop_ui)."""
    w, h = img.size
    return img.crop((UI_LEFT_PX, 0, w - UI_RIGHT_PX, h))


def confusion_neighbours() -> dict[str, list[str]]:
    """For each country, the others sorted by how often they get confused with it on val (symmetrised)."""
    val = pd.read_csv(DATA_DIR / "splits.csv").query("split == 'val'")
    pred = np.load(ROOT / "predictions" / "streetclip_probe_val_logits.npy").argmax(1)
    conf = np.zeros((len(CLASSES), len(CLASSES)))
    np.add.at(conf, (val["country"].map(CLASS_ID).to_numpy(), pred), 1)
    conf = conf + conf.T
    np.fill_diagonal(conf, -1)
    out = {}
    for i, c in enumerate(CLASSES):
        same = np.array([CONTINENTS[o] == CONTINENTS[c] for o in CLASSES])
        # most confused first, ties broken by same continent first
        order = sorted(range(len(CLASSES)), key=lambda j: (-conf[i, j], not same[j], random.random()))
        out[c] = [CLASSES[j] for j in order if j != i]
    return out


NEIGHBOURS = confusion_neighbours()


def distractors(country: str, k: int = 3) -> list[str]:
    """k countries most confused with ``country``; same-continent fallback when there is no confusion."""
    return NEIGHBOURS[country][:k]


def read_image(data: bytes) -> Image.Image:
    """Decode uploaded bytes, 400 if they are not an image."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "The file is not a readable image.")
    return img.convert("RGB")


def entry(i: int, p: float) -> dict:
    return {"country": CLASSES[i], "continent": CONTINENTS[CLASSES[i]], "p": round(float(p), 4)}


@app.get("/", response_class=HTMLResponse)
def index():
    page = STATIC_DIR / "index.html"
    if page.exists():
        return FileResponse(page)
    return HTMLResponse("<h1>GeoSense</h1><p>Frontend not built yet (app/static/index.html missing).</p>")


@app.get("/api/meta")
def meta() -> dict:
    return {"classes": CLASSES, "continents": CONTINENTS,
            "model": {"name": predictor.name, "demo": predictor.demo},
            "duel_available": DATA_ROOT.is_dir(), "duel_rounds": DUEL_ROUNDS}


@app.post("/api/predict")
async def predict(image: UploadFile = File(...), crop_ui: str = Form("false")) -> dict:
    data = await image.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(400, "The image is larger than 15 MB.")
    img = read_image(data)
    if crop_ui.lower() == "true" and img.width >= MIN_CROP_WIDTH:
        img = remove_ui(img)
    probs = predictor.predict(img)
    order = np.argsort(-probs)
    cont: dict[str, float] = {}
    for c, p in zip(CLASSES, probs):
        cont[CONTINENTS[c]] = cont.get(CONTINENTS[c], 0.0) + float(p)
    return {"demo": predictor.demo, "model": predictor.name,
            "top": entry(order[0], probs[order[0]]),
            "probs": [entry(i, probs[i]) for i in order],
            "continents": [{"continent": k, "p": round(v, 4)}
                           for k, v in sorted(cont.items(), key=lambda kv: -kv[1])]}


class Answer(BaseModel):
    round_id: str
    choice: str


@app.post("/api/duel/new")
def duel_new() -> dict:
    if not DATA_ROOT.is_dir():
        raise HTTPException(503, f"Duel unavailable: dataset folder not found ({DATA_ROOT}). Set GEOSENSE_DATA.")
    out = []
    for country in random.sample(sorted(DUEL_BY_COUNTRY), DUEL_ROUNDS):   # country first: no US over-pick
        path = random.choice(DUEL_BY_COUNTRY[country])
        rid = secrets.token_urlsafe(12)
        rounds[rid] = {"path": path, "truth": country, "ai": None}
        while len(rounds) > MAX_ROUNDS_KEPT:
            rounds.popitem(last=False)
        options = [country] + distractors(country)
        random.shuffle(options)
        out.append({"round_id": rid, "image_url": f"/api/duel/image/{rid}", "options": options})
    return {"duel_id": secrets.token_urlsafe(12), "rounds": out}


def _round(rid: str) -> dict:
    if rid not in rounds:
        raise HTTPException(404, "Unknown or expired round.")
    return rounds[rid]


def _duel_image(path: str) -> Image.Image:
    """Dataset image with the GeoGuessr interface removed."""
    try:
        return remove_ui(Image.open(DATA_ROOT / path).convert("RGB"))
    except FileNotFoundError:
        raise HTTPException(503, "Duel image missing from the dataset folder.")


@app.get("/api/duel/image/{round_id}")
def duel_image(round_id: str) -> Response:
    img = _duel_image(_round(round_id)["path"])
    if img.width > DUEL_IMAGE_WIDTH:
        img = img.resize((DUEL_IMAGE_WIDTH, round(img.height * DUEL_IMAGE_WIDTH / img.width)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/duel/answer")
def duel_answer(ans: Answer) -> dict:
    r = _round(ans.round_id)
    if r["ai"] is None:   # computed once per round
        r["ai"] = predictor.predict(_duel_image(r["path"]), hint=CLASS_ID[r["truth"]])
    probs = r["ai"]
    order = np.argsort(-probs)
    best = CLASSES[order[0]]
    return {"truth": r["truth"], "player_correct": ans.choice == r["truth"],
            "ai": {"country": best, "p": round(float(probs[order[0]]), 4), "correct": best == r["truth"],
                   "top": [{"country": CLASSES[i], "p": round(float(probs[i]), 4)} for i in order[:5]]},
            "demo": predictor.demo}
