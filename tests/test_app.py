"""Demo app API (app/server.py) with FastAPI's TestClient."""
import io
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

os.environ["GEOSENSE_CKPT"] = "none"   # these tests run on the demo predictor, without the model
from app import server  # noqa: E402

client = TestClient(server.app)
needs_data = pytest.mark.skipif(not server.DATA_ROOT.is_dir(), reason="dataset folder not found")


def png(seed: int = 0, size: tuple[int, int] = (1536, 662)) -> bytes:
    arr = np.random.default_rng(seed).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


def predict(data: bytes, crop: str = "false"):
    return client.post("/api/predict", files={"image": ("x.png", data, "image/png")}, data={"crop_ui": crop})


def test_meta():
    m = client.get("/api/meta").json()
    assert len(m["classes"]) == 56 and set(m["continents"]) == set(m["classes"])
    assert m["model"] == {"name": "demo", "demo": True}
    assert m["duel_rounds"] == 3 and isinstance(m["duel_available"], bool)


def test_index():
    assert client.get("/").status_code == 200


def test_predict_shape_and_determinism():
    r = predict(png(1))
    assert r.status_code == 200
    out = r.json()
    ps = [e["p"] for e in out["probs"]]
    assert len(ps) == 56 and len({e["country"] for e in out["probs"]}) == 56
    assert ps == sorted(ps, reverse=True) and abs(sum(ps) - 1) < 1e-3
    assert 0.3 <= out["top"]["p"] <= 0.95 and out["top"] == out["probs"][0] and out["demo"] is True
    assert len(out["continents"]) == 6 and abs(sum(c["p"] for c in out["continents"]) - 1) < 1e-3
    assert predict(png(1)).json() == out
    assert predict(png(1), crop="true").status_code == 200
    assert predict(png(2, (300, 200)), crop="true").status_code == 200   # too narrow: crop skipped


def test_predict_rejects_non_image():
    r = client.post("/api/predict", files={"image": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400 and "detail" in r.json()


def test_demo_hint_wins_often():
    p = server.predictor
    hits = sum(p.predict(Image.open(io.BytesIO(png(s, (64, 64)))), hint=7).argmax() == 7 for s in range(200))
    assert 120 <= hits <= 180


@needs_data
def test_duel_flow():
    new = client.post("/api/duel/new").json()
    assert len(new["rounds"]) == 3
    truths = []
    for rnd in new["rounds"]:
        truth = server.rounds[rnd["round_id"]]["truth"]
        truths.append(truth)
        assert truth in rnd["options"] and len(set(rnd["options"])) == 4
        for leak in (rnd["round_id"], rnd["image_url"], new["duel_id"]):
            assert truth.lower() not in leak.lower()
        img = client.get(rnd["image_url"])
        assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
        assert "content-disposition" not in img.headers
        assert Image.open(io.BytesIO(img.content)).width <= 1400
        ans = client.post("/api/duel/answer", json={"round_id": rnd["round_id"], "choice": rnd["options"][0]}).json()
        assert ans["truth"] == truth and ans["player_correct"] == (rnd["options"][0] == truth)
        assert ans["demo"] is True and len(ans["ai"]["top"]) == 5
        assert ans["ai"]["correct"] == (ans["ai"]["country"] == truth)
        again = client.post("/api/duel/answer", json={"round_id": rnd["round_id"], "choice": truth}).json()
        assert again["ai"] == ans["ai"]   # AI answer computed once
    assert len(set(truths)) == 3


def test_duel_unknown_round():
    assert client.post("/api/duel/answer", json={"round_id": "nope", "choice": "Chile"}).status_code == 404
    assert client.get("/api/duel/image/nope").status_code == 404
