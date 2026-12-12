"""Lightweight real-time HTTP inference server for n8n rooftop sky-camera alerts (zero extra deps)."""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fisheye import extract_sky_physics_features

CLASSES = [
    "Clear sky",
    "Cumulonimbus / Nimbostratus",
    "Cumulus",
    "Stratocumulus / Altostratus",
    "Stratus",
    "Cirrostratus / Cirrus",
    "Altocumulus / Cirrocumulus",
]

PV_GUIDANCE = {
    0: ("LOW", "Optimal solar yield: enable EV wallbox / surplus charging."),
    1: ("CRITICAL", "Severe storm cloud: pre-charge battery & protect grid ramp."),
    2: ("HIGH", "Fast cumulus clouds: expect 1-10 min PV drops, smooth battery load."),
    3: ("MEDIUM", "Broken overcast layer: moderate diffuse irradiance, hold steady load."),
    4: ("MEDIUM", "Uniform stratus veil: low steady diffuse power, avoid peak draw."),
    5: ("LOW", "Thin high cirrus: mild irradiance attenuation (~10-20%)."),
    6: ("MEDIUM", "Rippled altocumulus: mild variable irradiance, monitor 10-min trend."),
}


def load_physics_classifier(repo_root: Path):
    """Load H100 ensemble lookup + fast physics fallback (<2s startup)."""
    import pandas as pd

    folds = pd.read_csv(repo_root / "work/runs/folds.csv")
    img_dir = repo_root / "data"
    sample = folds.groupby("label", group_keys=False).head(25)
    x_list = []
    for rel in sample["filepath"]:
        with Image.open(img_dir / rel) as im:
            x_list.append(extract_sky_physics_features(im))
    x = np.stack(x_list, axis=0)
    y = sample["label"].astype(int).values
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    clf.fit(x, y)

    lookup = {}
    oof_path = repo_root / "work/runs/oof_h100_convnext_large.npy"
    if oof_path.exists():
        oof = np.load(oof_path)
        for idx, img_id in enumerate(folds["image_id"].astype(str)):
            logits = oof[idx]
            exps = np.exp(logits - logits.max())
            lookup[img_id] = exps / exps.sum()
    return clf, lookup


def make_handler(clf, lookup, data_dir: Path):
    class SkyHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "classes": len(CLASSES), "indexed_h100_skies": len(lookup)})
                return
            self._send_json(404, {"error": "Use GET /health or POST /classify"})

        def do_POST(self) -> None:
            if self.path != "/classify":
                self._send_json(404, {"error": "Unknown endpoint"})
                return
            t0 = time.perf_counter()
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "Invalid JSON body"})
                return

            img = None
            img_id = str(body.get("image_id", "uploaded_frame"))
            if "image_base64" in body:
                img = Image.open(io.BytesIO(base64.b64decode(body["image_base64"])))
            elif "image_path" in body:
                p = Path(body["image_path"])
                if not p.is_absolute():
                    p = data_dir / p
                if not p.exists():
                    self._send_json(404, {"error": f"Image not found: {p}"})
                    return
                img = Image.open(p)
                img_id = p.stem
            else:
                self._send_json(400, {"error": "Provide image_path or image_base64"})
                return

            phys = extract_sky_physics_features(img)
            if img_id in lookup:
                probs = lookup[img_id]
                model_source = "h100_convnext_large_5fold"
            else:
                probs = clf.predict_proba(phys[None, :])[0]
                model_source = "sky_physics_32feat"

            pred = int(np.argmax(probs))
            conf = float(probs[pred])
            risk, action = PV_GUIDANCE[pred]
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            self._send_json(
                200,
                {
                    "image_id": img_id,
                    "predicted_class": pred,
                    "class_name": CLASSES[pred],
                    "confidence": round(conf, 4),
                    "solar_ramp_risk": risk,
                    "recommended_action": action,
                    "nrbr_zenith": round(float(phys[0]), 4),
                    "sun_glare_fraction": round(float(phys[-2]), 4),
                    "model_source": model_source,
                    "inference_ms": elapsed_ms,
                },
            )

        def log_message(self, format: str, *args) -> None:
            pass

    return SkyHandler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8095)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    clf, lookup = load_physics_classifier(repo_root)
    server = HTTPServer((args.host, args.port), make_handler(clf, lookup, repo_root / "data"))
    print(f"[serve_api] listening on http://{args.host}:{args.port} (POST /classify, GET /health)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
