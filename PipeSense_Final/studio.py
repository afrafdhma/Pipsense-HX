"""Local manual simulator. Reads finished PipeSense data and models without writing them."""
import argparse
import base64
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd

from clean import filter_wave
from collect import FS, OUT, ROOT, acoustic_event
from features import extract
from models import inputs
from train import locate


def packed(wave):
    return base64.b64encode(np.ascontiguousarray(wave, dtype="<f4")).decode("ascii")


class Studio:
    def __init__(self):
        self.catalog = {}
        self.clips = {}
        manifest = pd.read_csv(OUT / "clean_manifest.csv")
        for source, rows in manifest.groupby("source"):
            rows = rows.reset_index(drop=True)
            waves = np.load(OUT / f"waves_{source}.npy", mmap_mode="r")
            outcomes = pd.read_csv(OUT / f"predictions_{source}.csv").set_index("id")
            model = json.loads((OUT / f"training_{source}.json").read_text())["chosen"]
            self.catalog[source] = []
            for i, r in rows[rows.split == "test"].iterrows():
                result = outcomes.loc[r.id]
                settings = None
                if source == "simulasi":
                    settings = dict(position=float(r.position_m) if r.label else 50.,
                                    hole=float(r.hole_mm) if r.label else 4.,
                                    pressure=float(r.pressure_bar) if r.label else 5.,
                                    snr=float(r.noise_stratum_db))
                info = dict(id=r.id, source=source, label=int(r.label), settings=settings)
                self.catalog[source].append(info)
                pos = result.get("pred_m")
                self.clips[source,r.id] = (dict(**info, model=model, score=float(result[model]),
                    truth=float(r.position_m) if pd.notna(r.position_m) else None,
                    pos=float(pos) if pd.notna(pos) else None), waves[i])
        self.bundle = joblib.load(OUT / "models_simulasi.joblib")
        self.regressor = joblib.load(OUT / "position.joblib")

    def render(self, request):
        source, clip = request["source"], request["id"]
        info, wave = self.clips[source,clip]
        if request["mode"] == "replay":
            return dict(**info, samples=packed(wave))
        if request["mode"] != "manual" or source != "simulasi":
            raise ValueError("Pilih rekaman simulasi untuk mengatur skenario.")
        settings = []
        for key, low, high in [("position",1,99),("hole",1,8),("pressure",1.5,9),("snr",-15,9)]:
            v = float(request[key])
            if not low <= v <= high:
                raise ValueError(f"Parameter {key} di luar rentang dataset.")
            settings.append(v)
        label = request["label"]
        if label not in (0,1):
            raise ValueError("Kondisi tidak valid.")
        session, event = map(int,clip[1:].split("_"))
        rng = np.random.default_rng([731,session])
        gain = rng.uniform(.65,1.35,(3,1))
        boat = rng.uniform(45,140)
        labels = rng.permutation([0,0,0,1,1,1])
        for prior in labels[:event]:
            acoustic_event(rng,gain,boat,prior)
        raw, *_ = acoustic_event(rng,gain,boat,label,settings)
        wave = filter_wave(raw.astype(float),FS)
        frame = pd.DataFrame([extract(wave)])
        bundle = self.bundle
        model = bundle["chosen"]
        features = frame[bundle["features"]].to_numpy()
        names = bundle["top"] if model=="Stacking" else [model]
        probs = [bundle["models"][n].predict(inputs(n,wave[None],features)) for n in names]
        score = float(bundle["stack"].predict_proba(np.column_stack(probs))[0,1] if model=="Stacking" else probs[0][0])
        pos = float(self.regressor.predict(locate(frame)).clip(0,100)[0]) if score>=.5 else None
        return dict(id=clip, source="simulasi", label=label, truth=settings[0] if label else None,
                    model=model, score=score, pos=pos, samples=packed(wave))


class Handler(BaseHTTPRequestHandler):
    def respond(self, data, mime="application/json", status=200):
        payload = data if isinstance(data,bytes) else json.dumps(data,allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(payload)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self.respond((ROOT/"studio.html").read_bytes(),"text/html; charset=utf-8")
        elif path == "/catalog":
            self.respond(self.server.studio.catalog)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/clip":
            return self.send_error(404)
        if self.headers.get("Content-Type") != "application/json":
            return self.send_error(415)
        try:
            length = int(self.headers.get("Content-Length","0"))
            if not 0 < length <= 8192:
                raise ValueError("Ukuran permintaan tidak valid.")
            self.respond(self.server.studio.render(json.loads(self.rfile.read(length))))
        except (TypeError, KeyError, ValueError):
            self.respond({"error":"Periksa rekaman dan rentang parameter."},status=400)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--no-browser",action="store_true")
    parser.add_argument("--port",type=int,default=0)
    args=parser.parse_args()
    with HTTPServer(("127.0.0.1",args.port),Handler) as server:
        server.studio=Studio()
        url=f"http://127.0.0.1:{server.server_port}/"
        print(f"PipeSense Studio: {url}   |   Ctrl+C untuk menutup.",flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
