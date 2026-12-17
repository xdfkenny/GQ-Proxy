"""E3WS source estimation as a small HTTP service, for the proxy's single-station fast path.

One POST /source with 3-component acceleration around a native pick, and the answer is
magnitude, epicentral distance, depth, back azimuth and an epicenter — computed with the
shipped E3WS models (PICK refines the onset, MAG/DIS/DEP/BAZ read the 3 s after it).

    POST /source
    {"station": "VR.HOME1", "lat": 10.48, "lon": -66.88, "rate": 100.0,
     "start_ms": 1797115771000, "p_ms": 1797115780000,
     "x": "<base64 int32 little-endian, micro-m/s^2>", "y": "...", "z": "..."}

    -> {"magnitude": 5.3, "distance_km": 70.7, "depth_km": 38.2, "baz_deg": -124.3,
        "lat": -12.43, "lon": -77.77, "p_ms": 1797115780350, "pick_prob": 0.98,
        "took_ms": 1400}

The request carries at least 8 s before/after the pick for the PICK window and 7 s before
+ 3 s after the refined P for the source models: 15 s around the pick is enough.

Models are the upstream joblib files (xgboost 1.6.1 / scikit-learn 1.1.1, Python 3.10):
this service runs in its own container, never inside the proxy's interpreter.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import obspy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from functions.pick_func_v16 import PP_pick          # noqa: E402
from functions.pb_utils_v16 import pb_getpoint, st_FV  # noqa: E402
from functions.utils import pb_SAM                    # noqa: F401,E402
import joblib                                         # noqa: E402

sys.modules["__main__"].pb_SAM = pb_SAM               # the models were pickled from a __main__

STATE: dict = {"pick": None, "models": None, "ready_at": 0.0}


def load_models(models_dir: Path) -> None:
    t0 = time.perf_counter()
    STATE["pick"] = joblib.load(models_dir / "PICK" /
                                "PICK_CLF_XGBdep4n6000bytree0.46level1.0node1.0_P0.5_NPS_eachpoint_spike_v16.joblib")
    STATE["models"] = {
        "MAG": joblib.load(models_dir / "MAG" / "MAG_Whole_StackingXGB_7tp3f45_v16.0.joblib"),
        "DIS": joblib.load(models_dir / "DIS" / "DIS_Whole_StackingXGB_7tp3f45_v16.0.joblib"),
        "DEP": joblib.load(models_dir / "DEP" / "DEP_Whole_StackingXGB_7tp3f45_v16.0.joblib"),
        "BAZ_COS": joblib.load(models_dir / "BAZ" / "welloriented_BAZ_Cos_STEAD_StackingXGB_7tp3f45_v16.0.joblib"),
        "BAZ_SIN": joblib.load(models_dir / "BAZ" / "welloriented_BAZ_Sin_STEAD_StackingXGB_7tp3f45_v16.0.joblib"),
    }
    STATE["ready_at"] = time.perf_counter() - t0


def stream_from_request(request: dict) -> obspy.Stream:
    rate = float(request["rate"])
    start = obspy.UTCDateTime(int(request["start_ms"]) / 1000.0)
    stream = obspy.Stream()
    for component, key in (("E", "x"), ("N", "y"), ("Z", "z")):
        raw = base64.b64decode(request[key])
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 1e6   # micro-m/s^2 -> m/s^2
        trace = obspy.Trace(data=samples)
        trace.stats.starttime = start
        trace.stats.sampling_rate = rate
        trace.stats.network, trace.stats.station, trace.stats.channel = "VR", "NODE", "HN" + component
        stream += trace
    if len({len(trace.data) for trace in stream}) != 1:
        raise ValueError("the three components have different lengths")
    return stream


def estimate(request: dict) -> dict:
    t0 = time.perf_counter()
    stream = stream_from_request(request)
    start = stream[0].stats.starttime
    p_native = (int(request["p_ms"]) - int(request["start_ms"])) / 1000.0
    # PICK: the model reads 4 s windows every 0.1 s; its probability peaks when the window
    # ends half a second after the P (upstream's +4 - 0.5, with the P 4 s into an 8 s window)
    pick_window = stream.copy().trim(start + p_native - 4.0, start + p_native + 4.0)
    if abs(pick_window[0].stats.endtime - (start + p_native + 4.0)) > 0.05:
        raise ValueError("the request does not cover the PICK window")
    prob = PP_pick(pick_window, 0.1, False, None, STATE["pick"], fmin=1.0, fmax=7.0)
    p_rel = (p_native - 4.0) + int(np.argmax(prob)) * 0.1 + 3.5
    pick_prob = float(prob[int(np.argmax(prob))])
    # source: 7 s before the refined P + 3 s after it
    source = stream.copy().trim(start + p_rel - 7.0, start + p_rel + 3.0)
    if abs(source[0].stats.endtime - (start + p_rel + 3.0)) > 0.05:
        raise ValueError("the request does not cover the source window")
    features = np.real([st_FV(source, False, pzfile=None, fmin=1.0, fmax=45.0)])
    models = STATE["models"]
    mag = float(models["MAG"].predict(features)[0])
    dis = float(models["DIS"].predict(features)[0])
    dep = float(models["DEP"].predict(features)[0])
    cos = float(models["BAZ_COS"].predict(features)[0])
    sin = float(models["BAZ_SIN"].predict(features)[0])
    baz = float(np.degrees(np.arctan2(sin, cos)))
    lat, lon = pb_getpoint(float(request["lat"]), float(request["lon"]), dis, baz)
    return {"magnitude": round(mag, 3), "distance_km": round(dis, 3), "depth_km": round(dep, 3),
            "baz_deg": round(baz, 3), "lat": round(float(lat), 6), "lon": round(float(lon), 6),
            "p_ms": int(request["start_ms"] + p_rel * 1000.0), "pick_prob": round(pick_prob, 4),
            "features": int(features.shape[1]), "took_ms": round((time.perf_counter() - t0) * 1000, 1)}


class Handler(BaseHTTPRequestHandler):
    server_version = "e3ws/1.0"

    def log_message(self, fmt, *args):  # keep the service log quiet, one line per request instead
        pass

    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ready": STATE["models"] is not None, "load_s": round(STATE["ready_at"], 1)})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/source":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(length))
            answer = estimate(request)
        except Exception as exc:  # noqa: BLE001 - the caller gets a reason, the service stays up
            self._send(400, {"error": f"{type(exc).__name__}: {exc}"})
            traceback.print_exc()
            return
        self._send(200, answer)


def main() -> None:
    parser = argparse.ArgumentParser(description="E3WS source estimation over HTTP")
    parser.add_argument("--models", default=str(HERE / "models"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8799)
    args = parser.parse_args()
    print("loading models...", flush=True)
    load_models(Path(args.models))
    print(f"models ready in {STATE['ready_at']:.1f} s; listening on http://{args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
