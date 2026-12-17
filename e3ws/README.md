# E3WS sidecar — single-station source estimation for the fast path

When a phone node's native picker detects a P wave, the proxy has ~15 s of that node's
three axes around it. This service turns that window into **magnitude, epicentral
distance, depth, back azimuth and an epicenter** with the E3WS models
(Lara et al. 2023, doi `10.1029/2023JB026575`), 3 s after the P. The proxy publishes the
answer as a candidate warning circle and hands the epicenter to the locator as its first
guess, instead of waiting for 4 picks / 5 stations.

## Why a separate container

The shipped models were pickled with **xgboost 1.6.1 / scikit-learn 1.1.1**, whose wheels
stop at Python 3.10. The proxy runs Python 3.12. This service keeps its own pinned
interpreter and never touches the proxy's environment.

## Models

```bash
python fetch_models.py          # 6 files, ~150 MB, into ./models
```

Only the **3 s** window (`7tp3`) of MAG/DIS/DEP/BAZ plus the PICK model are needed for the
first estimate. The upstream repository has 58 windows per family (~10 GB); the longer ones
refine the magnitude later and are not fetched.

## Run

```bash
python e3ws_service.py --models ./models --host 0.0.0.0 --port 8799
curl -s localhost:8799/health
```

Docker, joining the proxy's network so the proxy reaches `http://e3ws:8799`:

```bash
docker compose up -d --build
```

Then in the proxy's `config.json`:

```json
"e3ws": {"enabled": true, "url": "http://e3ws:8799", "min_magnitude": 3.0}
```

(The proxy's `E3wsFastPath` is `gqproxy/e3ws.py`; the phone ring is
`gqproxy/three_axis.py` and `gqproxy/phone_server.py`.)

## Protocol

```
POST /source
{"station": "VR.HOME1", "lat": 10.48, "lon": -66.88, "rate": 100.0,
 "start_ms": 1797115771000, "p_ms": 1797115780000,
 "x": "<base64 int32 LE, micro-m/s^2>", "y": "...", "z": "..."}

-> {"magnitude": 5.315, "distance_km": 73.15, "depth_km": 38.44,
    "baz_deg": -127.39, "lat": -12.475238, "lon": -77.76781,
    "p_ms": 1797115780350, "pick_prob": 0.0191, "features": 140, "took_ms": 1158}
```

The request must cover **P−4 s … P+4 s** for the PICK window and **P−7 s … P+3 s** after
the refined P for the source models; 15 s around the pick is enough. The proxy sends
P−10 s … P+5 s.

## What has been verified

* The upstream reference event (`real_time/data/Canta_M5.6_20220107`, station SLRZ) gives
  the reference row exactly: **M5.338, 70.7 km, 38.2 km, −124.3°**.
* The same event converted to acceleration and resampled to **100 Hz** (a phone's input,
  `pb_inst=False`) gives **M5.32, 73.2 km, 38.1 km, −127.3°**.
* At **50 Hz the back azimuth breaks** (−71° error on that event): the horizontal plane
  loses the 25–45 Hz content the model uses. Phone nodes must send 3C at 100 Hz in ENU
  (the 0.2.2 app rotates device axes with the rotation vector and uses linear acceleration).
* `PICK` recovers the reference P arrival exactly (0.000 s error, 41 windows, 0.86 s on
  the development PC; ~1–2 s on the i3). Its probability is poorly calibrated on phone
  input (`pick_prob` ~0.02), so the proxy gates on the **shift** between the native and
  refined P (≤1.5 s), not on that number.

## Notes and limits

* The upstream **DET** model is per-station (10+ days of noise) and only ships for SLRZ
  (Lima). The proxy's own native picker is the trigger, so no detector training is needed.
* Velocity sensors (RaspberryShakes) need the station's pole-zero correction
  (`pb_inst=True`); this service currently runs the `pb_inst=False` path, i.e. phones.
* Models: Creative Commons Attribution 4.0 (upstream `LICENSE`). Cite Lara et al. (2023),
  *JGR Solid Earth*, doi 10.1029/2023JB026575.
* RSS ~700 MB–1 GB with the six models loaded; no GPU.
