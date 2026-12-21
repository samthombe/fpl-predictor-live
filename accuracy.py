# accuracy.py -- PREDICTION JOURNAL + MODEL SCORECARD + MANAGER AUDIT
import json
from pathlib import Path
import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
PRED_DIR = BASE_DIR / "predictions_history"
SCORE_DIR = BASE_DIR / "accuracy_history"
SQUAD_DIR = BASE_DIR / "squad_history"

LIVE_URL = "https://fantasy.premierleague.com/api/event/{gw}/live/"
PICKS_URL = "https://fantasy.premierleague.com/api/entry/{eid}/event/{gw}/picks/"
BOOT_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://fantasy.premierleague.com/",
}

PALETTE = ["#00E5A0", "#38BDF8", "#FFB020", "#F472B6",
           "#7CFF4F", "#FF4D6D", "#A78BFA", "#22D3EE"]

_LIVE_CACHE = {}
_NAMES_CACHE = {}


def _get(url):
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_live(gw):
    gw = int(gw)
    if gw in _LIVE_CACHE:
        return _LIVE_CACHE[gw]
    d = _get(LIVE_URL.format(gw=gw))
    rows = []
    for e in d.get("elements", []):
        s = e.get("stats", {}) or {}
        rows.append({"id": int(e["id"]),
                     "actual_points": int(s.get("total_points") or 0),
                     "actual_minutes": int(s.get("minutes") or 0)})
    out = pd.DataFrame(rows)
    _LIVE_CACHE[gw] = out
    return out


def fetch_names():
    if _NAMES_CACHE:
        return _NAMES_CACHE
    d = _get(BOOT_URL)
    for e in d.get("elements", []):
        _NAMES_CACHE[int(e["id"])] = e.get("web_name")
    return _NAMES_CACHE


def snapshot_predictions(df, gw):
    PRED_DIR.mkdir(exist_ok=True)
    cols = [c for c in ["id", "web_name", "position", "team", "price_m", "projected_points",
                        "predicted_floor", "predicted_ceiling", "form", "points_per_game",
                        "selected_by_percent", "chance_pct"] if c in df.columns]
    out = df[cols].copy()
    out["gw"] = int(gw)
    out.to_csv(PRED_DIR / f"gw{int(gw)}.csv", index=False)
    return len(out)


def load_snapshot(gw):
    p = PRED_DIR / f"gw{int(gw)}.csv"
    return pd.read_csv(p) if p.exists() else None


def list_snapshots():
    if not PRED_DIR.exists():
        return []
    return sorted(int(p.stem[2:]) for p in PRED_DIR.glob("gw*.csv") if p.stem[2:].isdigit())


def _mae(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.mean(np.abs(a - b))) if len(a) else float("nan")


def score_gw(gw, pred=None, live=None):
    pred = pred if pred is not None else load_snapshot(gw)
    if pred is None or pred.empty:
        return None
    live = live if live is not None else fetch_live(gw)
    m = pred.merge(live, on="id", how="inner")
    if m.empty:
        return None
    m["projected_points"] = pd.to_numeric(m["projected_points"], errors="coerce").fillna(0.0)
    err = m["projected_points"] - m["actual_points"]
    played = m[m["actual_minutes"] > 0]

    res = {
        "gw": int(gw),
        "n": int(len(m)),
        "mae": round(_mae(m["projected_points"], m["actual_points"]), 3),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
        "bias": round(float(err.mean()), 3),
        "mae_played": round(_mae(played["projected_points"], played["actual_points"]), 3) if len(played) else None,
        "rank_corr": round(float(m["projected_points"].corr(m["actual_points"], method="spearman")), 3),
    }
    for tag, col in [("form", "form"), ("ppg", "points_per_game")]:
        if col in m.columns:
            base = pd.to_numeric(m[col], errors="coerce").fillna(0.0)
            res[f"mae_{tag}"] = round(_mae(base, m["actual_points"]), 3)

    top_pred = set(m.nlargest(20, "projected_points")["id"])
    top_act = set(m.nlargest(20, "actual_points")["id"])
    res["top20_hit"] = round(len(top_pred & top_act) / 20.0, 3)

    best = m.nlargest(1, "projected_points").iloc[0]
    res["captain_pick"] = str(best.get("web_name", ""))
    res["captain_actual"] = int(best["actual_points"])
    res["best_actual"] = int(m["actual_points"].max())

    pos_rows = []
    for p, g in m.groupby("position"):
        pos_rows.append({"position": str(p),
                         "mae": round(_mae(g["projected_points"], g["actual_points"]), 3),
                         "n": int(len(g))})
    res["by_position"] = pos_rows

    m2 = m.assign(error=err)
    keep = [c for c in ["web_name", "position", "team", "projected_points",
                        "actual_points", "error", "actual_minutes"] if c in m2.columns]
    res["over"] = m2.nlargest(8, "error")[keep].round(2).to_dict("records")
    res["under"] = m2.nsmallest(8, "error")[keep].round(2).to_dict("records")
    sc = m[["web_name", "position", "projected_points", "actual_points"]].copy()
    res["scatter"] = sc.round(2).to_dict("records")
    return res


def score_all(fetch=True):
    SCORE_DIR.mkdir(exist_ok=True)
    summaries, details = [], {}
    for gw in list_snapshots():
        p = SCORE_DIR / f"gw{gw}.json"
        d = None
        if p.exists():
            try:
                d = json.loads(p.read_text())
            except Exception:
                d = None
        if d is None and fetch:
            try:
                d = score_gw(gw)
            except Exception:
                d = None
            if d:
                p.write_text(json.dumps(d, indent=2))
        if d:
            details[int(gw)] = d
            row = {k: d.get(k) for k in ["gw", "n", "mae", "mae_played", "rmse",
                                         "bias", "rank_corr", "top20_hit", "mae_form", "mae_ppg"]}
            summaries.append(row)
    if not summaries:
        return pd.DataFrame(), {}
    return pd.DataFrame(summaries).sort_values("gw").reset_index(drop=True), details


def audit_entry(eid, gws):
    rows = []
    for gw in gws:
        try:
            d = _get(PICKS_URL.format(eid=int(eid), gw=int(gw)))
        except Exception:
            continue
        picks = d.get("picks") or []
        if not picks:
            continue
        try:
            live = fetch_live(gw)
        except Exception:
            continue
        amap = dict(zip(live["id"], live["actual_points"]))
        hist = d.get("entry_history") or {}
        xi = [p for p in picks if int(p.get("position", 99)) <= 11]
        bench = [p for p in picks if int(p.get("position", 99)) > 11]
        capt = next((p for p in picks if p.get("is_captain")), None)
        capt_pts = amap.get(capt.get("element"), 0) if capt else 0
        xi_pts = [amap.get(p.get("element"), 0) for p in xi]
        best_pts = max(xi_pts) if xi_pts else 0
        names = fetch_names()
        rows.append({
            "gw": int(gw),
            "points": int(hist.get("points") or 0),
            "transfers": int(hist.get("event_transfers") or 0),
            "hits": int(hist.get("event_transfers_cost") or 0),
            "captain": names.get(capt.get("element"), "?") if capt else "?",
            "captain_pts": int(capt_pts),
            "best_captain_pts": int(best_pts),
            "captain_loss": int(best_pts - capt_pts),
            "bench_pts": int(sum(amap.get(p.get("element"), 0) for p in bench)),
        })
    return pd.DataFrame(rows)


def audit_squad_snapshots():
    if not SQUAD_DIR.exists():
        return pd.DataFrame()
    try:
        names = fetch_names()
    except Exception:
        return pd.DataFrame()
    by_name = {v: k for k, v in names.items()}
    rows = []
    for p in sorted(SQUAD_DIR.glob("gw*.json")):
        try:
            d = json.loads(p.read_text())
            gw = int(d.get("gw"))
            live = fetch_live(gw)
        except Exception:
            continue
        amap = dict(zip(live["id"], live["actual_points"]))
        xi = d.get("xi") or []
        proj = float(d.get("xi_proj_pts") or 0.0)
        actual = 0.0
        for r in xi:
            pid = by_name.get(r.get("web_name"))
            if pid is not None:
                actual += amap.get(pid, 0)
        capt = d.get("captain")
        capt_pid = by_name.get(capt)
        rows.append({
            "gw": gw,
            "XI projected": round(proj, 2),
            "XI actual (no cap)": round(actual, 2),
            "error": round(proj - actual, 2),
            "captain": capt or "—",
            "captain actual": int(amap.get(capt_pid, 0)) if capt_pid else 0,
        })
    return pd.DataFrame(rows)