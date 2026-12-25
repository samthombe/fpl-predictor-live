# accuracy.py -- PREDICTION JOURNAL + MODEL SCORECARD + MANAGER AUDIT (crash-proof)
import json
import logging
import time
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

LIVE_COLS = ["id", "actual_points", "actual_minutes"]

log = logging.getLogger(__name__)

_LIVE_CACHE = {}
_BOOT_CACHE = None
_BOOT_TS = 0.0
_BOOT_TTL = 300.0


def _get(url):
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


def _bootstrap():
    global _BOOT_CACHE, _BOOT_TS
    if _BOOT_CACHE is not None and (time.time() - _BOOT_TS) < _BOOT_TTL:
        return _BOOT_CACHE
    d = _get(BOOT_URL)
    teams = {int(t["id"]): t.get("short_name") for t in d.get("teams", [])}
    names, name_team, events = {}, {}, {}
    for e in d.get("elements", []):
        eid = int(e["id"])
        wn = e.get("web_name")
        team = teams.get(int(e.get("team") or 0))
        names[eid] = wn
        if wn and team:
            name_team[(wn, team)] = eid
    for ev in d.get("events", []):
        events[int(ev["id"])] = {
            "finished": bool(ev.get("finished")),
            "data_checked": bool(ev.get("data_checked")),
        }
    _BOOT_CACHE = {"names": names, "name_team": name_team, "events": events, "teams": teams}
    _BOOT_TS = time.time()
    return _BOOT_CACHE


def fetch_live(gw):
    """Always returns a frame with LIVE_COLS, even when the GW has no data yet."""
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
    out = pd.DataFrame(rows, columns=LIVE_COLS)
    if not out.empty:
        _LIVE_CACHE[gw] = out
    return out


def _live_map(gw):
    """(amap, live) or (None, None) when the GW has not been played."""
    try:
        live = fetch_live(gw)
    except Exception as e:
        log.warning("Live fetch failed GW%s: %s", gw, e)
        return None, None
    if live is None or live.empty or int(live["actual_minutes"].sum()) == 0:
        return None, None
    return dict(zip(live["id"], live["actual_points"])), live


def fetch_names():
    try:
        return _bootstrap()["names"]
    except Exception:
        return {}


def event_is_final(gw):
    try:
        ev = _bootstrap()["events"].get(int(gw))
    except Exception as e:
        log.warning("Could not load event status for GW%s: %s", gw, e)
        return False
    if not ev:
        return False
    return bool(ev.get("finished") and ev.get("data_checked"))


def _score_is_final(d):
    return bool(d and d.get("final"))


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
    try:
        if not PRED_DIR.exists():
            return []
        return sorted(int(p.stem[2:]) for p in PRED_DIR.glob("gw*.csv") if p.stem[2:].isdigit())
    except Exception as e:
        log.warning("list_snapshots failed: %s", e)
        return []


def _mae(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.mean(np.abs(a - b))) if len(a) else float("nan")


def _spearman(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2:
        return float("nan")
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if np.std(ra) == 0 or np.std(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def score_gw(gw, pred=None, live=None, final=None):
    pred = pred if pred is not None else load_snapshot(gw)
    if pred is None or pred.empty:
        return None
    if live is None:
        _, live = _live_map(gw)
    if live is None or live.empty or int(live["actual_minutes"].sum()) == 0:
        return None
    m = pred.merge(live, on="id", how="inner")
    if m.empty:
        return None
    m["projected_points"] = pd.to_numeric(m["projected_points"], errors="coerce").fillna(0.0)
    err = m["projected_points"] - m["actual_points"]
    played = m[m["actual_minutes"] > 0]
    if final is None:
        final = event_is_final(gw)

    res = {
        "gw": int(gw),
        "final": bool(final),
        "universe": "players available at snapshot time",
        "n": int(len(m)),
        "mae": round(_mae(m["projected_points"], m["actual_points"]), 3),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
        "bias": round(float(err.mean()), 3),
        "mae_played": round(_mae(played["projected_points"], played["actual_points"]), 3) if len(played) else None,
        "rank_corr": round(_spearman(m["projected_points"], m["actual_points"]), 3),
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
    res["scatter"] = m[["web_name", "position", "projected_points",
                        "actual_points"]].round(2).to_dict("records")
    return res


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    if isinstance(obj, (np.floating, np.integer)):
        val = obj.item()
        if isinstance(val, float) and (np.isnan(val) or np.isinf(val)):
            return None
        return val
    return obj


def score_all(fetch=True):
    """Never raises: returns (empty DataFrame, {}) on any failure."""
    try:
        SCORE_DIR.mkdir(exist_ok=True)
        summaries, details = [], {}
        for gw in list_snapshots():
            p = SCORE_DIR / f"gw{gw}.json"
            d = None
            if p.exists():
                try:
                    d = json.loads(p.read_text())
                except Exception as e:
                    log.warning("Corrupt score file %s: %s", p.name, e)
                    d = None
            need = fetch and (d is None or not _score_is_final(d))
            if need:
                try:
                    scored = score_gw(gw)
                except Exception as e:
                    log.warning("Failed to score GW%s: %s", gw, e)
                    scored = None
                if scored:
                    d = scored
                    p.write_text(json.dumps(_json_safe(d), indent=2))
            if d:
                details[int(gw)] = d
                row = {k: d[k] for k in ["gw", "n", "mae", "rmse", "bias",
                                         "rank_corr", "top20_hit", "final"] if k in d}
                row["mae_played"] = d.get("mae_played")
                for k in ["mae_form", "mae_ppg"]:
                    if k in d:
                        row[k] = d[k]
                summaries.append(row)
        if not summaries:
            return pd.DataFrame(), {}
        return pd.DataFrame(summaries).sort_values("gw").reset_index(drop=True), details
    except Exception as e:
        log.warning("score_all failed: %s", e)
        return pd.DataFrame(), {}


def _resolve_armband(picks, amap, active_chip=None):
    active_chip = (active_chip or "").lower()
    armband = next((p for p in picks if int(p.get("multiplier") or 0) >= 2), None)
    if armband is None:
        armband = next((p for p in picks if p.get("is_captain")), None)
    if armband is None:
        return "?", 0, 0
    names = fetch_names()
    eid = armband.get("element")
    raw = int(amap.get(eid, 0))
    mult = int(armband.get("multiplier") or 0)
    if mult < 2:
        mult = 3 if active_chip == "3xc" else 2
    xi = [p for p in picks if int(p.get("position", 99)) <= 11]
    xi_raw = [int(amap.get(p.get("element"), 0)) for p in xi]
    best_raw = max(xi_raw) if xi_raw else 0
    best_mult = 3 if active_chip == "3xc" else 2
    return names.get(eid, "?"), int(raw * mult), int(best_raw * best_mult)


def audit_entry(eid, gws):
    """Never raises: returns an empty DataFrame on failure."""
    rows = []
    try:
        for gw in gws:
            try:
                d = _get(PICKS_URL.format(eid=int(eid), gw=int(gw)))
            except Exception as e:
                log.warning("Picks fetch failed entry=%s GW%s: %s", eid, gw, e)
                continue
            picks = d.get("picks") or []
            if not picks:
                continue
            amap, _ = _live_map(gw)
            if amap is None:
                continue
            hist = d.get("entry_history") or {}
            active_chip = d.get("active_chip") or ""
            capt_name, capt_pts, best_pts = _resolve_armband(picks, amap, active_chip)

            if active_chip.lower() == "bboost":
                bench_pts = 0
            else:
                bench = [p for p in picks if int(p.get("multiplier") or 0) == 0]
                if not bench:
                    bench = [p for p in picks if int(p.get("position", 99)) > 11]
                bench_pts = int(sum(amap.get(p.get("element"), 0) for p in bench))

            rows.append({
                "gw": int(gw),
                "points": int(hist.get("points") or 0),
                "transfers": int(hist.get("event_transfers") or 0),
                "hits": int(hist.get("event_transfers_cost") or 0),
                "captain": capt_name,
                "captain_pts": int(capt_pts),
                "best_captain_pts": int(best_pts),
                "captain_loss": int(best_pts - capt_pts),
                "bench_pts": bench_pts,
                "chip": active_chip or "—",
            })
    except Exception as e:
        log.warning("audit_entry failed: %s", e)
    return pd.DataFrame(rows)


def _lookup_pid(web_name, team, name_team, names):
    if web_name and team and (web_name, team) in name_team:
        return name_team[(web_name, team)]
    matches = [eid for eid, wn in names.items() if wn == web_name]
    return matches[0] if len(matches) == 1 else None


def audit_squad_snapshots():
    """Never raises: returns an empty DataFrame when nothing is auditable."""
    rows = []
    try:
        if not SQUAD_DIR.exists():
            return pd.DataFrame()
        boot = _bootstrap()
        names, name_team = boot["names"], boot["name_team"]
        for p in sorted(SQUAD_DIR.glob("gw*.json")):
            try:
                d = json.loads(p.read_text())
                gw = int(d.get("gw"))
            except Exception as e:
                log.warning("Squad snapshot %s unreadable: %s", p.name, e)
                continue
            amap, _ = _live_map(gw)
            if amap is None:
                continue
            xi = d.get("xi") or []
            proj = float(d.get("xi_proj_pts") or 0.0)
            actual, matched = 0.0, 0
            for r in xi:
                pid = _lookup_pid(r.get("web_name"), r.get("team"), name_team, names)
                if pid is not None:
                    actual += amap.get(pid, 0)
                    matched += 1
            capt = d.get("captain")
            capt_team = next((r.get("team") for r in xi if r.get("web_name") == capt), None)
            capt_pid = _lookup_pid(capt, capt_team, name_team, names)
            rows.append({
                "gw": gw,
                "XI projected": round(proj, 2),
                "XI actual (no cap)": round(actual, 2),
                "matched": f"{matched}/{len(xi)}",
                "error": round(proj - actual, 2),
                "captain": capt or "—",
                "captain actual": int(amap.get(capt_pid, 0)) if capt_pid else 0,
            })
    except Exception as e:
        log.warning("audit_squad_snapshots failed: %s", e)
        return pd.DataFrame()
    return pd.DataFrame(rows)