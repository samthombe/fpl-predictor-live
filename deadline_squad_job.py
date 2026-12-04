# deadline_squad_job.py -- AUTO DEADLINE-DAY SQUAD GENERATOR
import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

from data_loader import load_clean_data
from predictor import project_players
from optimizer import optimize_squad, pick_starting_xi

BASE_DIR = Path(__file__).resolve().parent
LATEST = BASE_DIR / "squad_latest.json"
HIST_DIR = BASE_DIR / "squad_history"
WINDOW_OPEN_H = 30.0    # start generating 30h before deadline
WINDOW_CLOSE_H = 0.75   # final run ~45min before deadline
MIN_GAP_MIN = 55.0      # don't regenerate more often than ~hourly


def log(m):
    print(m, flush=True)


def _recs(df):
    cols = [c for c in ["web_name", "position", "team", "price_m",
                        "projected_points", "predicted_floor",
                        "predicted_ceiling", "selected_by_percent"] if c in df.columns]
    return df[cols].round(3).to_dict("records")


def main():
    now = datetime.now(timezone.utc)
    players, teams, events, fixtures, debug, _ = load_clean_data()
    gw = debug.get("next_gw")
    if not gw:
        log("No next GW found; exiting.")
        return
    ev = events.copy()
    ev["id"] = pd.to_numeric(ev["id"], errors="coerce")
    row = ev[ev["id"] == int(gw)]
    if row.empty or "deadline_time" not in ev.columns:
        log("No deadline_time available; exiting.")
        return
    deadline = pd.to_datetime(row.iloc[0]["deadline_time"], utc=True)
    hours_left = (deadline - now).total_seconds() / 3600.0
    log(f"GW{gw} deadline in {hours_left:.1f}h.")

    if not (WINDOW_CLOSE_H <= hours_left <= WINDOW_OPEN_H):
        log("Outside deadline window; nothing to do.")
        return
    if LATEST.exists():
        try:
            meta = json.loads(LATEST.read_text())
            if int(meta.get("gw", -1)) == int(gw):
                gen = pd.to_datetime(meta["generated_at"], utc=True)
                if (now - gen).total_seconds() / 60.0 < MIN_GAP_MIN:
                    log("Fresh squad already generated this hour; skipping.")
                    return
        except Exception:
            pass

    df = project_players(players, teams, fixtures)
    d = df.sort_values("projected_points", ascending=False).reset_index(drop=True)
    squad = optimize_squad(d, budget=100.0, max_per_team=3)
    xi = pick_starting_xi(squad)

    key = lambda r: f"{r['web_name']}|{r['team']}"
    xi_keys = {key(r) for r in xi.to_dict("records")}
    squad = squad.copy()
    squad["in_xi"] = [key(r) in xi_keys for r in squad.to_dict("records")]
    xi_df, bench_df = squad[squad["in_xi"]], squad[~squad["in_xi"]]

    top = xi_df.sort_values("predicted_ceiling", ascending=False)
    captain = top.iloc[0]["web_name"] if len(top) else None
    vice = top.iloc[1]["web_name"] if len(top) > 1 else None
    diffs = xi_df[xi_df["selected_by_percent"] < 10.0].sort_values("predicted_ceiling", ascending=False)
    differential = diffs.iloc[0]["web_name"] if len(diffs) else None

    payload = {
        "gw": int(gw),
        "deadline_time": deadline.isoformat(),
        "generated_at": now.isoformat(),
        "hours_before_deadline": round(hours_left, 2),
        "budget": 100.0,
        "squad_proj_pts": round(float(squad["projected_points"].sum()), 2),
        "xi_proj_pts": round(float(xi_df["projected_points"].sum()), 2),
        "cost": round(float(squad["price_m"].sum()), 1),
        "captain": captain,
        "vice": vice,
        "differential": differential,
        "xi": _recs(xi_df),
        "bench": _recs(bench_df),
    }
    LATEST.write_text(json.dumps(payload, indent=2))
    HIST_DIR.mkdir(exist_ok=True)
    (HIST_DIR / f"gw{int(gw)}.json").write_text(json.dumps(payload, indent=2))
    log(f"Wrote deadline squad for GW{gw} ({hours_left:.1f}h to deadline).")


if __name__ == "__main__":
    main()