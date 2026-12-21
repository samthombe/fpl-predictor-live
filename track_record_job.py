# track_record_job.py -- SNAPSHOT PROJECTIONS BEFORE DEADLINE, SCORE THEM AFTER RESULTS
from datetime import datetime, timezone
import pandas as pd

from data_loader import load_clean_data
from predictor import project_players
from accuracy import snapshot_predictions, score_all, load_snapshot, list_snapshots


# Capture in the ~36h before deadline, or once just after if the window was missed.
SNAPSHOT_OPEN_H = 36.0
SNAPSHOT_CLOSE_H = 0.75
CATCHUP_AFTER_H = 12.0


def main():
    players, teams, events, fixtures, debug, _ = load_clean_data()
    gw = debug.get("next_gw")
    df = project_players(players, teams, fixtures)
    now = datetime.now(timezone.utc)

    if gw:
        ev = events.copy()
        ev["id"] = pd.to_numeric(ev["id"], errors="coerce")
        row = ev[ev["id"] == int(gw)]
        if not row.empty and "deadline_time" in ev.columns:
            dl = pd.to_datetime(row.iloc[0]["deadline_time"], utc=True)
            hours = (dl - now).total_seconds() / 3600.0
            already = load_snapshot(gw) is not None
            in_window = SNAPSHOT_CLOSE_H <= hours <= SNAPSHOT_OPEN_H
            catchup = (not already) and (-CATCHUP_AFTER_H <= hours < SNAPSHOT_CLOSE_H)
            if in_window or catchup:
                n = snapshot_predictions(df, gw)
                tag = "catch-up" if catchup else "pre-deadline"
                print(f"Snapshot GW{gw} ({tag}): {n} players ({hours:.1f}h to deadline)", flush=True)
            else:
                print(f"Outside snapshot window ({hours:.1f}h to GW{gw} deadline; "
                      f"stored={already})", flush=True)

    summary, details = score_all(fetch=True)
    print(f"Snapshots on disk: {len(list_snapshots())}", flush=True)
    print(f"Scored gameweeks: {len(summary)}", flush=True)
    if not summary.empty:
        print(summary.to_string(index=False), flush=True)
        pending = [gw for gw, d in details.items() if not d.get("final")]
        if pending:
            print(f"Provisional (will re-score): {pending}", flush=True)


if __name__ == "__main__":
    main()
