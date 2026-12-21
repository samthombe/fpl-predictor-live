# track_record_job.py -- SNAPSHOT PROJECTIONS BEFORE DEADLINE, SCORE THEM AFTER RESULTS
from datetime import datetime, timezone
import pandas as pd

from data_loader import load_clean_data
from predictor import project_players
from accuracy import snapshot_predictions, score_all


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
            if 0.75 <= hours <= 30.0:
                n = snapshot_predictions(df, gw)
                print(f"Snapshot GW{gw}: {n} players ({hours:.1f}h to deadline)", flush=True)
            else:
                print(f"Outside snapshot window ({hours:.1f}h to GW{gw} deadline)", flush=True)

    summary, details = score_all(fetch=True)
    print(f"Scored gameweeks: {len(summary)}", flush=True)
    if not summary.empty:
        print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()