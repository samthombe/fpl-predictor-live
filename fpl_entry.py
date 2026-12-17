# fpl_entry.py -- FETCH A MANAGER'S REAL SQUAD FROM THE FPL ENTRY API
import requests

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://fantasy.premierleague.com/",
}
ENTRY_URL = "https://fantasy.premierleague.com/api/entry/{eid}/"
PICKS_URL = "https://fantasy.premierleague.com/api/entry/{eid}/picks/{event}/"


def entry_exists(entry_id):
    """Returns (http_status, meta_dict_or_None)."""
    r = requests.get(ENTRY_URL.format(eid=int(entry_id)), headers=HEADERS, timeout=30)
    if r.status_code == 200:
        d = r.json()
        first = d.get("player_first_name") or ""
        last = d.get("player_last_name") or ""
        return 200, {
            "team_name": d.get("name"),
            "manager": f"{first} {last}".strip(),
            "total_points": d.get("summary_overall_points"),
        }
    return r.status_code, None


def fetch_entry_picks(entry_id, events):
    """Try events in order; return (event, picks, statuses) for the first that works."""
    statuses = []
    for ev in events:
        try:
            r = requests.get(PICKS_URL.format(eid=int(entry_id), event=int(ev)),
                             headers=HEADERS, timeout=30)
            statuses.append(f"GW{ev}:{r.status_code}")
            if r.status_code == 200:
                d = r.json()
                picks = d.get("picks") or []
                if picks:
                    return int(ev), picks, statuses
        except Exception as e:
            statuses.append(f"GW{ev}:ERR({type(e).__name__})")
    raise ValueError("No picks found. " + ", ".join(statuses))