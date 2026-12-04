# data_loader.py -- ROBUST CLOUD DATA LAYER (6-tuple return)
import requests
import numpy as np
import pandas as pd

BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FIXTURE_URL = "https://fantasy.premierleague.com/api/fixtures/"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://fantasy.premierleague.com/",
}

NUMERIC_DEFAULTS = {
    "id": 0, "team_code": 0, "element_type": 0, "now_cost": 0,
    "chance_of_playing_next_round": 100.0, "selected_by_percent": 0.0,
    "form": 0.0, "points_per_game": 0.0, "event_points": 0,
    "minutes": 0, "starts": 0, "goals_scored": 0, "assists": 0,
    "bonus": 0, "clean_sheets": 0, "expected_goals": 0.0,
    "expected_assists": 0.0, "total_points": 0,
}


def _fetch_json(url):
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


def _select_next_fixtures(fixtures_list, events_df):
    if not fixtures_list:
        return [], None
    ev = events_df.copy() if events_df is not None else pd.DataFrame()
    target = None
    if not ev.empty and "id" in ev.columns:
        ev["id"] = pd.to_numeric(ev["id"], errors="coerce")
        ev = ev.dropna(subset=["id"]).sort_values("id")
        if "is_next" in ev.columns:
            nxt = ev[ev["is_next"].astype(str).str.lower().isin(["true", "1"])]
            if not nxt.empty:
                target = int(nxt.iloc[0]["id"])
        if target is None and "deadline_time" in ev.columns:
            dl = pd.to_datetime(ev["deadline_time"], errors="coerce", utc=True)
            fut = ev[dl > pd.Timestamp.now(tz="UTC")]
            if not fut.empty:
                target = int(fut.iloc[0]["id"])
        if target is None and "finished" in ev.columns:
            fin = ev["finished"].astype(str).str.lower().isin(["true", "1", "t", "yes"])
            pend = ev[~fin]
            if not pend.empty:
                target = int(pend.iloc[0]["id"])
        if target is None:
            target = int(ev["id"].max()) + 1
    if target is None:
        target = max((int(f.get("event") or 0) for f in fixtures_list), default=0)
    filtered = [f for f in fixtures_list if f.get("event") == target]
    if not filtered:
        evs = sorted({int(f.get("event") or 0) for f in fixtures_list if f.get("event")})
        upcoming = [e for e in evs if e >= target]
        if upcoming:
            target = upcoming[0]
            filtered = [f for f in fixtures_list if f.get("event") == target]
    print(f"DEBUG: selected GW {target}, {len(filtered)} fixtures", flush=True)
    return filtered, target


def load_raw_data():
    boot = _fetch_json(BOOTSTRAP_URL)
    players = pd.DataFrame(boot.get("elements", []))
    teams = pd.DataFrame(boot.get("teams", []))
    events = pd.DataFrame(boot.get("events", []))
    fixtures = _fetch_json(FIXTURE_URL)
    debug = {
        "raw_player_count": len(players),
        "top_level_keys": list(boot.keys()),
        "has_now_cost": "now_cost" in players.columns,
        "status_value_counts": (players["status"].value_counts().to_dict()
                                if "status" in players.columns else {}),
        "sample_element": (players.iloc[0].to_dict() if len(players) else None),
    }
    return players, teams, events, fixtures, debug


def clean_players(players, teams):
    p = players.copy()
    if p.empty:
        return p, p

    for col, default in NUMERIC_DEFAULTS.items():
        if col not in p.columns:
            p[col] = default
        p[col] = pd.to_numeric(p[col], errors="coerce").fillna(default)

    pos_map = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
    p["position"] = p["element_type"].map(pos_map).fillna("MID")

    p["team"] = ""
    if not teams.empty and {"code", "short_name"} <= set(teams.columns):
        t = teams[["code", "short_name"]].copy()
        t["code"] = pd.to_numeric(t["code"], errors="coerce")
        code_map = dict(zip(t["code"].dropna().astype(int), t["short_name"]))
        p["team_code"] = pd.to_numeric(p["team_code"], errors="coerce").fillna(0).astype(int)
        p["team"] = p["team_code"].map(code_map).fillna("")

    if "status" in p.columns:
        p["status"] = p["status"].astype(str).str.lower()
    else:
        p["status"] = "a"
    p["chance_pct"] = p["chance_of_playing_next_round"].fillna(100.0)
    p["selected_by_percent"] = p["selected_by_percent"].clip(0, 100)
    p["price_m"] = p["now_cost"] / 10.0

    all_cleaned = p.copy()
    mask = p["status"].isin(["a", "d"]) & (p["chance_pct"] >= 25)
    cleaned = p[mask].copy()
    return cleaned, all_cleaned


def load_clean_data():
    players, teams, events, fixtures, debug = load_raw_data()
    cleaned, all_cleaned = clean_players(players, teams)
    next_fixtures, next_gw = _select_next_fixtures(fixtures, events)
    debug["next_gw"] = next_gw
    debug["fixtures_used"] = len(next_fixtures)
    return cleaned, teams, events, next_fixtures, debug, all_cleaned