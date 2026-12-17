# fpl_entry.py -- FPL ENTRY API + LEAGUE RESOLVER + ALIAS-AWARE PASTE + BOOKMARKLET
import re
import requests

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://fantasy.premierleague.com/",
}
ENTRY_URL = "https://fantasy.premierleague.com/api/entry/{eid}/"
PICKS_URL = "https://fantasy.premierleague.com/api/entry/{eid}/picks/{event}/"
HISTORY_URL = "https://fantasy.premierleague.com/api/entry/{eid}/history/"
LEAGUE_URL = "https://fantasy.premierleague.com/api/leagues-classic/{lid}/standings/?page_standings={page}"

BOOKMARKLET = (
    "javascript:(async()=>{try{"
    "const e=prompt('Your FPL Entry ID (number in your team URL):');if(!e)return;"
    "const b=await(await fetch('/api/bootstrap-static/')).json();"
    "const map={};b.elements.forEach(p=>map[p.id]=p.web_name);"
    "const nx=b.events.find(x=>x.is_next)||b.events.filter(x=>!x.finished).pop()||b.events[b.events.length-1];"
    "let picks=null;"
    "for(const g of [nx.id,nx.id-1,nx.id+1]){"
    "const r=await fetch('/api/entry/'+e+'/picks/'+g+'/');"
    "if(r.ok){const d=await r.json();if(d.picks&&d.picks.length){picks=d.picks;break;}}}"
    "if(!picks){const h=await(await fetch('/api/entry/'+e+'/history/')).json();"
    "const rs=h.picks||[];if(rs.length){const last=Math.max(...rs.map(p=>p.round));"
    "picks=rs.filter(p=>p.round===last);}}"
    "if(!picks||!picks.length){alert('No lineup found for this entry.');return;}"
    "const names=picks.map(p=>map[p.element]).filter(Boolean);"
    "await navigator.clipboard.writeText(names.join(', '));"
    "alert('Copied '+names.length+' players. Paste into FPL Edge Squad Link.');}"
    "catch(err){alert('Error: '+err.message);}})();"
)


def entry_exists(entry_id):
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


def fetch_entry_history_latest(entry_id):
    r = requests.get(HISTORY_URL.format(eid=int(entry_id)), headers=HEADERS, timeout=30)
    if r.status_code != 200:
        raise ValueError(f"history HTTP {r.status_code}")
    d = r.json()
    picks = d.get("picks") or []
    if not picks:
        raise ValueError("history has no picks")
    rounds = [p.get("round") for p in picks if p.get("round")]
    last = max(rounds)
    sel = [p for p in picks if p.get("round") == last]
    return int(last), sel


def league_standings(league_id, pages=5):
    entries = []
    for page in range(1, pages + 1):
        r = requests.get(LEAGUE_URL.format(lid=int(league_id), page=page),
                         headers=HEADERS, timeout=30)
        if r.status_code != 200:
            break
        d = r.json()
        st = d.get("standings") or {}
        results = st.get("results") or []
        if not results:
            break
        for e in results:
            entries.append({
                "entry": e.get("entry"),
                "entry_name": e.get("entry_name"),
                "player_name": e.get("player_name"),
                "total": e.get("total"),
            })
        if not st.get("has_next"):
            break
    return entries


def find_entry_in_league(league_id, query, pages=5):
    q = (query or "").strip().lower()
    hits = []
    for e in league_standings(league_id, pages=pages):
        en = (e.get("entry_name") or "").lower()
        pn = (e.get("player_name") or "").lower()
        if q and (q in en or q in pn):
            hits.append(e)
    return hits


def parse_squad_text(raw, players_df):
    """Match pasted names via web_name, full name, or surname aliases."""
    tokens = [t.strip() for t in re.split(r"[,\n;]+", raw or "") if t.strip()]
    names = players_df["web_name"].astype(str).tolist()
    alias = {}
    for n in names:
        alias[n.lower()] = n
    if {"first_name", "second_name"} <= set(players_df.columns):
        for _, r in players_df.iterrows():
            wn = str(r["web_name"])
            fn = str(r.get("first_name") or "").strip().lower()
            sn = str(r.get("second_name") or "").strip().lower()
            if sn:
                alias.setdefault(sn, wn)
            if fn and sn:
                alias.setdefault(f"{fn} {sn}", wn)
                alias.setdefault(f"{fn}{sn}", wn)
    lower = {n.lower(): n for n in names}
    matched, missing = [], []
    for t in tokens:
        tl = t.lower()
        if tl in lower:
            matched.append(lower[tl])
            continue
        if tl in alias:
            matched.append(alias[tl])
            continue
        hits = [n for n in names if tl in n.lower() or n.lower() in tl]
        if len(hits) == 1:
            matched.append(hits[0])
        elif len(hits) > 1:
            pref = [n for n in hits if n.lower() == tl.split()[-1]]
            matched.append(pref[0] if pref else hits[0])
        else:
            missing.append(t)
    seen, out = set(), []
    for m in matched:
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out, missing