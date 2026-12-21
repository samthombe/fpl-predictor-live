# app.py -- FPL EDGE: SQUAD LINK + PROJECTIONS + SQUAD + CAPTAINCY + NEWS + CHIPS + TRANSFERS + MY SQUAD + TRACK RECORD
import html
import json as _json
from pathlib import Path as _Path
import streamlit as st
import pandas as pd
import numpy as np

from data_loader import load_clean_data
from predictor import project_players, LAST_DEBUG
from optimizer import optimize_squad, pick_starting_xi
from news_parser import availability_report
from chip_planner import (get_all_fixtures, build_matrix, windows, swing, recommendations,
                          project_matrix, squad_chip_gains, optimize_chip_schedule)
from transfer_simulator import (analyze_transfer, CAPTAIN_NONE, CAPTAIN_IN, CAPTAIN_SWAP,
                                find_best_transfers)
from fpl_entry import (fetch_entry_picks, fetch_entry_context, parse_squad_text,
                       find_entry_in_league, BOOKMARKLET, ALL_CHIPS)
from squad_optimiser import optimise_squad as _optimise_squad
from accuracy import (score_all, list_snapshots, audit_entry, audit_squad_snapshots, PALETTE)

st.set_page_config(page_title="FPL Edge", page_icon="🏆", layout="wide")

CSS = """
<style>
:root{
  --pitch:#00E5A0; --volt:#7CFF4F; --amber:#FFB020; --danger:#FF4D6D;
  --info:#38BDF8; --magenta:#F472B6; --violet:#A78BFA; --cyan:#22D3EE;
  --ink:#0B1220; --surface:#121A2B; --line:#22304A;
}
[data-testid="stAppViewContainer"]{
  background:
    radial-gradient(1200px 500px at 85% -10%, rgba(0,229,160,.14), transparent 60%),
    radial-gradient(900px 420px at -10% 20%, rgba(56,189,248,.12), transparent 60%),
    linear-gradient(180deg,#0B1220 0%,#0D1526 55%,#0B1220 100%);
}
[data-testid="stHeader"]{background:transparent;}
.hero{
  padding:22px 26px;border:1px solid var(--line);border-radius:18px;margin-bottom:14px;
  background:linear-gradient(120deg,rgba(0,229,160,.16),rgba(56,189,248,.10) 45%,rgba(244,114,182,.12));
  box-shadow:0 10px 40px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.06);
}
.hero h1{margin:0;font-size:2rem;letter-spacing:.5px;
  background:linear-gradient(90deg,#7CFF4F,#00E5A0 40%,#38BDF8);
  -webkit-background-clip:text;background-clip:text;color:transparent;}
.hero p{margin:6px 0 0;color:#B9C6DA;}
.gw-badge{display:inline-block;margin-top:10px;padding:6px 14px;border-radius:999px;
  border:1px solid rgba(0,229,160,.5);color:#7CFF4F;font-weight:700;letter-spacing:1px;
  background:rgba(0,229,160,.08);}
[data-testid="stTabs"] [role="tab"]{
  border-radius:12px 12px 0 0;border:1px solid var(--line);border-bottom:none;
  background:#0F1728;color:#9FB0C8;font-weight:600;padding:10px 16px;}
[data-testid="stTabs"] [role="tab"][aria-selected="true"]{
  background:linear-gradient(180deg,rgba(0,229,160,.18),rgba(18,26,43,.9));
  color:#7CFF4F;border-color:rgba(0,229,160,.45);}
[data-testid="stMetric"]{
  background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:12px 16px;}
[data-testid="stMetricValue"]{color:#E8EEF7;}
[data-testid="stMetricLabel"]{color:#8FA2BC;}
.pill{display:inline-block;padding:3px 10px;border-radius:999px;font-size:.72rem;
  font-weight:800;letter-spacing:.6px;margin-right:8px;}
.pill-out{background:rgba(255,77,109,.16);color:#FF8FA3;border:1px solid rgba(255,77,109,.5);}
.pill-doubt{background:rgba(255,176,32,.16);color:#FFD08A;border:1px solid rgba(255,176,32,.5);}
.news-card{border:1px solid var(--line);border-left:4px solid var(--danger);
  background:var(--surface);border-radius:12px;padding:12px 14px;margin-bottom:10px;}
.news-card.doubt{border-left-color:var(--amber);}
.news-card .who{font-weight:800;color:#E8EEF7;}
.news-card .meta{color:#8FA2BC;font-size:.8rem;margin-left:6px;}
.news-card .txt{display:block;margin-top:6px;color:#C6D3E6;font-size:.88rem;line-height:1.45;}
.chip-card{border:1px solid var(--line);border-radius:14px;padding:14px 16px;height:100%;
  background:linear-gradient(160deg,rgba(18,26,43,.95),rgba(15,23,40,.9));}
.chip-card h4{margin:0 0 6px;color:#9FB0C8;font-size:.8rem;letter-spacing:1.2px;text-transform:uppercase;}
.chip-card .val{font-size:1.35rem;font-weight:800;color:#7CFF4F;}
.chip-card .why{color:#B9C6DA;font-size:.85rem;margin-top:6px;line-height:1.45;}
.chip-card .tg{color:#8FA2BC;font-size:.78rem;margin-top:8px;}
.pitchboard{border:1px solid var(--line);border-radius:16px;padding:14px 16px;margin:6px 0 12px;
  background:repeating-linear-gradient(90deg,rgba(0,229,160,.05) 0 46px,transparent 46px 92px),
  linear-gradient(180deg,rgba(0,229,160,.10),rgba(11,18,32,.9));}
.prow{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:6px 0;}
.prow .pl{width:44px;color:#8FA2BC;font-size:.72rem;font-weight:800;letter-spacing:1px;}
.pchip{display:inline-flex;flex-direction:column;padding:5px 10px;border-radius:10px;
  font-weight:700;font-size:.82rem;color:#E8EEF7;border:1px solid var(--line);background:#121A2B;}
.pchip i{font-style:normal;font-size:.68rem;color:#8FA2BC;font-weight:600;}
.pchip.gk{border-color:rgba(255,176,32,.6);background:rgba(255,176,32,.12);}
.pchip.def{border-color:rgba(56,189,248,.6);background:rgba(56,189,248,.12);}
.pchip.mid{border-color:rgba(124,255,79,.6);background:rgba(124,255,79,.10);}
.pchip.fwd{border-color:rgba(244,114,182,.6);background:rgba(244,114,182,.12);}
*::-webkit-scrollbar{width:10px;height:10px;}
*::-webkit-scrollbar-track{background:#0D1526;border-radius:8px;}
*::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#00E5A0,#38BDF8);border-radius:8px;
  border:2px solid #0D1526;}
*::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#7CFF4F,#7DD3FC);}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data(ttl=300, show_spinner="Fetching FPL data...")
def get_data():
    return load_clean_data()


@st.cache_data(ttl=300, show_spinner="Loading fixture calendar...")
def get_fixtures_cached():
    return get_all_fixtures()


try:
    players, teams, events, fixtures, debug, all_players = get_data()
except Exception as e:
    st.error(f"Could not fetch FPL data: {e}")
    st.stop()

df = project_players(players, teams, fixtures)
next_gw = debug.get("next_gw")

_proj_cols = [c for c in ["projected_points", "predicted_floor", "predicted_ceiling",
                          "value", "fixture_factor"] if c in df.columns]
pool = all_players.merge(df[["id"] + _proj_cols], on="id", how="left")
for c in _proj_cols:
    pool[c] = pool[c].fillna(0.0)

st.markdown(
    f"<div class='hero'><h1>🏆 FPL EDGE</h1>"
    f"<p>Live ML projections · squad optimiser · captaincy matrix · injury awareness · chip timing · verified track record.</p>"
    f"<span class='gw-badge'>GAMEWEEK {next_gw if next_gw else '—'}</span></div>",
    unsafe_allow_html=True,
)

with st.expander("🧪 Engine & fixture debug"):
    st.json(LAST_DEBUG)
with st.expander("🔎 API debug"):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw elements", debug.get("raw_player_count", 0))
    c2.metric("Next GW", next_gw)
    c3.metric("Fixtures used", debug.get("fixtures_used", 0))
    c4.metric("Has now_cost", debug.get("has_now_cost"))
    st.json(debug.get("status_value_counts"))

if df.empty:
    st.error("No players after cleaning. Open the API debug panel.")
    st.stop()


# ---------- SQUAD LINK ----------
def _squad_rows(names):
    if not names:
        return pd.DataFrame()
    return pool[pool["web_name"].isin(names)].copy()


def _render_board():
    names = st.session_state.get("my_squad_names") or []
    if len(names) != 15:
        st.caption("No squad linked yet — import below and your pitch board appears here.")
        return
    rows = _squad_rows(names)
    capt = st.session_state.get("fpl_captain")
    vice = st.session_state.get("fpl_vice")
    label = st.session_state.get("squad_label") or "Your squad"
    parts = [f"<div class='pitchboard'><b style='color:#7CFF4F'>{html.escape(str(label))}</b>"]
    for pos, cls in [("GK", "gk"), ("DEF", "def"), ("MID", "mid"), ("FWD", "fwd")]:
        sub = rows[rows["position"] == pos]
        chips = []
        for _, r in sub.iterrows():
            badge = " Ⓒ" if r["web_name"] == capt else (" Ⓥ" if r["web_name"] == vice else "")
            chips.append(
                f"<span class='pchip {cls}'>{html.escape(str(r['web_name']))}{badge}"
                f"<i>{html.escape(str(r['team']))} · £{float(r['price_m']):.1f}</i></span>")
        parts.append(f"<div class='prow'><span class='pl'>{pos}</span>{''.join(chips)}</div>")
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)
    used = st.session_state.get("chips_used") or []
    left = [c for c in ALL_CHIPS if c not in used]
    val = st.session_state.get("squad_value")
    bank = st.session_state.get("squad_bank")
    extra = []
    if used:
        extra.append("Chips used: " + ", ".join(used))
    extra.append("Chips left: " + (", ".join(left) or "none"))
    if val is not None:
        extra.append(f"Team value £{val:.1f}m")
    if bank is not None:
        extra.append(f"Bank £{bank:.1f}m")
    st.caption(" · ".join(extra))


def _apply_squad(names, capt=None, vice=None, label="Your squad", source="paste"):
    prev = st.session_state.get("my_squad_names")
    if prev:
        st.session_state["squad_undo"] = prev
    st.session_state["my_squad_names"] = sorted(names)
    for k in ["my_squad", "chip_squad", "cap_squad"]:
        st.session_state[k] = sorted(names)
    st.session_state["fpl_captain"] = capt
    st.session_state["fpl_vice"] = vice
    st.session_state["squad_label"] = label
    st.session_state["squad_source"] = source
    st.success(f"Linked **{label}** — 15 players via {source}. "
               f"Captain: {capt or '—'} · Vice: {vice or '—'}. All personalised tabs updated.")


def _load_squad(eid):
    ctx = fetch_entry_context(eid)
    if ctx["status"] == 404:
        st.error("Entry ID not found in the CURRENT season (IDs reset each season). "
                 "Use the bookmarklet or league lookup below.")
        return
    if ctx["status"] != 200:
        st.error(f"FPL returned HTTP {ctx['status']} for this entry. Try again later.")
        return
    meta = ctx["meta"] or {}
    label = meta.get("team_name") or "Your squad"
    st.info(f"Entry {eid} this season = **{label}** ({meta.get('manager') or '?'}) · "
            f"value £{ctx['value']:.1f}m · bank £{ctx['bank']:.1f}m · "
            f"chips used: {', '.join(ctx['chips_used']) or 'none'}")
    try:
        id2name = dict(zip(pd.to_numeric(all_players["id"], errors="coerce"),
                           all_players["web_name"]))
        base = int(next_gw or 1)
        fin = events.copy()
        fin["id"] = pd.to_numeric(fin["id"], errors="coerce")
        if "finished" in fin.columns:
            done = fin[fin["finished"].astype(str).str.lower().isin(["true", "1"])]
        else:
            done = fin
        finished_ids = sorted(done["id"].dropna().astype(int).tolist(), reverse=True)[:5]
        evs = [base] + [e for e in finished_ids if e != base]
        ev, picks, statuses = fetch_entry_picks(eid, evs)
        names_loaded, capt, vice = [], None, None
        for pk in picks:
            nm = id2name.get(pk.get("element"))
            if nm:
                names_loaded.append(nm)
            if pk.get("is_captain"):
                capt = nm
            if pk.get("is_vice_captain"):
                vice = nm
        if len(names_loaded) == 15:
            st.session_state["fpl_entry_id"] = int(eid)
            st.session_state["chips_used"] = ctx["chips_used"]
            st.session_state["squad_value"] = ctx["value"]
            st.session_state["squad_bank"] = ctx["bank"]
            _apply_squad(names_loaded, capt, vice, label, f"entry {eid} (GW{ev})")
        else:
            st.warning(f"Found {len(names_loaded)} players; expected 15. Use the bookmarklet below.")
    except Exception as e:
        st.error(f"Picks endpoint returned no lineup ({e}). "
                 f"Use the bookmarklet (logged-in browser) or paste names below.")


with st.expander("🔗 Squad Link — import your real team",
                 expanded=not st.session_state.get("my_squad_names")):
    _render_board()
    mode = st.radio("Import method", ["Paste names", "Bookmarklet", "Entry ID",
                                      "League lookup", "Saved file"],
                    horizontal=True, key="squad_mode")

    if mode == "Paste names":
        raw = st.text_area("Player names — comma, newline or semicolon separated "
                           "(web names, full names or surnames all work)", height=100,
                           placeholder="Raya, Saliba, Gabriel, Salah, Mbeumo, Haaland, ...")
        if st.button("Preview match"):
            matched, missing = parse_squad_text(raw, pool)
            st.session_state["paste_preview"] = (matched, missing)
        if st.session_state.get("paste_preview"):
            matched, missing = st.session_state["paste_preview"]
            prev_rows = _squad_rows(matched)
            if not prev_rows.empty:
                st.dataframe(prev_rows[["web_name", "position", "team", "price_m"]]
                             .round(2), hide_index=True, use_container_width=True)
            if missing:
                st.warning(f"Unmatched: {', '.join(missing)}")
            if len(matched) == 15 and st.button("Apply this squad", type="primary"):
                _apply_squad(matched, label="Pasted squad", source="paste")
                st.session_state["paste_preview"] = None

    elif mode == "Bookmarklet":
        st.markdown("**One click, from your logged-in FPL tab:**")
        st.caption("1) Copy the code below. 2) Create a browser bookmark named 'Copy FPL Squad' "
                   "and paste it as the URL. 3) Open fantasy.premierleague.com (logged in), "
                   "click the bookmark, enter your entry ID. 4) Your 15 names land on the "
                   "clipboard — paste them in 'Paste names' mode.")
        st.code(BOOKMARKLET, language="javascript")

    elif mode == "Entry ID":
        eid = st.number_input("FPL Entry ID (current season)", min_value=0, step=1,
                              value=int(st.session_state.get("fpl_entry_id", 0)))
        if st.button("Load my squad from FPL"):
            if eid and eid > 0:
                _load_squad(eid)
            else:
                st.warning("Enter your Entry ID first.")

    elif mode == "League lookup":
        l1, l2 = st.columns([1, 2])
        with l1:
            lid = st.number_input("Classic League ID", min_value=0, step=1, value=0,
                                  help="From your league page URL: /leagues/ID/")
        with l2:
            lq = st.text_input("Your team name or manager name", "")
        if st.button("Find my current entry ID"):
            if lid and lid > 0 and lq.strip():
                hits = find_entry_in_league(lid, lq)
                if not hits:
                    st.warning("No matching entry in that league. Check spelling or try another league.")
                elif len(hits) == 1:
                    h = hits[0]
                    st.session_state["fpl_entry_id"] = int(h["entry"])
                    st.success(f"Found: {h['entry_name']} ({h['player_name']}) → entry {h['entry']}")
                    _load_squad(int(h["entry"]))
                else:
                    st.session_state["league_hits"] = hits
            else:
                st.warning("Enter a league ID and your team/manager name.")
        if st.session_state.get("league_hits"):
            opts = [f"{h['entry_name']} ({h['player_name']}) — {h['entry']}"
                    for h in st.session_state["league_hits"]]
            pick = st.selectbox("Multiple matches — pick yours", opts)
            if st.button("Load selected entry"):
                h = st.session_state["league_hits"][opts.index(pick)]
                st.session_state["fpl_entry_id"] = int(h["entry"])
                st.session_state["league_hits"] = None
                _load_squad(int(h["entry"]))

    else:
        up = st.file_uploader("Load a saved squad file (.json)", type=["json"])
        if up is not None and st.button("Load saved squad"):
            try:
                payload = _json.loads(up.read().decode("utf-8"))
                names = [n for n in payload.get("names", []) if n in set(pool["web_name"])]
                if len(names) == 15:
                    _apply_squad(names, payload.get("captain"), payload.get("vice"),
                                 payload.get("label", "Saved squad"), "saved file")
                else:
                    st.warning(f"File matched {len(names)}/15 live players.")
            except Exception as e:
                st.error(f"Could not read file: {e}")

    if st.session_state.get("my_squad_names"):
        b1, b2, b3 = st.columns(3)
        with b1:
            st.download_button("Save squad file",
                               _json.dumps({"names": st.session_state["my_squad_names"],
                                            "captain": st.session_state.get("fpl_captain"),
                                            "vice": st.session_state.get("fpl_vice"),
                                            "label": st.session_state.get("squad_label")},
                                           indent=2).encode(),
                               "my_fpl_squad.json", "application/json")
        with b2:
            if st.session_state.get("squad_undo") and st.button("Undo last import"):
                prev = st.session_state["squad_undo"]
                st.session_state["my_squad_names"] = prev
                for k in ["my_squad", "chip_squad", "cap_squad"]:
                    st.session_state[k] = prev
                st.session_state["squad_undo"] = None
                st.info("Reverted to previous squad.")
        with b3:
            if st.button("Clear linked squad"):
                st.session_state["my_squad_names"] = []
                for k in ["my_squad", "chip_squad", "cap_squad"]:
                    st.session_state[k] = []
                st.info("Squad cleared.")


tabs = st.tabs(["🔥 Projections", "🧠 Squad Builder", "🎯 Captaincy",
                "🚑 Availability & News", "🃏 Chip Planner", "⚖️ Transfer Lab",
                "🎒 My Squad", "📊 Track Record"])

# ---------------- PROJECTIONS ----------------
with tabs[0]:
    _sq_file = _Path(__file__).resolve().parent / "squad_latest.json"
    if _sq_file.exists():
        try:
            sq = _json.loads(_sq_file.read_text())
            if int(sq.get("gw", 0)) == int(next_gw or 0):
                st.subheader(f"🤖 Auto Deadline Squad — GW{sq['gw']}")
                st.caption(f"Generated automatically at {sq['generated_at'][:16]}Z "
                           f"({sq['hours_before_deadline']}h before deadline)")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("XI projected", sq["xi_proj_pts"])
                c2.metric("Squad cost", f"£{sq['cost']}m")
                c3.metric("Captain", sq["captain"] or "—")
                c4.metric("Differential", sq.get("differential") or "—")
                xdf = pd.DataFrame(sq["xi"])
                bdf = pd.DataFrame(sq["bench"])
                cols = [c for c in ["web_name", "position", "team", "price_m",
                                    "projected_points", "predicted_ceiling",
                                    "selected_by_percent"] if c in xdf.columns]
                st.markdown("**Starting XI**")
                st.dataframe(xdf[cols].round(2), hide_index=True, use_container_width=True)
                st.markdown("**Bench**")
                st.dataframe(bdf[cols].round(2), hide_index=True, use_container_width=True)
                st.markdown("---")
            else:
                st.info(f"🤖 Last auto-squad was for GW{sq.get('gw')}. A GW{next_gw} version "
                        f"will appear automatically as its deadline approaches.")
        except Exception as e:
            st.warning(f"Could not read auto deadline squad: {e}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Available players", len(df))
    c2.metric("Fixtures loaded", len(fixtures) if fixtures else 0)
    c3.metric("Top projected", f"{df.iloc[0]['web_name']} ({df.iloc[0]['projected_points']:.2f})")
    st.subheader("Top 50 projected players")
    show_cols = ["web_name", "position", "team", "price_m", "projected_points",
                 "predicted_floor", "predicted_ceiling", "value", "form",
                 "points_per_game", "fixture_factor", "chance_pct", "status",
                 "selected_by_percent"]
    cols = [c for c in show_cols if c in df.columns]
    st.dataframe(df[cols].head(50).round(2), use_container_width=True, hide_index=True)
    st.download_button("Download projections CSV", df.to_csv(index=False).encode(),
                       "fpl_projections.csv", "text/csv")

# ---------------- SQUAD BUILDER ----------------
with tabs[1]:
    st.subheader("Generate optimal squad")
    budget = st.slider("Budget (£m)", 80.0, 100.0,
                       float(min(100.0, max(80.0, st.session_state.get("squad_value", 100.0)))), 0.5)
    max_team = st.selectbox("Max players per team", [2, 3], index=1)
    if st.button("Optimize 15-player team", type="primary"):
        import traceback
        try:
            d = df.sort_values("projected_points", ascending=False).reset_index(drop=True)
            with st.spinner("Building legal 15-man squad..."):
                squad = optimize_squad(d, budget=budget, max_per_team=max_team)
            xi = pick_starting_xi(squad)
            c1, c2, c3 = st.columns(3)
            c1.metric("Squad pts", f"{squad['projected_points'].sum():.2f}")
            c2.metric("Cost", f"£{squad['price_m'].sum():.1f}m")
            c3.metric("Bank", f"£{budget - squad['price_m'].sum():.1f}m")
            st.markdown(f"### ⚽ Starting XI — {xi['projected_points'].sum():.2f} pts")
            cols = [c for c in ["web_name", "position", "team", "price_m", "projected_points",
                                "predicted_floor", "predicted_ceiling", "selected_by_percent"]
                    if c in xi.columns]
            st.dataframe(xi[cols].round(2), use_container_width=True, hide_index=True)
            st.markdown("### 🪑 Full 15-man squad")
            st.dataframe(squad[cols].round(2), use_container_width=True, hide_index=True)
            st.download_button("Download squad CSV", squad.to_csv(index=False).encode(),
                               f"fpl_squad_gw{next_gw}.csv", "text/csv")
        except Exception as e:
            msg = str(e).strip() or f"{type(e).__name__} (no message)"
            st.error(f"Optimizer failed: {msg}")
            with st.expander("🔬 Traceback"):
                st.code(traceback.format_exc())

# ---------------- CAPTAINCY ----------------
with tabs[2]:
    st.subheader("Captaincy recommendations")
    cap = df.copy()
    if {"predicted_floor", "predicted_ceiling"} <= set(cap.columns):
        st.markdown("#### 🌍 Market scan (league-wide)")
        a, b, c, d = st.columns(4)
        with a:
            st.markdown("**🛡️ Safest (max floor)**")
            t = cap.nlargest(3, "predicted_floor")[["web_name", "position", "team", "predicted_floor"]]
            st.dataframe(t.round(2), hide_index=True, use_container_width=True)
        with b:
            st.markdown("**🚀 Upside (max ceiling)**")
            t = cap.nlargest(3, "predicted_ceiling")[["web_name", "position", "team", "predicted_ceiling"]]
            st.dataframe(t.round(2), hide_index=True, use_container_width=True)
        with c:
            st.markdown("**💎 Differentials (<10% own)**")
            if "selected_by_percent" in cap.columns:
                t = cap[(cap["selected_by_percent"] < 10) & (cap["predicted_ceiling"] > 7)] \
                    .nlargest(3, "predicted_ceiling")
                if not t.empty:
                    t = t[["web_name", "position", "team", "predicted_ceiling", "selected_by_percent"]]
                    t.columns = ["Player", "Pos", "Team", "Ceiling", "Own%"]
                    st.dataframe(t.round(2), hide_index=True, use_container_width=True)
                else:
                    st.write("No strong differentials this week.")
            else:
                st.warning("Ownership data missing.")
        with d:
            st.markdown("**⚖️ Value (ceiling / £m)**")
            v = cap.head(50).copy()
            if "price_m" in v.columns and v["price_m"].min() > 0:
                v["cpm"] = v["predicted_ceiling"] / v["price_m"]
                t = v.nlargest(3, "cpm")[["web_name", "team", "predicted_ceiling", "price_m", "cpm"]]
                t.columns = ["Player", "Team", "Ceiling", "Price", "Pts/£m"]
                st.dataframe(t.round(2), hide_index=True, use_container_width=True)
    else:
        st.warning("Captaincy matrix needs floor/ceiling from the ML models.")

    st.markdown("#### 🎒 Your squad's captaincy plan")
    cap_names = sorted(pool["web_name"].unique().tolist())
    c1, c2 = st.columns([3, 1])
    with c1:
        cap_squad = st.multiselect("Select your 15 players", cap_names,
                                   key="cap_squad", max_selections=15)
    with c2:
        cap_horizon = st.slider("Horizon (GWs)", 1, 6, 3)

    if len(cap_squad) == 15:
        sq = pool[pool["web_name"].isin(cap_squad)]
        if len(sq) == 15:
            pa, pb, pc, pd_ = st.columns(4)
            with pa:
                st.markdown("**🛡️ Safest (your squad)**")
                t = sq.nlargest(3, "predicted_floor")[["web_name", "position", "predicted_floor"]]
                st.dataframe(t.round(2), hide_index=True, use_container_width=True)
            with pb:
                st.markdown("**🚀 Upside (your squad)**")
                t = sq.nlargest(3, "predicted_ceiling")[["web_name", "position", "predicted_ceiling"]]
                st.dataframe(t.round(2), hide_index=True, use_container_width=True)
            with pc:
                st.markdown("**💎 Differentials (your squad)**")
                t = sq[(sq["selected_by_percent"] < 10) & (sq["predicted_ceiling"] > 5)] \
                    .nlargest(3, "predicted_ceiling")
                if not t.empty:
                    st.dataframe(t[["web_name", "position", "predicted_ceiling",
                                    "selected_by_percent"]].round(2),
                                 hide_index=True, use_container_width=True)
                else:
                    st.write("No differentials owned.")
            with pd_:
                st.markdown("**⚖️ Value (your squad)**")
                v = sq.copy()
                v["cpm"] = v["predicted_ceiling"] / v["price_m"].replace(0, np.nan)
                t = v.nlargest(3, "cpm")[["web_name", "price_m", "predicted_ceiling", "cpm"]]
                st.dataframe(t.round(2), hide_index=True, use_container_width=True)

            start = int(next_gw or 1)
            try:
                all_fx = get_fixtures_cached()
                _, fdr_c, cnt_c = build_matrix(all_fx, teams, start, cap_horizon)
                P = project_matrix(pool, fdr_c, cnt_c, start, cap_horizon)
                Psq = P.loc[sq.index]
                gws = list(Psq.columns)
                own = sq["selected_by_percent"].to_numpy(dtype=float)
                lev = 1.0 - np.clip(own, 0, 100) / 100.0
                cap_next = 2.0 * Psq.iloc[:, 0].to_numpy()
                cap_tot = 2.0 * Psq.sum(axis=1).to_numpy()
                dbl = (cnt_c.reindex(sq["team"]).fillna(0).to_numpy() >= 2).sum(axis=1)
                score_next = cap_next * lev

                tbl = pd.DataFrame({
                    "Player": sq["web_name"].to_numpy(),
                    "Pos": sq["position"].to_numpy(),
                    "Team": sq["team"].to_numpy(),
                    "Own%": own,
                    f"GW{gws[0]} cap": cap_next,
                    f"{cap_horizon}GW cap total": cap_tot,
                    "DGWs": dbl,
                    "Leverage": score_next,
                }).sort_values("Leverage", ascending=False)

                st.markdown(f"**Captain horizon (next {cap_horizon} GWs, doubles counted):**")
                st.dataframe(tbl.round(2), hide_index=True, use_container_width=True)
                st.caption("Leverage = next-GW captain points × (1 − ownership). "
                           "High leverage = big rank swing if he delivers.")

                cand = tbl[tbl[f"GW{gws[0]} cap"] > 0]
                if not cand.empty:
                    capt = cand.iloc[0]
                    vice_pool = cand[cand["Team"] != capt["Team"]]
                    if not vice_pool.empty:
                        vice = vice_pool.iloc[0]
                    elif len(cand) > 1:
                        vice = cand.iloc[1]
                    else:
                        vice = None
                    msg = f"🎯 Captain: **{capt['Player']}** ({capt['Team']}, {capt['Own%']:.1f}% owned)"
                    if vice is not None:
                        msg += f" · Vice: **{vice['Player']}** ({vice['Team']}) — different club to hedge blanks"
                    st.success(msg)
                    dgw_rows = tbl[tbl["DGWs"] > 0]
                    if not dgw_rows.empty:
                        st.info("🃏 Triple Captain candidates in your squad (doubles in window): "
                                + ", ".join(dgw_rows["Player"].head(4).tolist()))
                else:
                    st.warning("No squad player has a fixture next GW — check the blank gameweek table.")
            except Exception as e:
                st.error(f"Captain horizon failed: {type(e).__name__}: {e}")
        else:
            st.warning("Could not match all 15 names to live players.")
    else:
        st.caption("Select exactly 15 players above to unlock personalised captaincy.")

# ---------------- AVAILABILITY & NEWS ----------------
with tabs[3]:
    st.subheader("Availability & injury news")
    ap = all_players.merge(
        df[["id", "projected_points", "predicted_floor", "predicted_ceiling"]],
        on="id", how="left")
    for c in ["projected_points", "predicted_floor", "predicted_ceiling"]:
        ap[c] = ap[c].fillna(0.0)
    flagged, summ = availability_report(ap)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🚫 Out", summ["out"])
    c2.metric("⚠️ Doubt", summ["doubt"])
    c3.metric("👁 Monitor", summ["monitor"])
    c4.metric("🆕 Fresh (24h)", summ["fresh24"])
    st.caption("Projections are already chance-adjusted; this panel shows WHY and how recent the news is.")

    f1, f2 = st.columns([1, 2])
    tier = f1.selectbox("Risk tier", ["All", "Out", "Doubt", "Monitor"])
    q = f2.text_input("Search player / club / news", "")
    view = flagged.copy()
    if tier != "All":
        view = view[view["risk_tier"] == tier]
    if q:
        ql = q.lower()
        mask = (view["web_name"].str.lower().str.contains(ql)
                | view["team"].astype(str).str.lower().str.contains(ql)
                | view["news"].str.lower().str.contains(ql))
        view = view[mask]

    cards = view[view["risk_tier"].isin(["Out", "Doubt"])].head(6)
    for _, r in cards.iterrows():
        cls = "news-card" + (" doubt" if r["risk_tier"] == "Doubt" else "")
        pill = "pill-doubt" if r["risk_tier"] == "Doubt" else "pill-out"
        age = r["news_age_h"]
        age_txt = f"{age:.0f}h ago" if age is not None else "date n/a"
        st.markdown(
            f"<div class='{cls}'><span class='pill {pill}'>{r['risk_tier'].upper()}</span>"
            f"<span class='who'>{html.escape(str(r['web_name']))}</span>"
            f"<span class='meta'>{html.escape(str(r['team']))} · {r['position']} · "
            f"{r['chance_pct']:.0f}% · {age_txt}</span>"
            f"<span class='txt'>{html.escape(str(r['news']) or 'No detail provided.')}</span></div>",
            unsafe_allow_html=True,
        )

    if view.empty:
        st.success("No flagged players match this filter — squad availability is clean.")
    else:
        cols = [c for c in ["web_name", "team", "position", "status_label", "risk_tier",
                            "chance_pct", "news_age_h", "projected_points", "news"]
                if c in view.columns]
        st.dataframe(view[cols].round(1), use_container_width=True, hide_index=True)

# ---------------- CHIP PLANNER ----------------
with tabs[4]:
    st.subheader("Chip timing & fixture outlook")
    horizon = st.slider("Look-ahead (gameweeks)", 3, 8, 6)
    start = int(next_gw or 1)
    try:
        all_fx = get_fixtures_cached()
    except Exception as e:
        st.error(f"Could not load fixture calendar: {e}")
        all_fx = []

    if all_fx:
        disp, fdr, cnt = build_matrix(all_fx, teams, start, horizon)
        rec, blanks, doubles, playing = recommendations(fdr, cnt, df, start, horizon)

        st.markdown("#### 🃏 Recommended chip windows (league-wide)")
        cols = st.columns(4)
        for col, chip in zip(cols, ["Bench Boost", "Triple Captain", "Free Hit", "Wildcard"]):
            r = rec[chip]
            targets = ", ".join(r["targets"]) or "—"
            col.markdown(
                f"<div class='chip-card'><h4>{chip}</h4>"
                f"<div class='val'>{html.escape(str(r['headline']))}</div>"
                f"<div class='why'>{html.escape(str(r['rationale']))}</div>"
                f"<div class='tg'>Focus: {html.escape(targets)}</div></div>",
                unsafe_allow_html=True,
            )

        st.markdown("#### 📅 Blank / Double gameweeks")
        st.dataframe(windows(cnt), use_container_width=True, hide_index=True)

        st.markdown("#### 🗓 Fixture difficulty matrix (next %d GWs)" % horizon)
        st.dataframe(disp, use_container_width=True)

        def _fdr_css(v):
            if pd.isna(v):
                return "background-color:#121A2B;color:#5A6B85;"
            stops = {1: (0, 229, 160), 2: (124, 255, 79), 3: (255, 176, 32),
                     4: (255, 122, 69), 5: (255, 77, 109)}
            k = int(max(1, min(5, round(float(v)))))
            r, g, b = stops[k]
            return f"background-color:rgba({r},{g},{b},0.22);color:#E8EEF7;font-weight:700;"

        styled = fdr.style.map(_fdr_css).format(lambda v: "—" if pd.isna(v) else f"{v:.1f}")
        st.dataframe(styled, use_container_width=True)

        st.markdown("#### 🔄 Fixture swings (easing = negative delta)")
        sw = swing(fdr, start, horizon).sort_values("delta")
        st.dataframe(sw.head(12).round(2), use_container_width=True, hide_index=True)

        st.markdown("#### 🎒 Personalised chip plan")
        names = sorted(pool["web_name"].unique().tolist())
        chip_squad = st.multiselect("Select your 15 players to unlock your personal season schedule",
                                    names, key="chip_squad", max_selections=15)
        if len(chip_squad) == 15:
            sq_df = pool[pool["web_name"].isin(chip_squad)]
            if len(sq_df) == 15:
                gains = squad_chip_gains(sq_df, pool, fdr, cnt, start, horizon)
                gtable = pd.DataFrame({k: v for k, v in gains.items()})
                gtable.index.name = "GW"
                st.markdown("**Expected chip gain per gameweek (points):**")
                st.dataframe(gtable, use_container_width=True)

                gws = list(gains["Bench Boost"].index)
                total, assign = optimize_chip_schedule(gains, gws)
                st.markdown(f"**Optimal season schedule (one chip per GW) — total value +{total:.2f} pts:**")
                for chip in ["Wildcard", "Bench Boost", "Triple Captain", "Free Hit"]:
                    val = assign.get(chip)
                    if val:
                        st.write(f"- **{chip}** → GW{val[0]} (expected +{val[1]:.2f} pts)")
                    else:
                        st.write(f"- **{chip}** → not worth using inside this window")
                st.caption("Bench Boost = your bench's points that GW. Free Hit = gap between a perfect "
                           "one-week team and your squad. Triple Captain = extra points from doubling your "
                           "best captain (ownership-weighted). Wildcard = cumulative gap you can close "
                           "from that GW onward.")
            else:
                st.warning("Could not match all 15 names to live players.")
        else:
            st.caption("Select exactly 15 players above to see your personalised chip schedule.")
    else:
        st.info("Fixture calendar unavailable; chip windows cannot be computed right now.")

# ---------------- TRANSFER LAB ----------------
with tabs[5]:
    st.subheader("Transfer Lab — hit analysis")
    st.caption("Sell one player, buy another, and see exactly when the points hit pays for itself.")

    names = sorted(pool["web_name"].unique().tolist())
    c1, c2, c3 = st.columns(3)
    with c1:
        out_name = st.selectbox("Player OUT (sell)", names, index=0)
    with c2:
        in_name = st.selectbox("Player IN (buy)", names, index=1 if len(names) > 1 else 0)
    with c3:
        hit = st.selectbox("Points hit", [0, 4, 8], index=1,
                           format_func=lambda h: "Free (0)" if h == 0 else f"-{h}")

    c4, c5 = st.columns(2)
    with c4:
        horizon = st.slider("Horizon (gameweeks)", 2, 8, 4)
    with c5:
        cap_label = st.selectbox("Captain scenario",
                                 ["No captain", "IN is captain", "Captain swap (both x2)"])
    cap_code = {"No captain": CAPTAIN_NONE,
                "IN is captain": CAPTAIN_IN,
                "Captain swap (both x2)": CAPTAIN_SWAP}[cap_label]

    if st.button("Analyze transfer", type="primary"):
        if out_name == in_name:
            st.error("Pick two different players.")
        else:
            start = int(next_gw or 1)
            try:
                all_fx = get_fixtures_cached()
                _, fdr, cnt = build_matrix(all_fx, teams, start, horizon)
                res = analyze_transfer(pool, fdr, cnt, out_name, in_name,
                                       int(hit), cap_code, start, horizon)
            except Exception as e:
                st.error(f"Analysis failed: {type(e).__name__}: {e}")
                res = None

            if res is None:
                st.warning("Could not locate one of the players in the fixture matrix.")
            else:
                m1, m2, m3 = st.columns(3)
                m1.metric(f"GW{start} swing", f"{res['tbl']['gain'].iloc[0]:+.2f}")
                m2.metric("Break-even", f"GW{res['breakeven']}" if res["breakeven"] else "Not in horizon")
                m3.metric(f"Net by GW{int(res['tbl']['GW'].iloc[-1])}", f"{res['net_end']:+.2f}")

                banner = {"good": st.success, "marginal": st.warning,
                          "bad": st.error, "free": st.info}[res["kind"]]
                banner(res["verdict"])

                chart = res["tbl"].set_index("GW")[["cum", "net"]].rename(
                    columns={"cum": "Cumulative gain", "net": "Net after hit"})
                st.line_chart(chart)
                st.dataframe(res["tbl"].round(2), use_container_width=True, hide_index=True)

                st.caption(
                    f"GW{start} uses the live model projection. GW{start + 1}+ are extrapolated by "
                    "scaling each player's neutral rate by their club's fixture difficulty and "
                    "double/blank gameweeks. Form changes and injuries after this week are not modelled."
                )

# ---------------- MY SQUAD ----------------
with tabs[6]:
    st.subheader("🎒 My Squad — Personalized Transfer Targets")
    st.caption("Select your actual 15 players and bank. The engine finds the mathematically best "
               "Free Transfers and -4 Hit Transfers specifically for your team.")

    names = sorted(pool["web_name"].unique().tolist())
    c1, c2 = st.columns([3, 1])
    with c1:
        my_squad_names = st.multiselect("Select your current 15 players", names,
                                        max_selections=15, help="Pick exactly 15 players.",
                                        key="my_squad")
    with c2:
        my_bank = st.number_input("Bank (£m)", min_value=0.0, max_value=20.0,
                                  value=float(st.session_state.get("squad_bank", 1.0)), step=0.1)

    if st.button("Find Best Transfers", type="primary"):
        if len(my_squad_names) != 15:
            st.error(f"You selected {len(my_squad_names)} players. Please select exactly 15.")
        else:
            current_squad = pool[pool["web_name"].isin(my_squad_names)].copy()
            if len(current_squad) != 15:
                st.error("Data mismatch. Try again.")
            else:
                with st.spinner("Calculating thousands of transfer combinations..."):
                    free_transfers = find_best_transfers(current_squad, df, my_bank, hits=0)
                    hit_transfers = find_best_transfers(current_squad, df, my_bank, hits=4)

                st.markdown("### ✅ Best FREE Transfers (No Hit)")
                if free_transfers.empty or free_transfers['net'].iloc[0] <= 0:
                    st.success("Your squad is already optimized! No free transfer will improve your "
                               "projected points this week. Save your transfer.")
                else:
                    show_cols = ['OUT', 'OUT_team', 'OUT_price', 'OUT_pts',
                                 'IN', 'IN_team', 'IN_price', 'IN_pts', 'delta']
                    st.dataframe(free_transfers[show_cols].head(5).round(2),
                                 use_container_width=True, hide_index=True)
                    st.caption(f"Top recommendation: Sell **{free_transfers.iloc[0]['OUT']}**, "
                               f"Buy **{free_transfers.iloc[0]['IN']}** for a net gain of "
                               f"**+{free_transfers.iloc[0]['delta']:.2f} pts**.")

                st.markdown("### ⚠️ Best HIT Transfers (-4 Points)")
                st.caption("Only take a hit if the 'net' column is significantly positive (e.g. > +2.0) "
                           "and you have a strong captaincy differential.")
                if hit_transfers.empty or hit_transfers['net'].iloc[0] <= 0:
                    st.info("No transfer is worth taking a -4 point hit for this week.")
                else:
                    show_cols = ['OUT', 'OUT_team', 'IN', 'IN_team', 'delta', 'net']
                    st.dataframe(hit_transfers[show_cols].head(5).round(2),
                                 use_container_width=True, hide_index=True)

    st.markdown("### 🛠 Full Squad Optimiser (multi-transfer, horizon-aware)")
    st.caption("Searches legal transfer paths (1 free, then 2 with a -4 hit) that maximise your "
               "starting-XI points over the chosen horizon, respecting budget, 2-5-5-3 shape and "
               "max 3 per club.")
    opt_horizon = st.slider("Optimisation horizon (GWs)", 2, 6, 4, key="opt_horizon")
    if st.button("Optimise my squad", type="primary"):
        cur = pool[pool["web_name"].isin(my_squad_names)]
        if len(cur) != 15:
            st.error("Select or link your 15 players first.")
        else:
            with st.spinner("Searching legal transfer paths..."):
                start_o = int(next_gw or 1)
                all_fx_o = get_fixtures_cached()
                _, fdr_o, cnt_o = build_matrix(all_fx_o, teams, start_o, opt_horizon)
                options, htot_o = _optimise_squad(cur, pool, df, my_bank,
                                                  fdr_o, cnt_o, start_o, opt_horizon, steps=2)
            for opt in options:
                tlist = " · ".join(f"{o} → {i}" for o, i in opt["transfers"]) or "none"
                line = (f"**{opt['step']} transfer(s), hit -{opt['hit']}:** {tlist} — "
                        f"XI {opt['xi_pts']} pts over {opt_horizon} GWs, net {opt['net']:+.2f} vs holding")
                if opt["net"] > 0:
                    st.success(line)
                else:
                    st.info(line)
            best_opt = max(options, key=lambda o: o["net"])
            if best_opt["net"] > 0:
                st.caption("Recommended path: "
                           + (" · ".join(f"{o} → {i}" for o, i in best_opt["transfers"]))
                           + f" (net {best_opt['net']:+.2f} pts over the horizon).")
                st.markdown("**Resulting optimised squad:**")
                cols_o = [c for c in ["web_name", "position", "team", "price_m"]
                          if c in best_opt["squad"].columns]
                st.dataframe(best_opt["squad"][cols_o].sort_values(["position", "web_name"]),
                             use_container_width=True, hide_index=True)
            else:
                st.caption("Recommended: HOLD — no legal transfer beats staying put over this "
                           "horizon. Save your transfer for a double gameweek.")

# ---------------- TRACK RECORD ----------------
with tabs[7]:
    st.subheader("📊 Track Record — proof, not promises")
    st.caption("Every pre-deadline projection snapshot is scored against real FPL results: error, bias, "
               "rank correlation, top-20 hit rate, and whether the model beats simple form/PPG baselines.")

    summary, details = score_all(fetch=False)
    t1, t2 = st.columns([1, 2])
    with t1:
        if st.button("Score finished GWs now", type="primary"):
            with st.spinner("Fetching results and scoring snapshots..."):
                summary, details = score_all(fetch=True)
    with t2:
        st.caption(f"Snapshots stored: {len(list_snapshots())} · gameweeks scored: {len(summary)}")

    if summary.empty:
        st.info("No scored gameweeks yet. The **Track Record** workflow snapshots projections before "
                "each deadline and scores them automatically once results are in. Trigger it once from "
                "GitHub Actions to start the journal.")
    else:
        latest_gw = max(details)
        latest = details[latest_gw]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("MAE (all)", f"{summary['mae'].mean():.2f}")
        mp = summary["mae_played"].dropna()
        m2.metric("MAE (played)", f"{mp.mean():.2f}" if len(mp) else "—")
        m3.metric("Bias", f"{summary['bias'].mean():+.2f}")
        m4.metric("Rank corr", f"{summary['rank_corr'].mean():.2f}")
        m5.metric("Top-20 hit", f"{100 * summary['top20_hit'].mean():.0f}%")

        if "mae_form" in summary.columns and summary["mae_form"].notna().any():
            edge = float(summary["mae_form"].mean() - summary["mae"].mean())
            if pd.notna(edge):
                if edge > 0:
                    st.success(f"Model beats the form-only baseline by **{edge:.2f} pts MAE** on average.")
                else:
                    st.warning(f"Model is currently {-edge:.2f} pts MAE worse than the form baseline — "
                               f"check the retrain is green and features are aligned.")

        chart_cols = [c for c in ["mae", "mae_form", "mae_ppg"] if c in summary.columns]
        cd = summary.set_index("gw")[chart_cols].rename(
            columns={"mae": "Model", "mae_form": "Form baseline", "mae_ppg": "PPG baseline"})
        st.markdown("**Error per gameweek — lower is better**")
        st.line_chart(cd, color=PALETTE[:len(cd.columns)])
        show = summary.drop(columns=[c for c in ["final"] if c in summary.columns], errors="ignore")
        st.dataframe(show.round(3), hide_index=True, use_container_width=True)

        pos_rows = []
        for gw, d in details.items():
            for r in d.get("by_position", []):
                pos_rows.append({"gw": gw, "position": r["position"], "mae": r["mae"]})
        if pos_rows:
            pv = pd.DataFrame(pos_rows).pivot_table(index="gw", columns="position", values="mae")
            pv = pv[[c for c in ["GK", "DEF", "MID", "FWD"] if c in pv.columns]]
            st.markdown("**Error by position across gameweeks**")
            st.bar_chart(pv, color=PALETTE[:len(pv.columns)])

        sc = pd.DataFrame(latest.get("scatter", []))
        if not sc.empty:
            st.markdown(f"**GW{latest_gw}: predicted vs actual**")
            st.scatter_chart(sc, x="projected_points", y="actual_points", color="position")

        o1, o2 = st.columns(2)
        with o1:
            st.markdown("**Biggest over-predictions**")
            ov = pd.DataFrame(latest.get("over", []))
            if not ov.empty:
                st.dataframe(ov, hide_index=True, use_container_width=True)
        with o2:
            st.markdown("**Biggest under-predictions**")
            un = pd.DataFrame(latest.get("under", []))
            if not un.empty:
                st.dataframe(un, hide_index=True, use_container_width=True)

        st.caption(f"GW{latest_gw} top projected player: **{latest.get('captain_pick', '—')}** "
                   f"returned {latest.get('captain_actual', 0)} raw pts; best raw return in the pool was "
                   f"{latest.get('best_actual', 0)} pts.")

    st.markdown("#### 🧾 Your manager audit — captain efficiency, bench waste, hits")
    a1, a2 = st.columns([2, 1])
    with a1:
        audit_eid = st.number_input("Entry ID", min_value=0, step=1,
                                    value=int(st.session_state.get("fpl_entry_id", 0)),
                                    key="audit_eid")
    with a2:
        audit_back = st.slider("Gameweeks to audit", 1, 10, 5, key="audit_back")
    if st.button("Audit my gameweeks"):
        if audit_eid <= 0:
            st.session_state.pop("manager_audit", None)
            st.warning("Enter your entry ID first.")
        elif not next_gw:
            st.session_state.pop("manager_audit", None)
            st.warning("Could not determine the current gameweek — refresh data and try again.")
        else:
            gws = [g for g in range(int(next_gw) - int(audit_back), int(next_gw)) if g > 0]
            with st.spinner("Reading your picks and results..."):
                st.session_state["manager_audit"] = audit_entry(audit_eid, gws)

    aud = st.session_state.get("manager_audit")
    if aud is not None:
        if aud.empty:
            st.warning("No finished-gameweek picks found for this entry.")
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Points scored", int(aud["points"].sum()))
            k2.metric("Captain pts lost", int(aud["captain_loss"].sum()))
            k3.metric("Bench pts wasted", int(aud["bench_pts"].sum()))
            k4.metric("Hit pts spent", int(aud["hits"].sum()))
            chart_df = aud.set_index("gw")[["points", "captain_loss", "bench_pts", "hits"]]
            st.line_chart(chart_df, color=PALETTE[:len(chart_df.columns)])
            st.dataframe(aud, hide_index=True, use_container_width=True)
            st.caption("Captain pts lost uses FPL multipliers (C×2 / TC×3), including vice-captain "
                       "takeover when the captain blanks. Bench waste ignores Bench Boost weeks. "
                       "These are the leaks the Captaincy and Chip Planner tabs are built to close.")

    snap = audit_squad_snapshots()
    if not snap.empty:
        st.markdown("#### 🤖 Auto deadline squad audit")
        st.dataframe(snap.round(2), hide_index=True, use_container_width=True)
        st.caption("What the automated benchmark XI projected versus what those players actually scored.")

st.caption("Data: official FPL API · Models retrain every Sunday 02:00 UTC · Track record snapshots every 6h.")