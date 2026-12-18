# squad_optimiser.py -- HORIZON-AWARE MULTI-TRANSFER SQUAD OPTIMISER
import pandas as pd
from optimizer import pick_starting_xi
from chip_planner import project_matrix

POS_NEED = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
CANDIDATE_POOL = 150


def _legal(squad_rows):
    counts = squad_rows["position"].value_counts().to_dict()
    if any(counts.get(p, 0) != n for p, n in POS_NEED.items()):
        return False
    clubs = squad_rows["team"].value_counts()
    return bool((clubs <= 3).all())


def _xi_points(squad_rows, htot):
    s = squad_rows.copy()
    s["projected_points"] = htot.reindex(s.index).fillna(0.0)
    xi = pick_starting_xi(s)
    return float(xi["projected_points"].sum())


def optimise_squad(squad_rows, pool, available, bank, fdr, cnt, start, horizon, steps=2):
    """Greedy legal transfer search: step1 = free transfer, step2 = second transfer (-4 hit)."""
    P = project_matrix(pool, fdr, cnt, start, horizon)
    htot = P.sum(axis=1)
    base_pts = _xi_points(squad_rows, htot)
    results = [{"step": 0, "transfers": [], "hit": 0,
                "xi_pts": round(base_pts, 2), "net": 0.0,
                "squad": squad_rows.copy()}]
    current = squad_rows.copy()
    for step in range(1, steps + 1):
        cum_hit = 0 if step == 1 else 4
        cur_names = set(current["web_name"])
        cur_cost = float(current["price_m"].sum())
        ranked = available.assign(_h=htot.reindex(available.index).fillna(0.0)) \
                          .sort_values("_h", ascending=False).head(CANDIDATE_POOL)
        best = None
        for _, out_r in current.iterrows():
            budget = float(bank) + (cur_cost - float(out_r["price_m"]))
            for _, in_r in ranked.iterrows():
                if in_r["web_name"] in cur_names:
                    continue
                if float(in_r["price_m"]) > budget:
                    continue
                trial = pd.concat([current[current["web_name"] != out_r["web_name"]],
                                   pool[pool["web_name"] == in_r["web_name"]]])
                if not _legal(trial):
                    continue
                pts = _xi_points(trial, htot)
                net = pts - base_pts - cum_hit
                if best is None or net > best["net"]:
                    best = {"step": step,
                            "transfers": results[-1]["transfers"]
                                         + [(out_r["web_name"], in_r["web_name"])],
                            "hit": cum_hit, "xi_pts": round(pts, 2),
                            "net": round(net, 2), "squad": trial}
        if best is None:
            break
        results.append(best)
        current = best["squad"]
    return results, htot