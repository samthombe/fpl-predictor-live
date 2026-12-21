# smoke_test.py -- PRE-DEPLOY GATE
import json
import py_compile
import sys
from pathlib import Path
from unittest.mock import patch

MODULES = ["app.py", "data_loader.py", "predictor.py", "optimizer.py",
           "news_parser.py", "chip_planner.py", "transfer_simulator.py",
           "deadline_squad_job.py", "build_training_set.py", "train_model.py",
           "fpl_entry.py", "squad_optimiser.py", "accuracy.py", "track_record_job.py"]

failures = []
for name in MODULES:
    p = Path(name)
    if p.exists():
        try:
            py_compile.compile(str(p), doraise=True)
        except Exception as e:
            failures.append(f"{name}: {e}")

if failures:
    print("SYNTAX FAILURES:")
    for f in failures:
        print("  -", f)
    sys.exit(1)

import pandas as pd
from chip_planner import _maps
teams = pd.DataFrame({"id": [1, 2], "code": [3, 7], "short_name": ["ARS", "MUN"]})
id2c, c2s = _maps(teams)
assert id2c == {1: 3, 2: 7} and c2s == {3: "ARS", 7: "MUN"}, "team mapping broken"

from transfer_simulator import _fdr_mult
assert abs(_fdr_mult(1) - 1.18) < 1e-6 and abs(_fdr_mult(5) - 0.90) < 1e-6, "fdr multiplier broken"

from accuracy import _mae, _resolve_armband, _lookup_pid, _score_is_final, score_all

assert abs(_mae([3, 5], [1, 5]) - 1.0) < 1e-9, "mae broken"

# Captain audit: VC takeover uses multiplier >= 2, not is_captain alone
amap = {1: 0, 2: 8, 3: 5}
picks = [
    {"element": 1, "position": 1, "is_captain": True, "multiplier": 0},
    {"element": 2, "position": 2, "is_captain": False, "is_vice_captain": True, "multiplier": 2},
    {"element": 3, "position": 3, "is_captain": False, "multiplier": 1},
]
with patch("accuracy.fetch_names", return_value={1: "Blank", 2: "Vice", 3: "Other"}):
    name, capt_pts, best_pts = _resolve_armband(picks, amap, None)
assert name == "Vice" and capt_pts == 16 and best_pts == 16, "VC takeover scoring broken"

# Triple captain multiplies best possible by 3
picks_tc = [
    {"element": 2, "position": 1, "is_captain": True, "multiplier": 3},
    {"element": 3, "position": 2, "is_captain": False, "multiplier": 1},
]
with patch("accuracy.fetch_names", return_value={2: "Haaland", 3: "Other"}):
    name, capt_pts, best_pts = _resolve_armband(picks_tc, {2: 10, 3: 6}, "3xc")
assert capt_pts == 30 and best_pts == 30, "triple captain scoring broken"

# Name+team lookup prefers disambiguated key
name_team = {("Wilson", "FUL"): 10, ("Wilson", "NEW"): 20}
names = {10: "Wilson", 20: "Wilson", 30: "Unique"}
assert _lookup_pid("Wilson", "NEW", name_team, names) == 20, "name|team lookup broken"
assert _lookup_pid("Unique", None, name_team, names) == 30, "unique-name fallback broken"
assert _lookup_pid("Wilson", None, name_team, names) is None, "ambiguous name must not guess"

assert _score_is_final({"final": True}) and not _score_is_final({"final": False})
assert not _score_is_final({}), "legacy scores without final must be re-scored"

# score_all re-scores provisional files (no final=true)
import accuracy as acc
tmpdir = Path("_smoke_tmp_hist")
pred = tmpdir / "predictions_history"
score = tmpdir / "accuracy_history"
pred.mkdir(parents=True, exist_ok=True)
score.mkdir(parents=True, exist_ok=True)
pd.DataFrame({
    "id": [1, 2],
    "web_name": ["A", "B"],
    "position": ["MID", "FWD"],
    "projected_points": [5.0, 7.0],
    "form": [4.0, 6.0],
    "points_per_game": [3.0, 5.0],
}).to_csv(pred / "gw1.csv", index=False)
(score / "gw1.json").write_text(json.dumps({
    "gw": 1, "final": False, "mae": 99.0, "n": 2,
    "rmse": 0, "bias": 0, "rank_corr": 0, "top20_hit": 0,
}))
live = pd.DataFrame({"id": [1, 2], "actual_points": [4, 10], "actual_minutes": [90, 90]})
old_pred, old_score = acc.PRED_DIR, acc.SCORE_DIR
acc.PRED_DIR, acc.SCORE_DIR = pred, score
try:
    with patch.object(acc, "fetch_live", return_value=live), \
         patch.object(acc, "event_is_final", return_value=True):
        summary, details = score_all(fetch=True)
    assert len(summary) == 1 and details[1]["final"] is True
    assert details[1]["mae"] != 99.0, "provisional score was not refreshed"
finally:
    acc.PRED_DIR, acc.SCORE_DIR = old_pred, old_score
    for p in pred.glob("*"):
        p.unlink()
    for p in score.glob("*"):
        p.unlink()
    pred.rmdir()
    score.rmdir()
    tmpdir.rmdir()

print(f"SMOKE TEST PASSED: {len(MODULES)} modules compile; core mappings OK")
