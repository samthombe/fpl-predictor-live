# smoke_test.py -- PRE-DEPLOY GATE
import py_compile
import sys
from pathlib import Path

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

from accuracy import _mae
assert abs(_mae([3, 5], [1, 5]) - 1.0) < 1e-9, "mae broken"

print(f"SMOKE TEST PASSED: {len(MODULES)} modules compile; core mappings OK")