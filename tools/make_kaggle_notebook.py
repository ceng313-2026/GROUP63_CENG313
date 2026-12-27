"""Build kaggle/submission_ensemble.ipynb: a self-contained Kaggle notebook (internet off) that embeds src/,
loads the weights written by tools/train_final_model.py and answers the evaluation API.

(kaggle/submission_baseline.ipynb, the Assignment 1 submission, was built by an earlier version of this script.)
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INTRO = """# Kaggle submission – Assignment 2 ensemble (2 GRUs + LightGBM)
Self-contained version of the repository's `src/` package for the Kaggle code-competition environment (internet off).

1. *Add Input* → the competition data, and the dataset that contains `nfl_ensemble.pt` (written by `tools/train_final_model.py`).
2. *Settings* → Internet off, Accelerator none.
3. *Save Version* → *Save & Run All*, then *Submit to Competition*.

The models are trained beforehand because the evaluation API gives the notebook only 15 minutes to start."""

LOAD = """import glob, sys, time
import numpy as np, pandas as pd, polars as pl
sys.path.insert(0, os.getcwd())
from src import data as D, models as M

DATA_DIR = D.find_data_dir()          # finds the mounted competition data
sys.path.insert(0, DATA_DIR)           # kaggle_evaluation package lives next to the data
found = [os.environ['NFL_WEIGHTS']] if 'NFL_WEIGHTS' in os.environ else sorted(glob.glob('/kaggle/input/**/nfl_ensemble.pt', recursive=True))
assert found, 'nfl_ensemble.pt not found: add the dataset with the weights as an input'
model = M.Ensemble.load(found[0])
print('data:', DATA_DIR, '| weights:', found[0], '|', len(model.grus), 'GRUs, GRU weight', model.weight)"""

SERVE = """def predict(test, test_input):
    t = test.to_pandas() if hasattr(test, 'to_pandas') else test
    ti = test_input.to_pandas() if hasattr(test_input, 'to_pandas') else test_input
    for c in ['play_direction', 'player_position', 'player_side', 'player_role']:
        ti[c] = ti[c].astype('category')
    rows = D.expand_to_frames(D.build_player_table(ti, interactions=True), frames=t)
    x, y = model.predict(rows, D.build_sequences(ti))
    x, y = D.flip_xy(x, y, rows['is_left'].to_numpy())
    assert len(x) == len(t) and np.isfinite(x).all() and np.isfinite(y).all()
    return pl.DataFrame({'x': x, 'y': y})

import kaggle_evaluation.nfl_inference_server
server = kaggle_evaluation.nfl_inference_server.NFLInferenceServer(predict)
if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    server.serve()
else:
    start = time.time()
    server.run_local_gateway((DATA_DIR,))
    print(f'public test files answered in {time.time() - start:.0f}s')"""


def lines(s):
    parts = s.split("\n")
    return [x + "\n" for x in parts[:-1]] + [parts[-1]]


src_cell = "import os\nos.makedirs('src', exist_ok=True)\nFILES = {}\n"
for name in ["__init__.py", "data.py", "models.py", "utils.py"]:
    with open(os.path.join(ROOT, "src", name), encoding="utf-8") as f:
        src_cell += f"FILES[{name!r}] = {f.read()!r}\n"
src_cell += "for n, c in FILES.items():\n    open(os.path.join('src', n), 'w', encoding='utf-8').write(c)\nprint('src/ written')"

cells = [("markdown", INTRO), ("code", src_cell), ("code", LOAD), ("code", SERVE)]
nb = {"cells": [{"cell_type": t, "id": f"cell-{i}", "metadata": {}, "source": lines(s),
                 **({"outputs": [], "execution_count": None} if t == "code" else {})} for i, (t, s) in enumerate(cells)],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
path = os.path.join(ROOT, "kaggle", "submission_ensemble.ipynb")
os.makedirs(os.path.dirname(path), exist_ok=True)
with open(path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", os.path.relpath(path, ROOT))
