"""Train the final Assignment 2 ensemble on all 18 weeks and save its weights.

    python tools/train_final_model.py [output file]

Kaggle's evaluation API requires the inference server to start within 15 minutes, which is too short
to train the ensemble on a CPU. The weights are therefore trained once with this script, uploaded as a
Kaggle dataset, and loaded by kaggle/submission_ensemble.ipynb.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import data as D, models as M, utils as U

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "nfl_ensemble.pt")
os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
with U.timer("load and features"):
    inp, out = D.load_train(D.find_data_dir())
    rows = D.build_training_frame(inp, out, interactions=True)
    sequences = D.build_sequences(inp)
    del inp, out
with U.timer("training"):
    model = M.Ensemble(sequences).fit(rows)
model.save(path)
print(f"saved {path} ({os.path.getsize(path) / 1e6:.1f} MB), trained on {len(rows):,} rows")
