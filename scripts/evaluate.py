"""Compare retrieval modes on your hand-labelled questions: python -m scripts.evaluate"""
import json
from pathlib import Path
from backend.app.api.main import get_index
from backend.app.evaluation.metrics import evaluate
from backend.app.retrieval.index import MODES

questions = [json.loads(p.read_text()) for p in sorted(Path("data/eval_dataset").glob("*.json"))]
if not questions:
    raise SystemExit("No questions yet. See data/eval_dataset/README.md")
index = get_index()
for mode in MODES:
    print(mode, evaluate(index, questions, mode))
