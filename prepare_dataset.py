import json, random
from pathlib import Path

source = Path("data/raw/example.jsonl")
out = Path("data/processed")
out.mkdir(parents=True, exist_ok=True)
rows = [json.loads(x) for x in source.read_text(encoding="utf-8").splitlines() if x.strip()]
if len(rows) < 2:
    raise SystemExit("Add at least two reviewed examples before splitting.")
random.Random(42).shuffle(rows)
n_val = max(1, round(len(rows) * 0.1))
val, train = rows[:n_val], rows[n_val:]
for name, data in (("train.jsonl", train), ("validation.jsonl", val)):
    (out / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data), encoding="utf-8")
print(f"Wrote {len(train)} training and {len(val)} validation records.")
print("Warning: verify the split and keep a separate held-out evaluation set.")
