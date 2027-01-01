import json
from pathlib import Path

REQUIRED_ROLES = {"system", "user", "assistant"}

def validate(path: Path):
    count = 0
    errors = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            assert isinstance(row.get("messages"), list)
            roles = [m.get("role") for m in row["messages"]]
            assert roles and all(r in REQUIRED_ROLES for r in roles)
            assert any(r == "user" for r in roles)
            assert any(r == "assistant" for r in roles)
            assert all(isinstance(m.get("content"), str) for m in row["messages"])
            count += 1
        except Exception as exc:
            errors.append(f"line {line_no}: {exc}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Validated {count} records in {path}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("path", nargs="?", default="data/raw/example.jsonl")
    args = p.parse_args()
    validate(Path(args.path))
