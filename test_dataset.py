import json
from pathlib import Path

def test_example_jsonl_has_user_and_assistant():
    path = Path("data/raw/example.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows
    for row in rows:
        roles = [m["role"] for m in row["messages"]]
        assert "user" in roles
        assert "assistant" in roles
