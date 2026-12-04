import json
from pathlib import Path
from kbai.contracts import new_state
from kbai.validation import validate_result

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def read(name):
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


def example_state(*completed):
    turn = read("knowledge_turn.json")
    state = new_state(turn["session_id"], turn["question"])
    for name in completed:
        state[name] = validate_result(name, turn["results"][name])
    return state
