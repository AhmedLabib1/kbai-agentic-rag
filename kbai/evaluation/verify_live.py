"""Optional live regression for the Verifier using the shared M2 LLM provider.

Requires M2's kbai/llm.py and a valid configured provider key. Does not need M7.
No API calls are made when importing this module or running offline unit tests.
"""
import argparse
import json
import time
from copy import deepcopy

from ..agents.verifier import VerifierAgent
from ..contracts import new_state


def fixtures():
    """Independent, non-university cases prevent overfitting to the starter example."""
    from tests.examples import example_state, read
    original = example_state("router", "planner", "reranker", "grader", "generator")
    yield "supported", original, "pass"
    wrong = deepcopy(original)
    wrong["generator"]["text"] = wrong["generator"]["text"].replace("15 July", "16 July")
    yield "wrong_date", wrong, "revise_answer"
    absent = deepcopy(original)
    absent["grader"] = read("edge_cases.json")["missing_deadline"]["result"]
    yield "missing_evidence", absent, "retrieve_more"
    swapped = deepcopy(original)
    swapped["generator"]["text"] = "Submit a transcript and signed transfer form [sample-2-c1]. The deadline is 15 July [sample-1-c1]."
    yield "misattributed_citations", swapped, "revise_answer"
    extra = deepcopy(original)
    extra["generator"]["text"] += " A 200-credit fee is mandatory [sample-1-c1]."
    yield "unsupported_added_fee", extra, "revise_answer"
    general = new_state("live-general", "What is a deadline?")
    general["router"] = dict(route="general", reason="General definition", needs_plan=False,
                             needs_rewrite=False, clarification_question=None)
    general["generator"] = dict(kind="general", text="A deadline is the last time or date for completing a task.", cited_chunk_ids=[])
    yield "general_answer", general, "pass"
    # The grader believes evidence is sufficient, but it only describes the start time.
    # A verifier must ask for new evidence rather than invent a closing time.
    state = new_state("live-workshop", "What time does the robotics workshop finish?")
    state["router"] = dict(route="knowledge", reason="Workshop policy", needs_plan=False,
                           needs_rewrite=False, clarification_question=None)
    chunk = dict(chunk_id="workshop-c1", doc_id="workshop", source_name="workshop.txt", page=None,
                 text="The robotics workshop starts at 10:00 on Saturday. The registration desk opens at 09:30.")
    state["reranker"] = dict(evidence=[dict(chunk=chunk, score=1.0, matched_queries=["workshop finish time"])])
    state["grader"] = dict(verdict="sufficient", accepted_chunk_ids=["workshop-c1"],
                           coverage=[dict(subquestion=state["question"], supporting_chunk_ids=["workshop-c1"])],
                           missing_information=[])
    state["generator"] = dict(kind="document", text="The workshop finishes at 12:00 [workshop-c1].", cited_chunk_ids=["workshop-c1"])
    yield "false_sufficient_grade", state, "retrieve_more"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=15.0, help="Seconds between cases to reduce rate-limit pressure")
    args = parser.parse_args()
    if args.interval < 0:
        parser.error("--interval cannot be negative")
    agent = VerifierAgent()
    results = []
    for i, (name, state, expected) in enumerate(fixtures()):
        if i and args.interval:
            time.sleep(args.interval)
        started = time.perf_counter()
        try:
            decision = agent.execute(state)
            row = dict(case=name, expected=expected, actual=decision["decision"],
                       reason=decision["reason"], status="pass" if decision["decision"] == expected else "fail")
        except Exception as exc:
            row = dict(case=name, expected=expected, actual=None, reason=str(exc), status="error")
        row["latency_ms"] = round((time.perf_counter()-started)*1000, 2)
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    print(f"Passed {sum(r['status'] == 'pass' for r in results)}/{len(results)} (errors are not passes)")
    return int(any(r["status"] != "pass" for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
