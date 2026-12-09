from ..base import BaseAgent
from ..contracts import SupervisorResult, State
from .generator import is_abstention


class SupervisorAgent(BaseAgent[SupervisorResult]):
    name = "supervisor"

    def run(self, state: State) -> SupervisorResult:
        def stop(outcome, message):
            return SupervisorResult(next_agent=None, outcome=outcome, message=message)

        def schedule(worker, message):
            if state["steps"] >= state["settings"]["max_steps"]:
                return stop("failed", "The agent step limit was reached.")
            return SupervisorResult(next_agent=worker, outcome=None, message=message)

        def recover(reason):
            if state["retrieval_rounds"] >= state["settings"]["max_retrieval_rounds"]:
                return stop("insufficient_evidence", reason)
            return schedule("query_rewriter", reason)

        if state["last_error"]:
            return stop("failed", state["last_error"])
        route = state["router"]
        if route is None:
            return schedule("router", "Classify the question.")
        if route["route"] == "clarify":
            return stop("clarification", route["clarification_question"])
        last = next((e["agent"] for e in reversed(state["events"])
                     if e["agent"] != "supervisor"), None)
        if last == "verifier":
            decision = state["verifier"]
            if decision["decision"] == "pass":
                return stop("answered", state["generator"]["text"])
            if decision["decision"] == "revise_answer":
                if state["revisions"] >= state["settings"]["max_revisions"]:
                    return stop("failed", "Revision limit reached: " + decision["reason"])
                return schedule("generator", decision["reason"])
            if route["route"] == "general":
                return stop("insufficient_evidence", decision["reason"])
            return recover(decision["reason"])
        if last == "generator":
            if is_abstention(state["generator"]):
                return stop("insufficient_evidence", state["generator"]["text"])
            return schedule("verifier", "Check the draft and its sources.")
        if route["route"] == "general":
            return schedule("generator", "Answer using general knowledge.")
        if last == "grader":
            grade = state["grader"]
            if grade["verdict"] == "sufficient":
                return schedule("generator", "Draft from the accepted evidence.")
            return recover("Missing evidence: " + ", ".join(grade["missing_information"]))
        if last == "reranker":
            return schedule("grader", "Check evidence coverage.")
        if last == "retriever":
            return schedule("reranker", "Rank the accumulated passages.")
        if route["needs_plan"] and state["planner"] is None:
            return schedule("planner", "Plan the document search.")
        if route["needs_rewrite"] and state["query_rewriter"] is None:
            return schedule("query_rewriter", "Resolve the search question.")
        return schedule("retriever", "Search the knowledge base.")
