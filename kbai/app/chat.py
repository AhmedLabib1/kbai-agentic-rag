"""Run one bounded turn using injected workers and service ports."""
from time import perf_counter

from kbai.agents.supervisor import SupervisorAgent
from kbai.contracts import Event, Settings, Turn, new_state
from kbai.services import ChatReply
from kbai.validation import validate


def summary(name, result):
    if name == "router":
        return f"{result['route']}: {result['reason']}"
    if name == "planner":
        return "Plan: " + ", ".join(result["search_queries"])
    if name == "query_rewriter":
        return "Rewritten queries: " + ", ".join(result["queries"])
    if name == "retriever":
        return f"{len(result['hits'])} passages retrieved."
    if name == "reranker":
        return f"{len(result['evidence'])} passages shortlisted."
    if name == "grader":
        return f"{result['verdict']}: " + ", ".join(result["missing_information"])
    if name == "generator":
        return f"{result['kind']} draft with {len(result['cited_chunk_ids'])} citations."
    return f"{result['decision']}: {result['reason']}"


class Conversation:
    def __init__(self, workers, memory, index):
        self.workers = workers
        self.memory = memory
        self.index = index
        self.supervisor = SupervisorAgent()

    @staticmethod
    def _record(state, agent, message, start, status="ok"):
        state["events"].append(Event(agent=agent, summary=message, status=status,
                                    duration_ms=(perf_counter() - start) * 1000,
                                    retrieval_round=state["retrieval_rounds"]))

    @staticmethod
    def _select_search(state, attempts):
        plan = state["planner"]
        original = (plan or {}).get("search_queries") or [state["question"]]
        rewrite = state["query_rewriter"]
        batch = (rewrite or {}).get("queries") or original
        unique = {}
        for query in batch:
            key = " ".join(query.casefold().split())
            if key:
                unique.setdefault(key, query.strip())
        current = state["settings"]["retrieval_mode"]
        modes = dict.fromkeys([current, "hybrid", "keyword", "semantic"])
        for mode in modes:
            fresh = [q for key, q in unique.items() if (key, mode) not in attempts]
            if fresh:
                state["settings"]["retrieval_mode"] = mode
                return fresh, mode
        return [], current

    def ask(self, session_id, question, settings):
        validate(Settings, settings)
        if not question.strip():
            raise ValueError("Enter a question.")
        state = new_state(session_id, question.strip(), self.memory.history(session_id), settings)
        attempts = set()
        retained = {}
        sources = []
        while True:
            started = perf_counter()
            decision = self.supervisor.execute(state)
            name = decision["next_agent"]
            if decision["outcome"] == "answered":
                try:
                    sources = self._sources(state, state["generator"])
                except ValueError as error:
                    decision = dict(next_agent=None, outcome="failed", message=str(error))
            self._record(state, "supervisor", decision["message"] if name else decision["outcome"],
                         started)
            if name is None:
                break
            started = perf_counter()
            detail = ""
            try:
                worker_state = state
                if name == "retriever":
                    queries, mode = self._select_search(state, attempts)
                    if not queries:
                        decision = dict(next_agent=None, outcome="insufficient_evidence",
                                        message="No fresh search query or retrieval mode remains.")
                        self._record(state, "supervisor", decision["message"], started)
                        break
                    detail = f"{mode}: {', '.join(queries)}. "
                    state["retrieval_rounds"] += 1
                    worker_state = dict(state, query_rewriter={"queries": queries})
                    for query in queries:
                        key = " ".join(query.casefold().split())
                        attempts.add((key, mode))
                        if key not in state["attempted_queries"]:
                            state["attempted_queries"].append(key)
                if name == "generator" and state["verifier"]:
                    state["revisions"] += 1
                state["steps"] += 1
                worker_state["steps"] = state["steps"]
                result = self.workers[name].execute(worker_state)
                if name == "retriever":
                    for hit in result["hits"]:
                        retained[hit["chunk"]["chunk_id"]] = hit
                    for slot in ("reranker", "grader", "generator", "verifier"):
                        state[slot] = None
                    result = {"hits": sorted(retained.values(), key=lambda hit: -hit["score"])}
                if name == "generator":
                    state["verifier"] = None
                state[name] = result
                self._record(state, name, detail + summary(name, result), started)
            except Exception as error:
                reason = str(error) or type(error).__name__
                state["last_error"] = f"{name} failed: {reason}"
                self._record(state, name, detail + state["last_error"], started, "error")
        answered = decision["outcome"] == "answered"
        reply = ChatReply(session_id=session_id, outcome=decision["outcome"], text=decision["message"],
                          kind=state["generator"]["kind"] if answered else None,
                          sources=sources if answered else [], events=state["events"])
        self.memory.append(session_id, Turn(role="user", text=state["question"]))
        self.memory.append(session_id, Turn(role="assistant", text=reply["text"]))
        return reply

    def _sources(self, state, draft):
        if state["router"]["route"] == "general":
            if draft["kind"] != "general" or draft["cited_chunk_ids"]:
                raise ValueError("A general answer must be labeled and have no document citations.")
            return []
        accepted = set(state["grader"]["accepted_chunk_ids"])
        if draft["kind"] != "document" or not draft["cited_chunk_ids"]:
            raise ValueError("A document answer needs cited evidence.")
        sources = []
        for key in dict.fromkeys(draft["cited_chunk_ids"]):
            chunk = self.index.get_chunk(key) if key in accepted else None
            if chunk is None or f"[{key}]" not in draft["text"]:
                raise ValueError(f"Unresolved or unsupported citation: {key}")
            sources.append(chunk)
        return sources
