from ..base import BaseAgent
from ..contracts import RetrieverResult, SearchRequest, State
from ..services import KnowledgeBase
from ..tools import ToolRegistry


def register_search(tools: ToolRegistry, index: KnowledgeBase) -> None:
    tools.register("search", SearchRequest, RetrieverResult, index.search)


class RetrieverAgent(BaseAgent[RetrieverResult]):
    name = "retriever"

    def __init__(self, tools: ToolRegistry):
        self.tools = tools

    def run(self, state: State) -> RetrieverResult:
        if state["query_rewriter"] is not None:
            queries = state["query_rewriter"]["queries"]
        elif state["planner"] is not None:
            queries = state["planner"]["search_queries"]
        else:
            queries = [state["question"]]
        if not queries:
            return RetrieverResult(hits=[])
        settings = state["settings"]
        response = self.tools.call("search", SearchRequest(
            queries=queries, mode=settings["retrieval_mode"], top_k=settings["top_k"]
        ))
        if not response["ok"]:
            error = response["error"]
            raise RuntimeError(f"Search tool: {error['code']} ({error['message']})")
        return response["result"]
