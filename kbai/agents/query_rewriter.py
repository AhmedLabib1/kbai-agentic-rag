from ..base import BaseAgent
from ..contracts import RewriterResult, State


class QueryRewriterAgent(BaseAgent[RewriterResult]):
    name = "query_rewriter"

    def run(self, state: State) -> RewriterResult:
        raise NotImplementedError("Implement query_rewriter using its role guide in docs/roles/")
