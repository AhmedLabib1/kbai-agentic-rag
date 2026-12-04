from ..base import BaseAgent
from ..contracts import RerankerResult, State


class RerankerAgent(BaseAgent[RerankerResult]):
    name = "reranker"

    def run(self, state: State) -> RerankerResult:
        raise NotImplementedError("Implement reranker using its role guide in docs/roles/")
