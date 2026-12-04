from ..base import BaseAgent
from ..contracts import RetrieverResult, State


class RetrieverAgent(BaseAgent[RetrieverResult]):
    name = "retriever"

    def run(self, state: State) -> RetrieverResult:
        raise NotImplementedError("Implement retriever using its role guide in docs/roles/")
