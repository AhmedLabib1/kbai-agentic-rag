from ..base import BaseAgent
from ..contracts import RouterResult, State


class RouterAgent(BaseAgent[RouterResult]):
    name = "router"

    def run(self, state: State) -> RouterResult:
        raise NotImplementedError("Implement router using its role guide in docs/roles/")
