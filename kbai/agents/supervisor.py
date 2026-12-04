from ..base import BaseAgent
from ..contracts import SupervisorResult, State


class SupervisorAgent(BaseAgent[SupervisorResult]):
    name = "supervisor"

    def run(self, state: State) -> SupervisorResult:
        raise NotImplementedError("Implement supervisor using its role guide in docs/roles/")
