from ..base import BaseAgent
from ..contracts import PlannerResult, State


class PlannerAgent(BaseAgent[PlannerResult]):
    name = "planner"

    def run(self, state: State) -> PlannerResult:
        raise NotImplementedError("Implement planner using its role guide in docs/roles/")
