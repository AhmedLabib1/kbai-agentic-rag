from ..base import BaseAgent
from ..contracts import GraderResult, State


class GraderAgent(BaseAgent[GraderResult]):
    name = "grader"

    def run(self, state: State) -> GraderResult:
        raise NotImplementedError("Implement grader using its role guide in docs/roles/")
