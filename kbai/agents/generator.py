from ..base import BaseAgent
from ..contracts import GeneratorResult, State


class GeneratorAgent(BaseAgent[GeneratorResult]):
    name = "generator"

    def run(self, state: State) -> GeneratorResult:
        raise NotImplementedError("Implement generator using its role guide in docs/roles/")
