from ..base import BaseAgent
from ..contracts import VerifierResult, State


class VerifierAgent(BaseAgent[VerifierResult]):
    name = "verifier"

    def run(self, state: State) -> VerifierResult:
        raise NotImplementedError("Implement verifier using its role guide in docs/roles/")
