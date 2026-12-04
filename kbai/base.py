from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from .contracts import AgentName, State
from .validation import validate_result

Result = TypeVar("Result")


class BaseAgent(ABC, Generic[Result]):
    name: AgentName

    @abstractmethod
    def run(self, state: State) -> Result:
        """Read the state and return this agent's structured result."""

    def execute(self, state: State) -> Result:
        result = self.run(state)
        validate_result(self.name, result)
        return result
