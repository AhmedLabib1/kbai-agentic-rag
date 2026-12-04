"""The supervisor can pass this registry to agents that need callable tools."""
from collections.abc import Callable

from .validation import ContractError, validate


class ToolRegistry:
    def __init__(self):
        self._tools = {}

    def register(self, name: str, params_type, result_type, handler: Callable):
        if name in self._tools:
            raise ValueError(f"Tool already registered: {name}")
        self._tools[name] = (params_type, result_type, handler)

    def call(self, name: str, params):
        if name not in self._tools:
            return {"ok": False, "error": {"code": "unknown_tool", "message": name}}
        params_type, result_type, handler = self._tools[name]
        try:
            validate(params_type, params)
        except ContractError as error:
            return {"ok": False, "error": {"code": "invalid_params", "message": str(error)}}
        try:
            result = handler(params)
            validate(result_type, result)
        except ContractError as error:
            return {"ok": False, "error": {"code": "invalid_result", "message": str(error)}}
        except Exception:
            return {"ok": False, "error": {"code": "execution_error", "message": f"{name} failed"}}
        return {"ok": True, "result": result}
