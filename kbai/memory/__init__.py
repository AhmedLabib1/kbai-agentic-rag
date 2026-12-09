from threading import RLock

from ..contracts import Turn
from ..validation import validate


class SessionMemory:
    def __init__(self) -> None:
        self._sessions: dict[str, list[Turn]] = {}
        self._lock = RLock()

    def history(self, session_id: str) -> list[Turn]:
        with self._lock:
            return [turn.copy() for turn in self._sessions.get(session_id, [])]

    def append(self, session_id: str, turn: Turn) -> None:
        validate(Turn, turn)
        with self._lock:
            self._sessions.setdefault(session_id, []).append(turn.copy())

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
