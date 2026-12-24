"""Language-GPT engine entry point and bounded per-session conversation memory."""

from collections import OrderedDict, deque
from threading import RLock
from uuid import uuid4

from restorer import DiacriticRestorer


_restorer = DiacriticRestorer()


def process(text, context=None):
    """Restore Vietnamese diacritics and return engine diagnostics."""
    result = _restorer.restore(text, previous_context=context)
    return {
        "text": result["text"],
        "status": result["status"],
        "unknown_words": result["unknown_words"],
        "uncertain_words": result["uncertain_words"],
        "score": result["score"],
    }


class ConversationMemory:
    """Keep a bounded, in-memory language context for each conversation."""

    def __init__(self, max_sessions=1000, max_turns=8):
        self.max_sessions = max(1, int(max_sessions))
        self.max_turns = max(1, int(max_turns))
        self._sessions = OrderedDict()
        self._lock = RLock()

    def process(self, text, session_id=None):
        if session_id is not None and (
            not isinstance(session_id, str) or not session_id.strip()
        ):
            raise ValueError("session_id must be a non-empty string.")

        with self._lock:
            session_id = session_id or str(uuid4())
            session = self._sessions.pop(session_id, None)
            if session is None:
                history = deque(maxlen=self.max_turns)
                turn = 0
            else:
                history, turn = session
            context = " ".join(history) or None
            result = process(text, context=context)
            history.append(result["text"])
            turn += 1
            self._sessions[session_id] = (history, turn)

            if len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)

            return {
                "session_id": session_id,
                "turn": turn,
                **result,
            }
