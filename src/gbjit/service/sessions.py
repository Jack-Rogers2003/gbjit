"""In-memory emulation sessions with idle expiry.

A session owns one :class:`gbjit.GameBoy`. Requests for the same session are
serialized with a per-session lock; different sessions run concurrently, and
because the compiled core releases the GIL they genuinely run in parallel.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field

from ..emulator import GameBoy


class SessionLimitError(RuntimeError):
    """Too many concurrent sessions."""


@dataclass
class Session:
    id: str
    rom_id: str
    gb: GameBoy
    created_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def touch(self) -> None:
        self.last_used = time.monotonic()


class SessionManager:
    def __init__(self, max_sessions: int = 16, ttl_seconds: float = 900.0) -> None:
        self.max_sessions = max_sessions
        self.ttl = ttl_seconds
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def create(self, rom_id: str, gb: GameBoy) -> Session:
        with self._lock:
            self._expire_locked()
            if len(self._sessions) >= self.max_sessions:
                raise SessionLimitError(f"session limit of {self.max_sessions} reached")
            session = Session(id=uuid.uuid4().hex[:12], rom_id=rom_id, gb=gb)
            self._sessions[session.id] = session
            return session

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            self._expire_locked()
            session = self._sessions.get(session_id)
            if session:
                session.touch()
            return session

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    def _expire_locked(self) -> None:
        now = time.monotonic()
        stale = [sid for sid, s in self._sessions.items() if now - s.last_used > self.ttl]
        for sid in stale:
            del self._sessions[sid]
