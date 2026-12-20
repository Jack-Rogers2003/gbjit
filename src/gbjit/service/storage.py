"""Persistent ROM library and save-state storage.

Metadata lives in SQLite (stdlib, zero setup, transactional); the blobs live as
plain files next to it. Blob writes are atomic (write to a temp file, then
``os.replace``) so a crash never leaves a half-written ROM or state behind.
Every public method opens its own short-lived connection, which makes the
class safe to share between request threads.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import tempfile
import time
import uuid
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

from ..cartridge import Cartridge

_SCHEMA = """
CREATE TABLE IF NOT EXISTS roms (
    id         TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    sha256     TEXT NOT NULL UNIQUE,
    size       INTEGER NOT NULL,
    mbc        INTEGER NOT NULL,
    ram_size   INTEGER NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS states (
    id         TEXT PRIMARY KEY,
    rom_id     TEXT NOT NULL REFERENCES roms(id) ON DELETE CASCADE,
    name       TEXT NOT NULL,
    size       INTEGER NOT NULL,
    frame      INTEGER NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_states_rom ON states(rom_id);
"""


class NotFoundError(LookupError):
    """The requested ROM or save state does not exist."""


@dataclass(frozen=True)
class RomRecord:
    id: str
    title: str
    sha256: str
    size: int
    mbc: int
    ram_size: int
    created_at: float


@dataclass(frozen=True)
class StateRecord:
    id: str
    rom_id: str
    name: str
    size: int
    frame: int
    created_at: float


class Storage:
    def __init__(self, data_dir: str | os.PathLike[str]) -> None:
        self.root = Path(data_dir)
        self.rom_dir = self.root / "roms"
        self.state_dir = self.root / "states"
        self.rom_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "library.sqlite3"
        with self._db() as db:
            db.executescript(_SCHEMA)

    # ------------------------------------------------------------------ plumbing
    @contextlib.contextmanager
    def _db(self) -> Generator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        try:
            with conn:  # commit / rollback
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _atomic_write(path: Path, data: bytes) -> None:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            raise

    def _rom_path(self, rom_id: str) -> Path:
        return self.rom_dir / f"{rom_id}.gb"

    def _state_path(self, state_id: str) -> Path:
        return self.state_dir / f"{state_id}.state"

    # ---------------------------------------------------------------------- roms
    def add_rom(self, data: bytes) -> tuple[RomRecord, bool]:
        """Store a ROM. Returns ``(record, created)``; uploading the same image
        twice is idempotent. Raises :class:`gbjit.CartridgeError` if invalid."""
        cart = Cartridge.parse(data)
        rom_id = cart.sha256[:16]
        with self._db() as db:
            row = db.execute("SELECT * FROM roms WHERE id = ?", (rom_id,)).fetchone()
            if row:
                return RomRecord(**dict(row)), False
            self._atomic_write(self._rom_path(rom_id), data)
            record = RomRecord(
                id=rom_id,
                title=cart.title or "(untitled)",
                sha256=cart.sha256,
                size=cart.rom_size,
                mbc=cart.mbc,
                ram_size=cart.ram_size,
                created_at=time.time(),
            )
            db.execute(
                "INSERT INTO roms VALUES (:id,:title,:sha256,:size,:mbc,:ram_size,:created_at)",
                record.__dict__,
            )
            return record, True

    def get_rom(self, rom_id: str) -> RomRecord:
        with self._db() as db:
            row = db.execute("SELECT * FROM roms WHERE id = ?", (rom_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"ROM {rom_id!r} not found")
        return RomRecord(**dict(row))

    def list_roms(self) -> list[RomRecord]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM roms ORDER BY created_at, id").fetchall()
        return [RomRecord(**dict(r)) for r in rows]

    def read_rom(self, rom_id: str) -> bytes:
        self.get_rom(rom_id)
        return self._rom_path(rom_id).read_bytes()

    def delete_rom(self, rom_id: str) -> None:
        self.get_rom(rom_id)
        states = self.list_states(rom_id)
        with self._db() as db:
            db.execute("DELETE FROM roms WHERE id = ?", (rom_id,))
        for state in states:
            self._state_path(state.id).unlink(missing_ok=True)
        self._rom_path(rom_id).unlink(missing_ok=True)

    # -------------------------------------------------------------------- states
    def add_state(self, rom_id: str, name: str, blob: bytes, frame: int) -> StateRecord:
        self.get_rom(rom_id)
        record = StateRecord(
            id=uuid.uuid4().hex[:12],
            rom_id=rom_id,
            name=name,
            size=len(blob),
            frame=frame,
            created_at=time.time(),
        )
        self._atomic_write(self._state_path(record.id), blob)
        with self._db() as db:
            db.execute(
                "INSERT INTO states VALUES (:id,:rom_id,:name,:size,:frame,:created_at)",
                record.__dict__,
            )
        return record

    def get_state(self, state_id: str) -> StateRecord:
        with self._db() as db:
            row = db.execute("SELECT * FROM states WHERE id = ?", (state_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"save state {state_id!r} not found")
        return StateRecord(**dict(row))

    def list_states(self, rom_id: str) -> list[StateRecord]:
        with self._db() as db:
            rows = db.execute(
                "SELECT * FROM states WHERE rom_id = ? ORDER BY created_at, id", (rom_id,)
            ).fetchall()
        return [StateRecord(**dict(r)) for r in rows]

    def read_state(self, state_id: str) -> bytes:
        self.get_state(state_id)
        return self._state_path(state_id).read_bytes()

    def delete_state(self, state_id: str) -> None:
        self.get_state(state_id)
        with self._db() as db:
            db.execute("DELETE FROM states WHERE id = ?", (state_id,))
        self._state_path(state_id).unlink(missing_ok=True)
