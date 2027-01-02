"""FastAPI application.

Endpoint summary (see the README for curl examples)::

    GET    /health
    POST   /roms                         upload a ROM (raw body)
    GET    /roms | /roms/{id}
    DELETE /roms/{id}
    POST   /roms/{id}/run                headless run, returns serial output + verdict
    GET    /roms/{id}/screenshot         PNG of the screen after N frames
    GET    /roms/{id}/audio.wav          WAV of the first N frames of audio
    GET    /roms/{id}/states             list saved states
    POST   /sessions                     start an emulation session
    POST   /sessions/{sid}/step          advance frames, optionally pressing buttons
    GET    /sessions/{sid}/screen.png
    POST   /sessions/{sid}/states        save the session to storage
    POST   /sessions/{sid}/load          restore a stored state into the session
    DELETE /sessions/{sid}
    GET    /states/{id}                  download a state blob
    DELETE /states/{id}
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Literal, TypeAlias

from fastapi import FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, ValidationError, field_validator

from .. import __version__
from ..audio import encode_wav, record
from ..cartridge import CartridgeError
from ..emulator import GameBoy, StateError
from ..headless import run_headless
from ..png import encode_png
from ..state import BUTTONS
from .sessions import Session, SessionLimitError, SessionManager
from .storage import NotFoundError, RomRecord, StateRecord, Storage

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
Button: TypeAlias = Literal["right", "left", "up", "down", "a", "b", "select", "start"]


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("data")
    max_sessions: int = 16
    session_ttl: float = 900.0
    max_frames: int = 18_000  # per request; 18000 frames = 5 minutes of emulated time

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            data_dir=Path(os.environ.get("GBJIT_DATA_DIR", "data")),
            max_sessions=int(os.environ.get("GBJIT_MAX_SESSIONS", "16")),
            session_ttl=float(os.environ.get("GBJIT_SESSION_TTL", "900")),
            max_frames=int(os.environ.get("GBJIT_MAX_FRAMES", "18000")),
        )


# ----------------------------------------------------------------------- schemas
class RomInfo(BaseModel):
    id: str
    title: str
    sha256: str
    size: int
    mbc: int
    ram_size: int
    created_at: float

    @classmethod
    def of(cls, r: RomRecord) -> RomInfo:
        return cls(**asdict(r))


class StateInfo(BaseModel):
    id: str
    rom_id: str
    name: str
    size: int
    frame: int
    created_at: float

    @classmethod
    def of(cls, r: StateRecord) -> StateInfo:
        return cls(**asdict(r))


class RunResult(BaseModel):
    status: str
    frames: int
    serial: str
    seconds: float
    fps: float
    realtime_factor: float
    screen_sha256: str


class CreateSession(BaseModel):
    rom_id: str
    state_id: str | None = None


class SessionInfo(BaseModel):
    id: str
    rom_id: str
    frame: int
    screen_sha256: str


class StepRequest(BaseModel):
    frames: int = Field(default=1, ge=1)
    press: list[Button] = Field(default_factory=list)
    release: list[Button] = Field(default_factory=list)

    @field_validator("press", "release", mode="before")
    @classmethod
    def normalize_buttons(cls, value: object) -> object:
        if isinstance(value, list):
            return [name.lower() if isinstance(name, str) else name for name in value]
        return value


class SaveRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class LoadRequest(BaseModel):
    state_id: str


PNG: dict[int | str, dict[str, object]] = {
    200: {"content": {"image/png": {}}, "description": "PNG image"}
}


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    storage = Storage(cfg.data_dir)
    sessions = SessionManager(cfg.max_sessions, cfg.session_ttl)
    app = FastAPI(title="gbjit", version=__version__, summary="Game Boy emulator service")
    app.state.storage = storage
    app.state.sessions = sessions
    link_rooms: dict[str, list[WebSocket]] = {}
    app.state.link_rooms = link_rooms

    def rom_or_404(rom_id: str) -> RomRecord:
        try:
            return storage.get_rom(rom_id)
        except NotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc

    def session_or_404(sid: str) -> Session:
        session = sessions.get(sid)
        if session is None:
            raise HTTPException(404, f"session {sid!r} not found or expired")
        return session

    def check_frames(frames: int) -> None:
        if frames > cfg.max_frames:
            raise HTTPException(422, f"frames may not exceed {cfg.max_frames}")

    def check_buttons(names: list[Button]) -> None:
        bad = [n for n in names if n.lower() not in BUTTONS]
        if bad:
            raise HTTPException(422, f"unknown buttons {bad}; valid: {sorted(BUTTONS)}")

    def load_gb(rom_id: str) -> GameBoy:
        rom_or_404(rom_id)
        return GameBoy(storage.read_rom(rom_id))

    # ------------------------------------------------------------------- health
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def web_client() -> HTMLResponse:
        html = Path(__file__).with_name("client.html").read_text(encoding="utf-8")
        return HTMLResponse(html)

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "version": __version__, "sessions": len(sessions)}

    # --------------------------------------------------------------------- roms
    @app.post("/roms", response_model=RomInfo, status_code=201)
    async def upload_rom(request: Request, response: Response) -> RomInfo:
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "ROM too large")
        body = await request.body()
        if len(body) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "ROM too large")
        try:
            record, created = storage.add_rom(body)
        except CartridgeError as exc:
            raise HTTPException(422, str(exc)) from exc
        if not created:
            response.status_code = 200
        return RomInfo.of(record)

    @app.get("/roms", response_model=list[RomInfo])
    def list_roms() -> list[RomInfo]:
        return [RomInfo.of(r) for r in storage.list_roms()]

    @app.get("/roms/{rom_id}", response_model=RomInfo)
    def get_rom(rom_id: str) -> RomInfo:
        return RomInfo.of(rom_or_404(rom_id))

    @app.delete("/roms/{rom_id}", status_code=204)
    def delete_rom(rom_id: str) -> Response:
        rom_or_404(rom_id)
        storage.delete_rom(rom_id)
        return Response(status_code=204)

    @app.post("/roms/{rom_id}/run", response_model=RunResult)
    def run_rom(
        rom_id: str,
        frames: Annotated[int | None, Query(ge=1)] = None,
        until_verdict: bool = True,
    ) -> RunResult:
        """Headless run. Stops early when a test ROM prints Passed/Failed."""
        rom_or_404(rom_id)
        frames = min(600, cfg.max_frames) if frames is None else frames
        check_frames(frames)
        result = run_headless(
            storage.read_rom(rom_id), max_frames=frames, stop_on_verdict=until_verdict
        )
        return RunResult(
            status=result.status,
            frames=result.frames,
            serial=result.serial,
            seconds=result.seconds,
            fps=result.fps,
            realtime_factor=result.realtime_factor,
            screen_sha256=result.screen_sha256,
        )

    @app.get("/roms/{rom_id}/screenshot", responses=PNG)
    def screenshot(
        rom_id: str,
        frames: Annotated[int, Query(ge=1)] = 120,
        scale: Annotated[int, Query(ge=1, le=8)] = 3,
    ) -> Response:
        rom_or_404(rom_id)
        check_frames(frames)
        gb = load_gb(rom_id)
        gb.run_frames(frames)
        return Response(encode_png(gb.rgb(), scale), media_type="image/png")

    @app.get("/roms/{rom_id}/audio.wav", responses={200: {"content": {"audio/wav": {}}}})
    def rom_audio(rom_id: str, frames: Annotated[int, Query(ge=1)] = 300) -> Response:
        """Stereo 44.1 kHz WAV of the first ``frames`` frames (60 frames is one second)."""
        rom_or_404(rom_id)
        check_frames(frames)
        gb = load_gb(rom_id)
        return Response(encode_wav(record(gb, frames)), media_type="audio/wav")

    @app.get("/roms/{rom_id}/states", response_model=list[StateInfo])
    def list_states(rom_id: str) -> list[StateInfo]:
        rom_or_404(rom_id)
        return [StateInfo.of(s) for s in storage.list_states(rom_id)]

    # ----------------------------------------------------------------- sessions
    def info(session: Session) -> SessionInfo:
        return SessionInfo(
            id=session.id,
            rom_id=session.rom_id,
            frame=session.gb.frames,
            screen_sha256=session.gb.screen_hash(),
        )

    @app.post("/sessions", response_model=SessionInfo, status_code=201)
    def create_session(body: CreateSession) -> SessionInfo:
        gb = load_gb(body.rom_id)
        if body.state_id:
            try:
                state = storage.get_state(body.state_id)
                if state.rom_id != body.rom_id:
                    raise HTTPException(422, "state belongs to a different ROM")
                gb.load_state(storage.read_state(body.state_id))
            except NotFoundError as exc:
                raise HTTPException(404, str(exc)) from exc
            except StateError as exc:
                raise HTTPException(422, str(exc)) from exc
        try:
            session = sessions.create(body.rom_id, gb)
        except SessionLimitError as exc:
            raise HTTPException(429, str(exc)) from exc
        return info(session)

    @app.get("/sessions/{sid}", response_model=SessionInfo)
    def get_session(sid: str) -> SessionInfo:
        session = session_or_404(sid)
        with session.lock:
            return info(session)

    @app.post("/sessions/{sid}/step", response_model=SessionInfo)
    def step_session(sid: str, body: StepRequest) -> SessionInfo:
        check_frames(body.frames)
        check_buttons(body.press + body.release)
        session = session_or_404(sid)
        with session.lock:
            session.gb.press(*body.press)
            session.gb.release(*body.release)
            session.gb.run_frames(body.frames)
            return info(session)

    @app.get("/sessions/{sid}/screen.png", responses=PNG)
    def session_screen(sid: str, scale: Annotated[int, Query(ge=1, le=8)] = 3) -> Response:
        session = session_or_404(sid)
        with session.lock:
            rgb = session.gb.rgb()
        return Response(encode_png(rgb, scale), media_type="image/png")

    @app.websocket("/sessions/{sid}/stream")
    async def session_stream(websocket: WebSocket, sid: str) -> None:
        """Stream raw 160x144 RGB24 frames in response to JSON step/input messages."""
        session = sessions.get(sid)
        if session is None:
            await websocket.close(code=1008, reason=f"session {sid!r} not found or expired")
            return
        await websocket.accept()

        def step_and_capture(req: StepRequest) -> bytes:
            with session.lock:
                session.gb.press(*req.press)
                session.gb.release(*req.release)
                session.gb.run_frames(req.frames)
                return session.gb.rgb().tobytes()

        try:
            while True:
                raw = await websocket.receive_text()
                try:
                    req = StepRequest.model_validate_json(raw)
                    if req.frames > cfg.max_frames:
                        raise ValueError(f"frames may not exceed {cfg.max_frames}")
                except (ValidationError, ValueError) as exc:
                    await websocket.send_json({"error": str(exc)})
                    continue
                if sessions.get(sid) is None:
                    await websocket.close(code=1008, reason=f"session {sid!r} expired")
                    return
                frame = await asyncio.to_thread(step_and_capture, req)
                await websocket.send_bytes(frame)
        except WebSocketDisconnect:
            return

    @app.websocket("/link/{room}")
    async def link_relay(websocket: WebSocket, room: str) -> None:
        """Relay serial link-cable bytes between up to two browser/remote peers."""
        peers = link_rooms.setdefault(room, [])
        if len(peers) >= 2:
            await websocket.close(code=1008, reason="link room is full")
            return
        await websocket.accept()
        peers.append(websocket)
        connected = len(peers) == 2
        for peer in list(peers):
            await peer.send_json({"type": "peer", "connected": connected})
        try:
            while True:
                msg = await websocket.receive_text()
                for peer in list(peers):
                    if peer is not websocket:
                        await peer.send_text(msg)
        except WebSocketDisconnect:
            if websocket in peers:
                peers.remove(websocket)
            for peer in list(peers):
                await peer.send_json({"type": "peer", "connected": False})
            if not peers:
                link_rooms.pop(room, None)

    @app.delete("/sessions/{sid}", status_code=204)
    def delete_session(sid: str) -> Response:
        if not sessions.delete(sid):
            raise HTTPException(404, f"session {sid!r} not found or expired")
        return Response(status_code=204)

    @app.post("/sessions/{sid}/states", response_model=StateInfo, status_code=201)
    def save_state(sid: str, body: SaveRequest) -> StateInfo:
        session = session_or_404(sid)
        with session.lock:
            blob = session.gb.save_state()
            frame = session.gb.frames
        return StateInfo.of(storage.add_state(session.rom_id, body.name, blob, frame))

    @app.post("/sessions/{sid}/load", response_model=SessionInfo)
    def load_state(sid: str, body: LoadRequest) -> SessionInfo:
        session = session_or_404(sid)
        try:
            state = storage.get_state(body.state_id)
            if state.rom_id != session.rom_id:
                raise HTTPException(422, "state belongs to a different ROM")
            blob = storage.read_state(body.state_id)
        except NotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        with session.lock:
            try:
                session.gb.load_state(blob)
            except StateError as exc:
                raise HTTPException(422, str(exc)) from exc
            return info(session)

    # ------------------------------------------------------------------- states
    @app.get("/states/{state_id}")
    def download_state(state_id: str) -> Response:
        try:
            storage.get_state(state_id)
            blob = storage.read_state(state_id)
        except NotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        return Response(blob, media_type="application/octet-stream")

    @app.delete("/states/{state_id}", status_code=204)
    def delete_state(state_id: str) -> Response:
        try:
            storage.delete_state(state_id)
        except NotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        return Response(status_code=204)

    return app


def app_factory() -> FastAPI:
    """Entry point for ``uvicorn gbjit.service.app:app_factory --factory``."""
    return create_app()
