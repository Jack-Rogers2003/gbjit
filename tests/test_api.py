from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx2 import Response
from starlette.websockets import WebSocketDisconnect

from gbjit import build_rom, build_serial_rom, build_workload_rom
from gbjit.service.app import Settings, create_app


@pytest.fixture
def client(tmp_path: Path) -> Generator[TestClient, None, None]:
    app = create_app(Settings(data_dir=tmp_path, max_sessions=2, max_frames=500))
    with TestClient(app) as c:
        yield c


def upload(client: TestClient, rom: bytes) -> Response:
    return client.post("/roms", content=rom, headers={"content-type": "application/octet-stream"})


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["sessions"] == 0


def test_web_client_served_at_root(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "/stream" in resp.text


def test_rom_library_crud(client: TestClient) -> None:
    rom = build_workload_rom()
    created = upload(client, rom)
    assert created.status_code == 201
    info = created.json()
    assert info["title"] == "WORKLOAD" and info["size"] == len(rom)
    assert upload(client, rom).status_code == 200  # idempotent
    assert [r["id"] for r in client.get("/roms").json()] == [info["id"]]
    assert client.get(f"/roms/{info['id']}").json() == info
    assert client.delete(f"/roms/{info['id']}").status_code == 204
    assert client.get(f"/roms/{info['id']}").status_code == 404


def test_invalid_and_oversized_uploads(client: TestClient) -> None:
    assert upload(client, b"nope").status_code == 422
    assert upload(client, b"\x00" * (9 * 1024 * 1024)).status_code == 413


def test_headless_run_reports_verdict(client: TestClient) -> None:
    rom_id = upload(client, build_serial_rom(b"Passed\n")).json()["id"]
    result = client.post(f"/roms/{rom_id}/run", params={"frames": 300}).json()
    assert result["status"] == "passed" and result["serial"] == "Passed\n"
    failing = upload(client, build_serial_rom(b"Failed\n")).json()["id"]
    assert client.post(f"/roms/{failing}/run", params={"frames": 300}).json()["status"] == "failed"


def test_frame_cap_enforced(client: TestClient) -> None:
    rom_id = upload(client, build_workload_rom()).json()["id"]
    assert client.post(f"/roms/{rom_id}/run", params={"frames": 501}).status_code == 422


def test_screenshot_is_png(client: TestClient) -> None:
    rom_id = upload(client, build_workload_rom()).json()["id"]
    resp = client.get(f"/roms/{rom_id}/screenshot", params={"frames": 5, "scale": 2})
    assert resp.status_code == 200 and resp.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_session_stepping_and_button_validation(client: TestClient) -> None:
    rom_id = upload(client, build_workload_rom()).json()["id"]
    sid = client.post("/sessions", json={"rom_id": rom_id}).json()["id"]
    before = client.get(f"/sessions/{sid}").json()
    after = client.post(f"/sessions/{sid}/step", json={"frames": 4, "press": ["a"]}).json()
    assert after["frame"] == before["frame"] + 4
    bad = client.post(f"/sessions/{sid}/step", json={"press": ["turbo"]})
    assert bad.status_code == 422
    png = client.get(f"/sessions/{sid}/screen.png").content
    assert png[:4] == b"\x89PNG"
    assert client.delete(f"/sessions/{sid}").status_code == 204
    assert client.get(f"/sessions/{sid}").status_code == 404


def test_save_state_and_restore_is_deterministic(client: TestClient) -> None:
    rom_id = upload(client, build_workload_rom()).json()["id"]
    sid = client.post("/sessions", json={"rom_id": rom_id}).json()["id"]
    client.post(f"/sessions/{sid}/step", json={"frames": 5})
    state = client.post(f"/sessions/{sid}/states", json={"name": "checkpoint"})
    assert state.status_code == 201
    state_id = state.json()["id"]
    assert client.get(f"/roms/{rom_id}/states").json()[0]["name"] == "checkpoint"

    ahead = client.post(f"/sessions/{sid}/step", json={"frames": 12}).json()
    client.post(f"/sessions/{sid}/load", json={"state_id": state_id})
    replay = client.post(f"/sessions/{sid}/step", json={"frames": 12}).json()
    assert replay["screen_sha256"] == ahead["screen_sha256"]

    fresh = client.post("/sessions", json={"rom_id": rom_id, "state_id": state_id}).json()
    assert fresh["frame"] == 5
    assert client.get(f"/states/{state_id}").content[:2] == b"PK"
    assert client.delete(f"/states/{state_id}").status_code == 204
    assert client.get(f"/states/{state_id}").status_code == 404


def test_state_cannot_cross_roms(client: TestClient) -> None:
    a = upload(client, build_workload_rom()).json()["id"]
    b = upload(client, build_rom(b"\x18\xfe", title="OTHER")).json()["id"]
    sid_a = client.post("/sessions", json={"rom_id": a}).json()["id"]
    state_id = client.post(f"/sessions/{sid_a}/states", json={"name": "s"}).json()["id"]
    sid_b = client.post("/sessions", json={"rom_id": b}).json()["id"]
    assert client.post(f"/sessions/{sid_b}/load", json={"state_id": state_id}).status_code == 422


def test_session_limit(client: TestClient) -> None:
    rom_id = upload(client, build_workload_rom()).json()["id"]
    assert client.post("/sessions", json={"rom_id": rom_id}).status_code == 201
    assert client.post("/sessions", json={"rom_id": rom_id}).status_code == 201
    assert client.post("/sessions", json={"rom_id": rom_id}).status_code == 429


def test_unknown_ids_return_404(client: TestClient) -> None:
    assert client.post("/sessions", json={"rom_id": "missing"}).status_code == 404
    assert client.get("/roms/missing/states").status_code == 404
    assert client.post("/roms/missing/run").status_code == 404


def test_websocket_session_stream(client: TestClient) -> None:
    rom_id = upload(client, build_workload_rom()).json()["id"]
    sid = client.post("/sessions", json={"rom_id": rom_id}).json()["id"]

    with client.websocket_connect(f"/sessions/{sid}/stream") as ws:
        ws.send_json({"frames": 3, "press": ["a"]})
        frame = ws.receive_bytes()
        assert len(frame) == 160 * 144 * 3

        ws.send_json({"frames": 501})
        err = ws.receive_json()
        assert "error" in err

        ws.send_json({"frames": 2, "release": ["a"]})
        frame2 = ws.receive_bytes()
        assert len(frame2) == 160 * 144 * 3

    assert client.get(f"/sessions/{sid}").json()["frame"] == 5

    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/sessions/missing/stream"):
        pass


def test_websocket_link_cable_relay(client: TestClient) -> None:
    with client.websocket_connect("/link/room1") as ws_a:
        assert ws_a.receive_json() == {"type": "peer", "connected": False}
        with client.websocket_connect("/link/room1") as ws_b:
            assert ws_a.receive_json() == {"type": "peer", "connected": True}
            assert ws_b.receive_json() == {"type": "peer", "connected": True}

            with pytest.raises(WebSocketDisconnect), client.websocket_connect("/link/room1"):
                pass

            ws_a.send_json({"type": "serial", "byte": 0x5A})
            assert ws_b.receive_json() == {"type": "serial", "byte": 0x5A}
            ws_b.send_json({"type": "serial", "byte": 0xA5})
            assert ws_a.receive_json() == {"type": "serial", "byte": 0xA5}

        assert ws_a.receive_json() == {"type": "peer", "connected": False}
