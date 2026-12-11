import asyncio
import json

from websockets.asyncio.client import connect

from rubikcv import events
from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.server import EventServer


async def _recv(ws):
    return json.loads(await asyncio.wait_for(ws.recv(), 2))


def test_client_gets_hello_state_events_and_commands():
    async def main():
        got = []
        srv = EventServer(port=0)
        srv.on_command(got.append)
        async with srv:
            url = f"ws://localhost:{srv.port}"
            async with connect(url) as ws:
                assert await _recv(ws) == events.hello()
                assert await _recv(ws) == events.state(SOLVED, "reset")
                await srv.broadcast(events.move("R", 1.0))
                assert await _recv(ws) == events.move("R", 1.0)
                await ws.send(json.dumps({"cmd": "reset"}))
                await ws.send("not json")
                await ws.send(json.dumps({"cmd": "bogus"}))
                await ws.send(json.dumps({"cmd": "start_scan"}))
                for _ in range(100):
                    if len(got) == 2:
                        break
                    await asyncio.sleep(0.01)
            assert got == ["reset", "start_scan"]
            # a late client gets the state as updated by the events broadcast so far
            async with connect(url) as ws2:
                await _recv(ws2)
                assert (await _recv(ws2))["facelets"] == apply_moves(SOLVED, "R")
                await srv.broadcast(events.state(SOLVED, "scan"))
                assert await _recv(ws2) == events.state(SOLVED, "scan")
    asyncio.run(main())


def test_async_command_callback_is_awaited():
    async def main():
        got = []

        async def cb(cmd):
            got.append(cmd)

        srv = EventServer(port=0)
        srv.on_command(cb)
        async with srv:
            async with connect(f"ws://localhost:{srv.port}") as ws:
                await _recv(ws)
                await _recv(ws)
                await ws.send(json.dumps({"cmd": "start_scan"}))
                for _ in range(100):
                    if got:
                        break
                    await asyncio.sleep(0.01)
        assert got == ["start_scan"]
    asyncio.run(main())


def test_wait_for_client_returns_once_a_client_connects():
    async def main():
        async with EventServer(port=0) as srv:
            waiter = asyncio.create_task(srv.wait_for_client())
            await asyncio.sleep(0.05)
            assert not waiter.done()
            async with connect(f"ws://localhost:{srv.port}") as ws:
                await _recv(ws)
                await asyncio.wait_for(waiter, 2)
            await asyncio.wait_for(srv.wait_for_client(), 2)  # already connected once: immediate

    asyncio.run(main())


def test_late_client_gets_the_last_status_after_state():
    async def main():
        async with EventServer(port=0) as srv:
            url = f"ws://localhost:{srv.port}"
            async with connect(url) as ws:  # no status broadcast yet: hello + state only
                await _recv(ws)
                await _recv(ws)
                await srv.broadcast(events.status("scan", "show U", ["F"]))
                await srv.broadcast(events.status("track", "scan complete"))
                assert (await _recv(ws))["mode"] == "scan"
            async with connect(url) as ws2:
                assert await _recv(ws2) == events.hello()
                assert (await _recv(ws2))["type"] == "state"
                assert await _recv(ws2) == events.status("track", "scan complete")

    asyncio.run(main())


def test_hint_status_is_not_cached_for_late_clients():
    async def main():
        async with EventServer(port=0) as srv:
            await srv.broadcast(events.status("mismatch", "cube does not match"))
            await srv.broadcast(events.status("hint", "more light"))
            async with connect(f"ws://localhost:{srv.port}") as ws:
                await _recv(ws)
                await _recv(ws)
                assert await _recv(ws) == events.status("mismatch", "cube does not match")

    asyncio.run(main())
