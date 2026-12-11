"""WebSocket event server (spec "Giao thức sự kiện", ws://localhost:8765).

New clients get `hello`, the current state and then the last `status` (if any). The state is the last broadcast `state`
event with every broadcast `move` applied since (initially SOLVED, reason "reset").
Client messages {"cmd": "start_scan" | "reset"} are passed to the on_command callback (sync or
async); anything else is ignored.
"""
from __future__ import annotations

import asyncio
import inspect
import json

from websockets.asyncio.server import broadcast, serve

from . import events
from .cube.model import SOLVED, apply_moves

COMMANDS = ("start_scan", "reset")


class EventServer:
    def __init__(self, host: str = "localhost", port: int = 8765):
        self.host = host
        self.port = port        # the bound port once started (port=0 picks a free one)
        self.facelets = SOLVED
        self._reason = "reset"
        self._status: dict | None = None   # last broadcast status event
        self._clients: set = set()
        self._callback = None
        self._server = None
        self._connected = asyncio.Event()   # set once the first client has connected

    def on_command(self, cb) -> None:
        self._callback = cb

    async def start(self) -> None:
        self._server = await serve(self._handle, self.host, self.port)
        self.port = self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def __aenter__(self) -> "EventServer":
        await self.start()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.stop()

    async def wait_for_client(self) -> None:
        """Return once at least one client has connected (immediately if one already has)."""
        await self._connected.wait()

    async def broadcast(self, ev: dict) -> None:
        if ev["type"] == "state":
            self.facelets, self._reason = ev["facelets"], ev["reason"]
        elif ev["type"] == "status" and ev["mode"] != "hint":   # a hint is transient: not the mode
            self._status = ev
        elif ev["type"] == "move":
            self.facelets = apply_moves(self.facelets, [ev["move"]])
        broadcast(self._clients, json.dumps(ev))

    async def _handle(self, ws) -> None:
        # synchronous sends + registration: no broadcast can slip in between
        broadcast([ws], json.dumps(events.hello()))
        broadcast([ws], json.dumps(events.state(self.facelets, self._reason)))
        if self._status is not None:
            broadcast([ws], json.dumps(self._status))
        self._clients.add(ws)
        self._connected.set()
        try:
            async for msg in ws:
                try:
                    cmd = json.loads(msg).get("cmd")
                except (ValueError, AttributeError):
                    continue
                if cmd in COMMANDS and self._callback is not None:
                    r = self._callback(cmd)
                    if inspect.isawaitable(r):
                        await r
        finally:
            self._clients.discard(ws)
