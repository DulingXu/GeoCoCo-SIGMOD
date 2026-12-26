"""Local IPC/TCP Sidecar Bridge Server for C++ (GeoGauss) & Go (CockroachDB) Integration (§5).

Allows external C++/Go database processes to invoke GeoCoCo's Planner, Filter, and Communicator
over a lightweight length-prefixed localhost socket without embedding Python inside the DB binary.
"""

from __future__ import annotations

import asyncio
import base64
import json
import struct
from typing import Dict, Optional

import numpy as np

from geococo.communicator.hierarchical_comm import GeoCoCoCommunicator
from geococo.config import GeoCoCoConfig
from geococo.crdt.delta_crdt import EpochDeltaBatch, UpdateOp


class GeoCoCoBridgeServer:
    """Sidecar IPC server bridging C++/Go database engines to `GeoCoCoCommunicator`."""

    def __init__(
        self,
        communicator: GeoCoCoCommunicator,
        bind_host: str = "127.0.0.1",
        bind_port: int = 19900,
    ) -> None:
        self.communicator = communicator
        self.bind_host = bind_host
        self.bind_port = bind_port
        self._server: Optional[asyncio.AbstractServer] = None
        self.bound_port: int = bind_port

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._handle_client, host=self.bind_host, port=self.bind_port
        )
        sock = self._server.sockets[0]
        self.bound_port = int(sock.getsockname()[1])

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            while not reader.at_eof():
                hdr = await reader.readexactly(4)
                (msg_len,) = struct.unpack("!I", hdr)
                raw = await reader.readexactly(msg_len)
                req = json.loads(raw.decode("utf-8"))
                resp = await self._dispatch(req)
                out_bytes = json.dumps(resp, separators=(",", ":")).encode("utf-8")
                writer.write(struct.pack("!I", len(out_bytes)) + out_bytes)
                await writer.drain()
        except asyncio.IncompleteReadError:
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def _dispatch(self, req: Dict[str, object]) -> Dict[str, object]:
        cmd = str(req.get("cmd", ""))
        if cmd == "GET_PLAN":
            p = self.communicator.active_plan
            return {
                "status": "OK",
                "plan_id": p.plan_id,
                "num_groups": p.num_groups,
                "node_to_group": list(p.node_to_group),
                "group_aggregators": list(p.group_aggregators),
                "relay_matrix": p.relay_matrix.tolist(),
            }

        if cmd == "REPORT_RTT":
            src = int(req["src"])  # type: ignore[arg-type]
            dst = int(req["dst"])  # type: ignore[arg-type]
            rtt_ms = float(req["rtt_ms"])  # type: ignore[arg-type]
            round_idx = int(req.get("round_idx", 1))  # type: ignore[arg-type]
            mat = self.communicator.transport._latency_ms.copy()
            mat[src, dst] = rtt_ms
            replanned = self.communicator.observe_network(mat, round_idx=round_idx)
            return {"status": "OK", "replanned": replanned, "plan_id": self.communicator.active_plan.plan_id}

        if cmd == "ALL_TO_ALL":
            epoch_id = int(req["epoch_id"])  # type: ignore[arg-type]
            node_id = int(req["node_id"])  # type: ignore[arg-type]
            raw_b64 = str(req.get("payload_b64", ""))
            payload_str = base64.b64decode(raw_b64).decode("utf-8", errors="replace") if raw_b64 else ""

            batches = {
                i: EpochDeltaBatch(epoch_id=epoch_id, source_node=i, updates=[])
                for i in range(self.communicator.num_nodes)
            }
            batches[node_id].updates.append(
                UpdateOp(
                    tx_id=f"ext-{epoch_id}-{node_id}",
                    origin_node=node_id,
                    epoch_id=epoch_id,
                    key=f"ext_batch:{node_id}",
                    op_kind="PUT",
                    value=payload_str,
                    version=(epoch_id, 1, node_id),
                )
            )
            delivered, res = await self.communicator.all_to_all(epoch_id, batches)
            merged_json = json.dumps([u.to_dict() for u in delivered.get(node_id, [])]).encode("utf-8")
            return {
                "status": "OK",
                "merged_b64": base64.b64encode(merged_json).decode("ascii"),
                "plan_id": res.plan_id,
                "pruned_ops": res.total_pruned_ops,
            }

        return {"status": "ERR", "detail": f"Unknown command: {cmd}"}
