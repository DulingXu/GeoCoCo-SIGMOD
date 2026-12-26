"""Async TCP Overlay Transport with User-Space TIV Relays and WAN Link Shaping (§5, §6.1, §6.5)."""

from __future__ import annotations

import asyncio
import json
import struct
from dataclasses import dataclass, field
from typing import Callable, Coroutine, Dict, Optional, Set, Tuple

import numpy as np

from geococo.config import TransportConfig
from geococo.transport.compression import decode_payload, encode_payload

MessageHandler = Callable[[Dict[str, object], bytes], Coroutine[object, object, bytes]]


@dataclass
class NetworkTrafficStats:
    """NIC-level wire byte and message counters across the cluster (§6.1, §6.4)."""

    total_wire_bytes: int = 0
    inter_group_wan_bytes: int = 0
    intra_group_bytes: int = 0
    total_messages: int = 0
    relay_forwarded_messages: int = 0
    failover_direct_messages: int = 0
    per_node_egress_bytes: Dict[int, int] = field(default_factory=dict)
    pair_message_counts: Optional[np.ndarray] = None

    def reset(self, num_nodes: int) -> None:
        self.total_wire_bytes = 0
        self.inter_group_wan_bytes = 0
        self.intra_group_bytes = 0
        self.total_messages = 0
        self.relay_forwarded_messages = 0
        self.failover_direct_messages = 0
        self.per_node_egress_bytes = {i: 0 for i in range(num_nodes)}
        self.pair_message_counts = np.zeros((num_nodes, num_nodes), dtype=np.int64)


async def _write_frame(writer: asyncio.StreamWriter, header: Dict[str, object], payload: bytes) -> int:
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    total_len = 2 + len(hdr_bytes) + len(payload)
    frame = struct.pack("!IH", total_len, len(hdr_bytes)) + hdr_bytes + payload
    writer.write(frame)
    await writer.drain()
    return len(frame)


async def _read_frame(reader: asyncio.StreamReader) -> Tuple[Dict[str, object], bytes]:
    prefix = await reader.readexactly(6)
    total_len, hdr_len = struct.unpack("!IH", prefix)
    rest = await reader.readexactly(total_len - 2)
    hdr_bytes = rest[:hdr_len]
    payload = rest[hdr_len:]
    header = json.loads(hdr_bytes.decode("utf-8"))
    return header, payload


class TcpOverlayClusterTransport:
    """Real asyncio TCP transport supporting multi-node endpoints, TIV relays, and WAN shaping.

    Each logical replica binds its own TCP server socket `(host, base_port + node_id)` (or OS-assigned
    ephemeral port when `base_port == 0`), allowing genuine socket framing, user-space TIV relay
    forwarding (`src -> relay -> dst`), node failure simulation, and automatic direct-path fallback.
    """

    def __init__(
        self,
        num_nodes: int,
        config: TransportConfig = TransportConfig(),
        latency_matrix_ms: Optional[np.ndarray] = None,
        seed: int = 99,
    ) -> None:
        self.num_nodes = num_nodes
        self.config = config
        self._latency_ms = (
            latency_matrix_ms.astype(np.float64, copy=True)
            if latency_matrix_ms is not None
            else np.zeros((num_nodes, num_nodes), dtype=np.float64)
        )
        self._rng = np.random.default_rng(seed)
        self._servers: Dict[int, asyncio.AbstractServer] = {}
        self._endpoints: Dict[int, Tuple[str, int]] = {}
        self._handlers: Dict[int, MessageHandler] = {}
        self._failed_nodes: Set[int] = set()
        self._nic_free_at_sec: Dict[int, float] = {i: 0.0 for i in range(num_nodes)}
        self.stats = NetworkTrafficStats()
        self.stats.reset(num_nodes)

    def set_latency_matrix(self, matrix_ms: np.ndarray) -> None:
        self._latency_ms = matrix_ms.astype(np.float64, copy=True)

    def register_handler(self, node_id: int, handler: MessageHandler) -> None:
        self._handlers[node_id] = handler

    def fail_node(self, node_id: int) -> None:
        """Simulate crash / unreachability of a replica or relay node for failover testing."""
        self._failed_nodes.add(node_id)

    def recover_node(self, node_id: int) -> None:
        self._failed_nodes.discard(node_id)

    def is_node_failed(self, node_id: int) -> bool:
        return node_id in self._failed_nodes

    async def start(self) -> None:
        """Start real asyncio TCP server listeners for all nodes."""
        for node_id in range(self.num_nodes):
            req_port = 0 if self.config.base_port == 0 else (self.config.base_port + node_id)
            server = await asyncio.start_server(
                lambda r, w, nid=node_id: self._handle_conn(nid, r, w),
                host=self.config.host,
                port=req_port,
            )
            sock = server.sockets[0]
            bound_addr = sock.getsockname()
            self._servers[node_id] = server
            self._endpoints[node_id] = (str(bound_addr[0]), int(bound_addr[1]))

    async def stop(self) -> None:
        for server in self._servers.values():
            server.close()
        for server in self._servers.values():
            await server.wait_closed()
        self._servers.clear()
        self._endpoints.clear()

    def endpoint_of(self, node_id: int) -> Tuple[str, int]:
        return self._endpoints[node_id]

    async def _emulate_hop_delay(
        self, src: int, dst: int, wire_bytes: int, is_inter_group: bool = True
    ) -> None:
        if not self.config.emulate_wan_delay or src == dst:
            return
        import time as _time

        prop_ms = float(self._latency_ms[src, dst])
        if self.config.jitter_ms > 0.0:
            prop_ms += float(self._rng.uniform(0.0, self.config.jitter_ms))
        if self.config.packet_loss_rate > 0.0 and self._rng.random() < self.config.packet_loss_rate:
            prop_ms += max(15.0, float(self._latency_ms[src, dst] + self._latency_ms[dst, src]))

        # Per-node NIC egress serialization queue: concurrent sends from the same node queue
        # sequentially on the sender's NIC, while fiber propagation occurs in parallel in flight.
        nic_wait_sec = 0.0
        if self.config.bandwidth_mbps is not None and self.config.bandwidth_mbps > 0.0:
            mult = 1.0 if is_inter_group else max(1.0, float(self.config.intra_group_bw_multiplier))
            eff_bw = self.config.bandwidth_mbps * mult
            ser_sec = ((wire_bytes * 8.0) / (eff_bw * 1e6)) * self.config.delay_scale
            now = _time.monotonic()
            start_tx = max(now, self._nic_free_at_sec.get(src, 0.0))
            finish_tx = start_tx + ser_sec
            self._nic_free_at_sec[src] = finish_tx
            nic_wait_sec = max(0.0, finish_tx - now)

        total_sleep_sec = nic_wait_sec + max(0.0, prop_ms * self.config.delay_scale) / 1000.0
        if total_sleep_sec > 0.0:
            await asyncio.sleep(total_sleep_sec)

    def _record_hop(self, src: int, dst: int, wire_bytes: int, is_inter_group: bool) -> None:
        self.stats.total_wire_bytes += wire_bytes
        if is_inter_group:
            self.stats.inter_group_wan_bytes += wire_bytes
        else:
            self.stats.intra_group_bytes += wire_bytes
        self.stats.total_messages += 1
        self.stats.per_node_egress_bytes[src] = self.stats.per_node_egress_bytes.get(src, 0) + wire_bytes
        if self.stats.pair_message_counts is not None:
            self.stats.pair_message_counts[src, dst] += 1

    async def _send_single_hop(
        self,
        src: int,
        dst: int,
        header: Dict[str, object],
        framed_payload: bytes,
        is_inter_group: bool,
    ) -> Tuple[Dict[str, object], bytes]:
        if src in self._failed_nodes or dst in self._failed_nodes:
            raise ConnectionError(f"Link ({src} -> {dst}) unavailable due to node failure")

        host, port = self._endpoints[dst]
        timeout_sec = max(0.05, self.config.rpc_timeout_ms / 1000.0)

        async def _rpc() -> Tuple[Dict[str, object], bytes]:
            reader, writer = await asyncio.open_connection(host, port)
            try:
                sent_bytes = await _write_frame(writer, header, framed_payload)
                self._record_hop(src, dst, sent_bytes, is_inter_group=is_inter_group)
                await self._emulate_hop_delay(src, dst, sent_bytes, is_inter_group=is_inter_group)
                resp_hdr, resp_body = await _read_frame(reader)
                return resp_hdr, resp_body
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass

        return await asyncio.wait_for(_rpc(), timeout=timeout_sec)

    async def send_rpc(
        self,
        src: int,
        dst: int,
        header: Dict[str, object],
        raw_payload: bytes,
        relay_node: Optional[int] = None,
        is_inter_group: bool = True,
    ) -> bytes:
        """Send an RPC from `src` to `dst`, optionally via user-space TIV `relay_node` with failover."""
        if src == dst:
            handler = self._handlers.get(dst)
            if handler is None:
                return b""
            return await handler(header, raw_payload)

        framed = encode_payload(
            raw_payload,
            enable_zlib=self.config.enable_zlib_compression,
            level=self.config.zlib_level,
        )

        if relay_node is not None and relay_node >= 0 and relay_node != src and relay_node != dst:
            relay_hdr = dict(header)
            relay_hdr["wire_mode"] = "RELAY"
            relay_hdr["src"] = src
            relay_hdr["relay"] = relay_node
            relay_hdr["final_dst"] = dst
            relay_hdr["is_inter_group"] = is_inter_group
            try:
                resp_hdr, resp_framed = await self._send_single_hop(
                    src=src,
                    dst=relay_node,
                    header=relay_hdr,
                    framed_payload=framed,
                    is_inter_group=is_inter_group,
                )
                if resp_hdr.get("status") == "OK":
                    self.stats.relay_forwarded_messages += 1
                    return decode_payload(resp_framed)
                raise ConnectionError(f"Relay {relay_node} returned error: {resp_hdr}")
            except Exception:
                if not self.config.failover_to_direct:
                    raise
                # Automatic fallback to direct link (§5, p.14)
                self.stats.failover_direct_messages += 1

        direct_hdr = dict(header)
        direct_hdr["wire_mode"] = "DIRECT"
        direct_hdr["src"] = src
        direct_hdr["final_dst"] = dst
        resp_hdr, resp_framed = await self._send_single_hop(
            src=src,
            dst=dst,
            header=direct_hdr,
            framed_payload=framed,
            is_inter_group=is_inter_group,
        )
        if resp_hdr.get("status") != "OK":
            raise ConnectionError(f"Direct RPC ({src}->{dst}) failed: {resp_hdr}")
        return decode_payload(resp_framed)

    async def _handle_conn(
        self,
        local_node_id: int,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            header, framed_payload = await _read_frame(reader)
            if local_node_id in self._failed_nodes:
                await _write_frame(writer, {"status": "ERR_NODE_DOWN"}, b"")
                return

            wire_mode = header.get("wire_mode", "DIRECT")
            if wire_mode == "RELAY":
                final_dst = int(header["final_dst"])  # type: ignore[arg-type]
                is_inter = bool(header.get("is_inter_group", True))
                fwd_hdr = dict(header)
                fwd_hdr["wire_mode"] = "DIRECT"
                try:
                    resp_hdr, resp_framed = await self._send_single_hop(
                        src=local_node_id,
                        dst=final_dst,
                        header=fwd_hdr,
                        framed_payload=framed_payload,
                        is_inter_group=is_inter,
                    )
                    await _write_frame(writer, resp_hdr, resp_framed)
                except Exception as exc:
                    await _write_frame(writer, {"status": "ERR_RELAY_FWD", "detail": str(exc)}, b"")
                return

            if header.get("op") == "PING":
                await _write_frame(writer, {"status": "OK"}, encode_payload(b"PONG", False))
                return

            raw_body = decode_payload(framed_payload)
            handler = self._handlers.get(local_node_id)
            if handler is None:
                resp_raw = b""
            else:
                resp_raw = await handler(header, raw_body)
            resp_framed = encode_payload(
                resp_raw,
                enable_zlib=self.config.enable_zlib_compression,
                level=self.config.zlib_level,
            )
            await _write_frame(writer, {"status": "OK"}, resp_framed)
        except asyncio.IncompleteReadError:
            pass
        except Exception as exc:
            try:
                await _write_frame(writer, {"status": "ERR", "detail": str(exc)}, b"")
            except Exception:
                pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
