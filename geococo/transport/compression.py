"""Composable payload compression codec (zlib) for stacking with GeoCoCo (§6.5, Fig. 16)."""

from __future__ import annotations

import zlib

HEADER_RAW = b"\x00"
HEADER_ZLIB = b"\x01"


def encode_payload(raw_bytes: bytes, enable_zlib: bool = False, level: int = 6) -> bytes:
    """Encode wire payload with 1-byte framing tag and optional lossless zlib compression."""
    if not enable_zlib or len(raw_bytes) < 64:
        return HEADER_RAW + raw_bytes
    compressed = zlib.compress(raw_bytes, level=level)
    if len(compressed) + 1 < len(raw_bytes):
        return HEADER_ZLIB + compressed
    return HEADER_RAW + raw_bytes


def decode_payload(framed_bytes: bytes) -> bytes:
    """Decode wire payload framed by `encode_payload`."""
    if not framed_bytes:
        return b""
    tag = framed_bytes[:1]
    body = framed_bytes[1:]
    if tag == HEADER_ZLIB:
        return zlib.decompress(body)
    return body
