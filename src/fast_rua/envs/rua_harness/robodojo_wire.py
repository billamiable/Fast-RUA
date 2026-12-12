"""Framed msgpack for the authenticated SSH pipe used by the RoboDojo pilot."""
from __future__ import annotations

import struct

MAX_MESSAGE_SIZE = 32 * 1024 * 1024


def write_message(stream, message):
    import msgpack

    payload = msgpack.packb(message, use_bin_type=True)
    if len(payload) > MAX_MESSAGE_SIZE:
        raise ValueError("RoboDojo frame exceeds its size limit")
    stream.write(struct.pack("!I", len(payload)))
    stream.write(payload)
    stream.flush()


def read_message(stream):
    import msgpack
    import numpy as np

    size = stream.read(4)
    if len(size) != 4:
        raise EOFError("missing RoboDojo frame header")
    length, = struct.unpack("!I", size)
    if length > MAX_MESSAGE_SIZE:
        raise ValueError("RoboDojo frame exceeds its size limit")
    payload = stream.read(length)
    if len(payload) != length:
        raise EOFError("truncated RoboDojo frame")
    reply = msgpack.unpackb(payload, raw=False)
    if "observation" in reply:
        for view in reply["observation"]["vision"].values():
            view["color"] = np.frombuffer(view["color"], dtype=np.uint8).reshape(view.pop("shape"))
    return reply
