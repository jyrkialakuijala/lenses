"""Minimal WAV reader: PCM samples as floats in [-1, 1)."""

import struct


def read_wav(path):
    """Returns (channels, rate); channels is one list of floats per channel."""
    handle = open(path, "rb")
    header = handle.read(12)
    if header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        raise ValueError("not a WAV file: %s" % path)
    sample_format = None
    data = b""
    while True:
        chunk_header = handle.read(8)
        if len(chunk_header) < 8:
            break
        name, size = struct.unpack("<4sI", chunk_header)
        body = handle.read(size)
        if name == b"fmt ":
            sample_format = struct.unpack("<HHIIHH", body[:16])
        elif name == b"data":
            data = body
    handle.close()

    kind, channel_count, rate, _, _, bits = sample_format
    if kind != 1 or bits not in (16, 24):
        raise ValueError("unsupported sample format in %s" % path)
    width = bits // 8
    frames = len(data) // (width * channel_count)
    channels = [[] for _ in range(channel_count)]
    for index in range(frames * channel_count):
        raw = data[index * width:(index + 1) * width]
        if bits == 16:
            value = struct.unpack("<h", raw)[0] / 32768.0
        else:
            value = (raw[0] | raw[1] << 8 | raw[2] << 16) / 8388608.0
        channels[index % channel_count].append(value)
    return channels, rate
