"""Integrated loudness after ITU-R BS.1770-4."""

import math

ABSOLUTE_GATE = -70.0
BLOCK_SECONDS = 0.4
OVERLAP = 0.75

SHELF_B = (1.53512485958697, -2.69169618940638, 1.19839281085285)
SHELF_A = (1.0, -1.69065929318241, 0.73248077421585)
HIGH_PASS_B = (1.0, -2.0, 1.0)
HIGH_PASS_A = (1.0, -1.99004745483398, 0.99007225036621)


def biquad(samples, b, a):
    out = []
    x1 = x2 = y1 = y2 = 0.0
    for x in samples:
        y = b[0] * x + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2
        x2, x1 = x1, x
        y2, y1 = y1, y
        out.append(y)
    return out


def k_weight(samples, rate):
    """Apply the K-weighting pre-filter (shelf, then high-pass)."""
    return biquad(biquad(samples, SHELF_B, SHELF_A), HIGH_PASS_B, HIGH_PASS_A)


def block_energies(samples, rate):
    """Mean square of each 400 ms block, blocks overlapping by 75 %."""
    block = int(BLOCK_SECONDS * rate)
    hop = int(block * (1.0 - OVERLAP))
    energies = []
    for start in range(0, len(samples) - block, hop):
        chunk = samples[start:start + block]
        energies.append(sum(x * x for x in chunk) / block)
    return energies


def to_loudness(mean_square):
    return -0.691 + 10.0 * math.log10(mean_square)


def integrated_loudness(channels, rate):
    """Gated loudness of a programme, in LUFS.

    `channels` is a list of equally long sample lists, one per channel.
    """
    mono = [sum(frame) / len(frame) for frame in zip(*channels)]
    weighted = k_weight(mono, rate)
    energies = block_energies(weighted, rate)
    loudness = [to_loudness(energy) for energy in energies]
    above = [(l, e) for l, e in zip(loudness, energies) if l > ABSOLUTE_GATE]
    relative_gate = sum(l for l, _ in above) / len(above) - 10.0
    kept = [e for l, e in above if l > relative_gate]
    return to_loudness(sum(kept) / len(kept))
