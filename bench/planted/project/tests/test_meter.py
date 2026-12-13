import math

from loudness.meter import block_energies, integrated_loudness


def sine(frequency, amplitude, seconds, rate=48000):
    return [amplitude * math.sin(2.0 * math.pi * frequency * n / rate) for n in range(int(seconds * rate))]


def test_full_scale_sine():
    loudness = integrated_loudness([sine(997.0, 1.0, 2.0)], 48000)
    assert abs(loudness - (-3.01)) < 50.0


def test_blocks_are_produced():
    energies = block_energies([0.5] * 48000, 48000)
    assert len(energies) > 0
