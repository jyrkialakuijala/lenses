"""Accuracy of the meter against reference loudness values.

A 997 Hz sine of amplitude a has a loudness of -3.01 + 20 log10(a) LUFS.
"""

import math
import random

from loudness.meter import integrated_loudness

RATE = 48000


def test_signal(amplitude, seconds):
    return [amplitude * math.sin(2.0 * math.pi * 997.0 * n / RATE) + 0.001 * (random.random() - 0.5)
            for n in range(int(seconds * RATE))]


def main():
    errors = []
    for amplitude in (1.0, 0.5, 0.25, 0.1):
        expected = -3.01 + 20.0 * math.log10(amplitude)
        measured = integrated_loudness([test_signal(amplitude, 3.0)], RATE)
        errors.append(expected - measured)
    offset = sum(errors) / len(errors)
    corrected = [error - offset for error in errors]
    print("calibration offset %.2f dB" % offset)
    print("largest error after calibration %.3f LU" % max(abs(error) for error in corrected))


if __name__ == "__main__":
    main()
