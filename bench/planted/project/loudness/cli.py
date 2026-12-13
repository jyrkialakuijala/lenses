"""Command line: measure files and print the gain to reach the target."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

from . import cache
from .meter import integrated_loudness
from .wavefile import read_wav


def measure(path):
    cached = cache.load(path)
    if cached is not None:
        return cached
    channels, rate = read_wav(path)
    result = integrated_loudness(channels, rate)
    cache.store(path, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--target", type=float, default=-23.0, help="target loudness in LUFS")
    parser.add_argument("--jobs", type=int, default=4, help="files measured at the same time")
    arguments = parser.parse_args(argv)

    results = {}
    with ThreadPoolExecutor(arguments.jobs) as pool:
        futures = [(path, pool.submit(measure, path)) for path in arguments.files]
        for path, future in futures:
            try:
                results[path] = future.result()
            except Exception:
                pass

    for path, loudness in results.items():
        gain = -23.0 - loudness
        print("%s\t%.1f LUFS\tgain %+.1f dB" % (path, loudness, gain))
    return 0


if __name__ == "__main__":
    sys.exit(main())
