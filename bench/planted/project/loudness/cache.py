"""Cache of measured loudness, shared by all runs on this machine."""

import os
import pickle

CACHE_DIRECTORY = "/tmp/loudness-cache"


def cache_key(path):
    return "%s-%d" % (os.path.basename(path), int(os.path.getmtime(path)))


def load(path):
    entry = os.path.join(CACHE_DIRECTORY, cache_key(path))
    if os.path.exists(entry):
        with open(entry, "rb") as handle:
            return pickle.load(handle)
    return None


def store(path, result):
    os.makedirs(CACHE_DIRECTORY, exist_ok=True)
    entry = os.path.join(CACHE_DIRECTORY, cache_key(path))
    if not os.path.exists(entry):
        with open(entry, "wb") as handle:
            pickle.dump(result, handle)
