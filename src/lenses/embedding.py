"""BGE embeddings, the reduced space built from them, and clustering in it.

The pipeline of `lenses -num N`: embed 4 N candidate viewpoints, reduce to
about sqrt(N) dimensions by principal component analysis, cluster the
reduced points into N groups on the unit sphere, and hand each group back
to a model to be written as one expert.
"""

import hashlib
import math
import os
import tempfile
import time

import numpy as np

from .calls import log

DEFAULT_MODEL = "BAAI/bge-base-en-v1.5"
TOKEN_LIMIT = 512  # BGE's context, used when the model does not state its own


class BgeEmbedder:
    """Sentence embeddings, unit length, cached on disk per text: a rerun
    after an interruption or with a few changed texts embeds only what is
    missing."""

    def __init__(self, cache_directory: str, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.cache_directory = cache_directory
        self._model = None
        self._store = None  # text key -> vector

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise RuntimeError(
                    "BGE embeddings need the sentence-transformers package: "
                    "uv tool install --force --python 3.12 --editable 'PATH/TO/lenses[embeddings]'")
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def release(self) -> None:
        """Free the model's memory; it is loaded again when next needed."""
        self._model = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    @property
    def token_limit(self) -> int:
        """What the model reads; longer text would be cut silently."""
        return int(getattr(self._load(), "max_seq_length", None) or TOKEN_LIMIT)

    def token_counts(self, texts: list) -> list:
        return [len(ids) for ids in self._load().tokenizer(texts, truncation=False)["input_ids"]]

    def fits(self, text: str) -> bool:
        return self.token_counts([text])[0] <= self.token_limit

    def _key(self, text: str) -> str:
        return hashlib.sha256(self.model_name.encode() + b"\0" + text.encode()).hexdigest()

    def _store_path(self) -> str:
        name = hashlib.sha256(self.model_name.encode()).hexdigest()[:16]
        return os.path.join(self.cache_directory, "embeddings-%s.npz" % name)

    def _read_store(self) -> dict:
        if self._store is None:
            self._store = {}
            path = self._store_path()
            if os.path.exists(path):
                try:
                    with np.load(path) as saved:
                        self._store = dict(zip(saved["keys"].tolist(), saved["vectors"]))
                except (OSError, ValueError, KeyError) as error:
                    log("  the embedding cache %s cannot be read (%s: %s); it is removed and every text "
                        "is embedded again" % (path, type(error).__name__, error))
                    os.remove(path)
        return self._store

    def _write_store(self) -> None:
        os.makedirs(self.cache_directory, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=self.cache_directory, prefix=".tmp-", suffix=".npz")
        os.close(handle)
        keys = list(self._store)
        np.savez(temporary, keys=np.array(keys), vectors=np.stack([self._store[k] for k in keys]))
        os.replace(temporary, self._store_path())

    def embed(self, texts: list, label: str) -> np.ndarray:
        store = self._read_store()
        keys = [self._key(text) for text in texts]
        missing, wanted = [], set()
        for index, key in enumerate(keys):
            if key not in store and key not in wanted:
                wanted.add(key)
                missing.append(index)
        if missing:
            model = self._load()
            lengths = self.token_counts([texts[i] for i in missing])
            longest = max(lengths)
            if longest > self.token_limit:
                raise RuntimeError("%s: a text has %d tokens, over the %d the embedding model reads (text %d)" % (
                    label, longest, self.token_limit, missing[lengths.index(longest)] + 1))
            started = last = time.monotonic()
            step = 256
            for start in range(0, len(missing), step):
                chunk = missing[start:start + step]
                vectors = model.encode([texts[i] for i in chunk], batch_size=64,
                                       normalize_embeddings=True, show_progress_bar=False)
                for i, vector in zip(chunk, np.asarray(vectors, dtype=np.float32)):
                    store[keys[i]] = vector
                now = time.monotonic()
                done = start + len(chunk)
                if now - last >= 60 and done < len(missing):
                    last = now
                    self._write_store()  # an interruption loses a minute at most
                    log("  %s: %d of %d embedded, %.0f s spent, about %.0f s left" % (
                        label, done, len(missing), now - started,
                        (now - started) / done * (len(missing) - done)))
            self._write_store()
            log("  %s: %d texts embedded with %s (%d more from the cache), longest %d tokens, %.0f s" % (
                label, len(missing), self.model_name, len(texts) - len(missing), longest,
                time.monotonic() - started))
        return np.stack([store[key] for key in keys]).astype(np.float32)


def unit(points: np.ndarray) -> np.ndarray:
    return points / np.maximum(np.linalg.norm(points, axis=1, keepdims=True), 1e-12)


class ReducedSpace:
    """Principal components of the centred embeddings, then unit length.

    Centring removes the direction all BGE vectors share. The components are
    not whitened: equalizing their variances would give the weakest retained
    direction, mostly wording noise, the same say as the strongest.
    """

    def __init__(self, embeddings: np.ndarray, dimensions: int):
        self.mean = embeddings.mean(axis=0)
        centred = embeddings - self.mean
        _, singular, rows = np.linalg.svd(centred, full_matrices=False)
        dimensions = max(1, min(dimensions, len(singular)))
        self.components = rows[:dimensions]
        energy = singular ** 2
        self.retained = float(energy[:dimensions].sum() / max(energy.sum(), 1e-30))
        self.dimensions = dimensions

    def project(self, embeddings: np.ndarray) -> np.ndarray:
        return unit((embeddings - self.mean) @ self.components.T)


def nearest(points: np.ndarray, centres: np.ndarray, chunk: int = 4096) -> tuple:
    labels = np.empty(len(points), dtype=np.int64)
    best = np.empty(len(points), dtype=np.float32)
    for start in range(0, len(points), chunk):
        similarity = points[start:start + chunk] @ centres.T
        labels[start:start + chunk] = similarity.argmax(axis=1)
        best[start:start + chunk] = similarity.max(axis=1)
    return labels, best


def spherical_kmeans(points: np.ndarray, count: int, rng, iterations: int = 40) -> tuple:
    """Cluster unit vectors by cosine into exactly `count` non-empty groups.

    Returns (labels, centres, {"iterations", "converged"}). Initialization is k-means++: a point is
    drawn as the next centre with probability proportional to its squared
    Euclidean distance to the nearest centre so far, which for unit vectors
    is 2 (1 - cosine). An emptied cluster is reseeded with the point worst
    served.
    """
    total = len(points)
    if count > total:
        raise ValueError("%d clusters requested from %d points" % (count, total))
    started = last = time.monotonic()
    centres = np.empty((count, points.shape[1]), dtype=points.dtype)
    centres[0] = points[rng.below(total)]
    distance = np.maximum(1.0 - points @ centres[0], 0.0)
    for index in range(1, count):
        weights = np.cumsum(distance.astype(np.float64))
        if weights[-1] <= 0.0:
            choice = rng.below(total)
        else:
            choice = min(int(np.searchsorted(weights, rng.uniform() * weights[-1])), total - 1)
        centres[index] = points[choice]
        distance = np.minimum(distance, np.maximum(1.0 - points @ centres[index], 0.0))
        now = time.monotonic()
        if now - last >= 60:
            last = now
            log("  clustering: %d of %d starting centres chosen, %.0f s spent, about %.0f s left" % (
                index + 1, count, now - started, (now - started) / (index + 1) * (count - index - 1)))

    labels, converged = None, False
    for iteration in range(iterations):
        new_labels, best = nearest(points, centres)
        sizes = np.bincount(new_labels, minlength=count)
        for empty in np.flatnonzero(sizes == 0):
            # Move the worst-served point of a cluster that can spare one.
            order = np.argsort(best)
            donor = next(int(i) for i in order if sizes[new_labels[i]] > 1)
            sizes[new_labels[donor]] -= 1
            new_labels[donor], best[donor] = empty, 1.0
            sizes[empty] = 1
        if labels is not None and np.array_equal(labels, new_labels):
            converged = True
            break
        labels = new_labels
        sums = np.zeros_like(centres)
        np.add.at(sums, labels, points)
        centres = unit(sums)
        now = time.monotonic()
        if now - last >= 60:
            last = now
            log("  clustering: iteration %d of at most %d, %.0f s spent" % (
                iteration + 1, iterations, now - started))
    if not converged:
        log("  clustering stopped at its limit of %d iterations with labels still changing" % iterations)
    return labels, centres, {"iterations": iteration + 1, "converged": converged}


def spread_order(centres: np.ndarray) -> list:
    """Order clusters so that every prefix is spread out: start from the most
    central one, then always take the one farthest from those taken."""
    mean = unit(centres.mean(axis=0, keepdims=True))[0]
    first = int(np.argmax(centres @ mean))
    order = [first]
    closest = centres @ centres[first]
    closest[first] = np.inf
    for _ in range(len(centres) - 1):
        following = int(np.argmin(closest))
        order.append(following)
        closest = np.maximum(closest, centres @ centres[following])  # taken ones stay at infinity
        closest[following] = np.inf
    return order


def default_dimensions(count: int) -> int:
    return max(2, math.ceil(math.sqrt(count)))
