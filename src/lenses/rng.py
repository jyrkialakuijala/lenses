"""xoshiro256** seeded through splitmix64; bit-exact port of src/rng.h.

All randomness in the project goes through this class, so a run is a pure
function of its seed and of the model responses.
"""

import hashlib
import math

_MASK = (1 << 64) - 1


def _rotl(x: int, k: int) -> int:
    return ((x << k) & _MASK) | (x >> (64 - k))


class Rng:
    def __init__(self, seed: int):
        state = seed & _MASK
        self.s = []
        for _ in range(4):
            state = (state + 0x9E3779B97F4A7C15) & _MASK
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
            self.s.append(z ^ (z >> 31))

    def next_u64(self) -> int:
        s = self.s
        result = (_rotl((s[1] * 5) & _MASK, 7) * 9) & _MASK
        t = (s[1] << 17) & _MASK
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = _rotl(s[3], 45)
        return result

    def uniform(self) -> float:
        """Uniform float in [0, 1) with 53 random bits."""
        return (self.next_u64() >> 11) * 2.0**-53

    def below(self, n: int) -> int:
        """Unbiased integer in [0, n), by rejection."""
        if n <= 0:
            raise ValueError("n must be positive")
        threshold = (1 << 64) % n
        while True:
            r = self.next_u64()
            if r >= threshold:
                return r % n

    def normal(self) -> float:
        """Standard normal deviate (Box-Muller, one of the pair)."""
        u = 1.0 - self.uniform()  # (0, 1]
        return math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * self.uniform())

    def choice(self, items):
        return items[self.below(len(items))]

    def shuffle(self, items: list) -> None:
        for i in range(len(items) - 1, 0, -1):
            j = self.below(i + 1)
            items[i], items[j] = items[j], items[i]

    def sample(self, items, count: int) -> list:
        pool = list(items)
        self.shuffle(pool)
        return pool[:count]

    def fork(self, label: str) -> "Rng":
        """Independent stream for a named purpose; does not advance this one."""
        digest = hashlib.sha256(("%d:%d:%s" % (self.s[0], self.s[1], label)).encode()).digest()
        return Rng(int.from_bytes(digest[:8], "little"))
