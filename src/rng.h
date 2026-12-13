/* Random number generation for the whole project: xoshiro256** (Blackman &
 * Vigna, 2018) seeded through splitmix64. This header is the reference; the
 * Python port in src/lenses/rng.py is tested bit-exact against it.
 *
 * The two generators are public-domain algorithms (CC0, prng.di.unimi.it);
 * this file is part of lenses and under its Apache-2.0 licence.
 * SPDX-License-Identifier: Apache-2.0 */
#ifndef LENSES_RNG_H_
#define LENSES_RNG_H_

#include <stdint.h>

typedef struct { uint64_t s[4]; } Rng;

static inline uint64_t rng_splitmix64(uint64_t *state) {
  uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
  z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
  z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
  return z ^ (z >> 31);
}

static inline void rng_seed(Rng *rng, uint64_t seed) {
  for (int i = 0; i < 4; ++i) rng->s[i] = rng_splitmix64(&seed);
}

static inline uint64_t rng_rotl(uint64_t x, int k) {
  return (x << k) | (x >> (64 - k));
}

static inline uint64_t rng_next_u64(Rng *rng) {
  uint64_t *s = rng->s;
  const uint64_t result = rng_rotl(s[1] * 5, 7) * 9;
  const uint64_t t = s[1] << 17;
  s[2] ^= s[0];
  s[3] ^= s[1];
  s[1] ^= s[2];
  s[0] ^= s[3];
  s[2] ^= t;
  s[3] = rng_rotl(s[3], 45);
  return result;
}

/* Uniform double in [0, 1) with 53 random bits. */
static inline double rng_uniform(Rng *rng) {
  return (double)(rng_next_u64(rng) >> 11) * 0x1.0p-53;
}

/* Unbiased integer in [0, n), n > 0, by rejection. */
static inline uint64_t rng_below(Rng *rng, uint64_t n) {
  const uint64_t threshold = (0 - n) % n; /* 2^64 mod n */
  for (;;) {
    const uint64_t r = rng_next_u64(rng);
    if (r >= threshold) return r % n;
  }
}

#endif /* LENSES_RNG_H_ */
