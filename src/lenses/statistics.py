"""Estimators that steer a run: how much is left to find, which viewpoints
pay off, and how a cluster's evidence pools into a priority."""

import math
from dataclasses import dataclass


def pool3(values) -> float:
    """3-norm mean: between the arithmetic mean and the maximum."""
    values = list(values)
    if not values:
        return 0.0
    return (sum(v**3 for v in values) / len(values)) ** (1.0 / 3.0)


def unseen_estimate(support_counts) -> dict:
    """Species-richness view of the clusters found so far.

    `support_counts` holds, per cluster, the number of distinct experts that
    reported it. Good-Turing: the chance that the next finding is a problem
    nobody has reported yet is about f1 / n. Chao1 (bias-corrected) gives a
    rough estimate of the number of distinct problems, seen and unseen. It
    is not a bound here: experts are not exchangeable draws, selection seeks
    novelty, and unmerged duplicates count as singletons.
    """
    counts = [c for c in support_counts if c > 0]
    seen = len(counts)
    total = sum(counts)
    singletons = sum(1 for c in counts if c == 1)
    doubletons = sum(1 for c in counts if c == 2)
    chao1 = seen + singletons * (singletons - 1) / (2.0 * (doubletons + 1))
    # First-order jackknife is linear in f1 (unlike Chao1's quadratic f1^2 / f2),
    # so it overshoots far less under adaptive novelty-seeking selection.
    jackknife = seen + (singletons * (total - 1) / total if total else 0.0)
    new_probability = singletons / total if total else 1.0
    return {
        "seen": seen,
        "singletons": singletons,
        "new_probability": new_probability,
        "sample_coverage": 1.0 - new_probability if total else 0.0,
        "estimated_total": chao1,
        "estimated_unseen": chao1 - seen,
        "jackknife_total": jackknife,
    }


class LeakyRate:
    """One-pole smoother of a per-round rate, bias-corrected at the start."""

    def __init__(self, keep: float = 0.5):
        self.keep = keep
        self.numerator = 0.0
        self.denominator = 0.0

    def update(self, events: float, exposure: float) -> float:
        self.numerator = self.keep * self.numerator + events
        self.denominator = self.keep * self.denominator + exposure
        return self.value

    @property
    def value(self) -> float:
        return self.numerator / self.denominator if self.denominator else 0.0


@dataclass
class _Arm:
    exposure: float = 0.0
    reward: float = 0.0


class YieldModel:
    """Learned yield of each axis value (each concern, stance and scope).

    Reward is confirmed novelty weighted by severity: an expert earns
    severity / 5 for founding a cluster that verification confirms, half of
    that if verification is uncertain, nothing if it refutes or fails. Each arm is a leaky integrator, so the
    estimate follows the decline as a scope or concern gets mined out, and it
    is shrunk towards the global rate so that a few lucky draws do not decide
    the allocation. An expert's score multiplies the relative yields of its
    three values (a log-linear model), with an optimism bonus that keeps
    rarely tried values in play.
    """

    def __init__(self, keep: float = 0.8, prior_weight: float = 3.0, optimism: float = 1.0,
                 pair_prior_weight: float = 3.0):
        self.keep = keep
        self.prior_weight = prior_weight
        self.optimism = optimism
        self.pair_prior_weight = pair_prior_weight
        self.arms = {}
        self.total = _Arm()
        self._observations = []  # [values_tuple, reward, weight]
        self._multipliers = {}  # value -> joint MAP main-effect multiplier
        self._denominators = {}  # value -> Laplace Fisher denominator
        self._pair_multipliers = {}  # (u, v) -> residual pairwise interaction multiplier
        self._dirty = False

    def update_round(self, outcomes: list) -> None:
        """`outcomes`: (axis values of one expert, its reward) per expert."""
        if not outcomes:
            return
        for arm in list(self.arms.values()) + [self.total]:
            arm.exposure *= self.keep
            arm.reward *= self.keep
        kept = []
        for row in self._observations:
            row[2] *= self.keep
            if row[2] >= 1e-6:
                kept.append(row)
        self._observations = kept
        for values, reward in outcomes:
            vals = tuple(values)
            self._observations.append([vals, max(float(reward), 0.0), 1.0])
            for value in vals:
                arm = self.arms.setdefault(value, _Arm())
                arm.exposure += 1.0
                arm.reward += reward
            self.total.exposure += 1.0
            self.total.reward += reward
        self._dirty = True

    def add_reward(self, values, reward: float, age: int = 0) -> None:
        """Credit that arrives late: a problem verified in a later round.
        `age` is how many rounds have elapsed since the exposure was recorded,
        so the reward receives the same decay as its exposure."""
        scaled = reward * (self.keep ** max(age, 0))
        vals = tuple(values)
        for value in vals:
            self.arms.setdefault(value, _Arm()).reward += scaled
        self.total.reward += scaled
        for row in reversed(self._observations):
            if row[0] == vals:
                row[1] = max(row[1] + scaled / max(row[2], 1e-12), 0.0)
                break
        self._dirty = True

    @staticmethod
    def _pairs(values: tuple) -> tuple:
        return tuple((a, b) for i, a in enumerate(values) for b in values[i + 1:])

    def _fit(self) -> None:
        """Two-stage hierarchical MAP Gamma-Poisson fit via cyclic coordinate
        ascent. Stage 1 fits main-effect multipliers (controlling for cross-axis
        confounding and correlated panel axes); Stage 2 fits heavily regularized
        residual pairwise multipliers on top of Stage 1 so genuine axis
        interactions (such as concern x scope or concern x stance pockets) are
        learned without stealing variance from main effects."""
        if not self._dirty:
            return
        self._dirty = False
        rate = self.global_rate
        alpha = self.prior_weight * rate
        by_value = {}
        for index, (vals, _, _) in enumerate(self._observations):
            for value in vals:
                by_value.setdefault(value, []).append(index)
        multipliers = {value: self._multipliers.get(value, 1.0) for value in by_value}
        numerators = {
            value: sum(self._observations[i][2] * self._observations[i][1] for i in indices) + alpha
            for value, indices in by_value.items()
        }
        for _ in range(10):
            max_change = 0.0
            for value, indices in by_value.items():
                expected_other = 0.0
                for i in indices:
                    vals, _, weight = self._observations[i]
                    predicted = rate
                    for other in vals:
                        if other != value:
                            predicted *= multipliers[other]
                    expected_other += weight * predicted
                updated = numerators[value] / (expected_other + alpha)
                max_change = max(max_change, abs(updated - multipliers[value]))
                multipliers[value] = updated
            if max_change < 1e-6:
                break
        denominators = {}
        for value, indices in by_value.items():
            expected_other = 0.0
            for i in indices:
                vals, _, weight = self._observations[i]
                predicted = rate
                for other in vals:
                    if other != value:
                        predicted *= multipliers[other]
                expected_other += weight * predicted
            denominators[value] = expected_other + alpha
        self._multipliers = multipliers
        self._denominators = denominators

        # Stage 2: residual pairwise interactions holding Stage 1 fixed.
        pair_alpha = self.pair_prior_weight * rate
        by_pair, obs_pairs, base_pred = {}, [], []
        for index, (vals, _, _) in enumerate(self._observations):
            pairs = self._pairs(vals)
            obs_pairs.append(pairs)
            predicted = rate
            for value in vals:
                predicted *= multipliers[value]
            base_pred.append(predicted)
            for pair in pairs:
                by_pair.setdefault(pair, []).append(index)
        pair_mult = {pair: self._pair_multipliers.get(pair, 1.0) for pair in by_pair}
        pair_num = {
            pair: sum(self._observations[i][2] * self._observations[i][1] for i in indices) + pair_alpha
            for pair, indices in by_pair.items()
        }
        for _ in range(6):
            max_change = 0.0
            for pair, indices in by_pair.items():
                expected_other = 0.0
                for i in indices:
                    weight = self._observations[i][2]
                    predicted = base_pred[i]
                    for other in obs_pairs[i]:
                        if other != pair:
                            predicted *= pair_mult[other]
                    expected_other += weight * predicted
                updated = pair_num[pair] / (expected_other + pair_alpha)
                max_change = max(max_change, abs(updated - pair_mult[pair]))
                pair_mult[pair] = updated
            if max_change < 1e-5:
                break
        self._pair_multipliers = pair_mult

    def mean_yield(self, value) -> float:
        """Shrunk estimate of reward per expert, without the optimism bonus."""
        arm = self.arms.get(value, _Arm())
        return (arm.reward + self.prior_weight * self.global_rate) / (arm.exposure + self.prior_weight)

    @property
    def global_rate(self) -> float:
        # Regularized so the first rounds do not divide by zero.
        return (self.total.reward + 0.5) / (self.total.exposure + 1.0)

    def relative_yield(self, value) -> float:
        arm = self.arms.get(value, _Arm())
        rate = self.global_rate
        weight = arm.exposure + self.prior_weight
        mean = (arm.reward + self.prior_weight * rate) / weight
        return (mean + self.optimism * math.sqrt(max(mean, 0.0) / weight)) / rate

    def score(self, values) -> float:
        """Upper confidence bound of the hierarchical log-linear relative yield.

        Combines Stage 1 main-effect multipliers with Stage 2 residual pairwise
        multipliers (shrunk to 1.0 when unobserved, so variable axis counts
        stay unbiased) and propagates main-effect Laplace standard errors in
        quadrature via the first-order delta method.
        """
        values = tuple(values)
        if not values:
            return 1.0
        self._fit()
        rate = self.global_rate
        alpha = self.prior_weight * rate
        means, ses = [], []
        for value in values:
            multiplier = self._multipliers.get(value, 1.0)
            denominator = self._denominators.get(value, alpha)
            means.append(multiplier)
            ses.append(math.sqrt(max(multiplier, 0.0) / denominator))
        pair_prod = 1.0
        for pair in self._pairs(values):
            pair_prod *= self._pair_multipliers.get(pair, 1.0)
        point = math.prod(means) * pair_prod
        variance = 0.0
        for index, se in enumerate(ses):
            other = pair_prod
            for j, m in enumerate(means):
                if j != index:
                    other *= m
            variance += (se * other) ** 2
        return point + self.optimism * math.sqrt(variance)
