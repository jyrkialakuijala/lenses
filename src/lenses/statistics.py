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
    return {
        "seen": seen,
        "singletons": singletons,
        "new_probability": singletons / total if total else 1.0,
        "estimated_total": chao1,
        "estimated_unseen": chao1 - seen,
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

    def __init__(self, keep: float = 0.8, prior_weight: float = 3.0, optimism: float = 1.0):
        self.keep = keep
        self.prior_weight = prior_weight
        self.optimism = optimism
        self.arms = {}
        self.total = _Arm()

    def update_round(self, outcomes: list) -> None:
        """`outcomes`: (axis values of one expert, its reward) per expert."""
        if not outcomes:
            return
        for arm in list(self.arms.values()) + [self.total]:
            arm.exposure *= self.keep
            arm.reward *= self.keep
        for values, reward in outcomes:
            for value in values:
                arm = self.arms.setdefault(value, _Arm())
                arm.exposure += 1.0
                arm.reward += reward
            self.total.exposure += 1.0
            self.total.reward += reward

    def add_reward(self, values, reward: float, age: int = 0) -> None:
        """Credit that arrives late: a problem verified in a later round.
        `age` is how many rounds have elapsed since the exposure was recorded,
        so the reward receives the same decay as its exposure."""
        scaled = reward * (self.keep ** max(age, 0))
        for value in values:
            self.arms.setdefault(value, _Arm()).reward += scaled
        self.total.reward += scaled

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
        """Upper confidence bound of the log-linear relative yield product.

        Combines per-axis relative means multiplicatively and propagates their
        standard errors in quadrature (first-order delta method), avoiding the
        exponential (1 + bonus)^K blow-up of multiplying per-axis UCBs across
        experts that have different numbers of axes (such as pinned vs
        clustered panel experts).
        """
        values = tuple(values)
        if not values:
            return 1.0
        rate = self.global_rate
        means, ses = [], []
        for value in values:
            arm = self.arms.get(value, _Arm())
            weight = arm.exposure + self.prior_weight
            mean = (arm.reward + self.prior_weight * rate) / weight
            means.append(mean / rate)
            ses.append(math.sqrt(max(mean, 0.0) / weight) / rate)
        point = math.prod(means)
        variance = 0.0
        for index, se in enumerate(ses):
            other = 1.0
            for j, m in enumerate(means):
                if j != index:
                    other *= m
            variance += (se * other) ** 2
        return point + self.optimism * math.sqrt(variance)
