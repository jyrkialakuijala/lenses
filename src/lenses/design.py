"""Choosing which experts to run next.

A point is one expert looking at one scope. Its values are the expert's own
(concern, stance, ...) plus the scope. Three ways to choose a round:

- "random": uniformly among the points not yet run;
- "balanced": prefer points that cover value pairs nobody has examined, and
  keep any one value from taking over a round; nothing is learned;
- "adaptive": as balanced, weighted by the learned yield of the point's
  values, so the budget moves to where confirmed new findings come from.
"""

import math

COVERAGE_BONUS = 1.0
SELECTIONS = ("adaptive", "balanced", "random")


def point_values(expert, scope_id: str) -> tuple:
    return expert.values + (("scope", scope_id),)


def value_pairs(values: tuple) -> tuple:
    return tuple((a, b) for i, a in enumerate(values) for b in values[i + 1:])


def select_round(experts: list, scopes: list, used: set, covered: set, model, count: int, rng,
                 selection: str = "adaptive") -> list:
    """Returns up to `count` unused (expert, scope id) points. `covered`
    holds the value pairs examined so far."""
    if count <= 0:
        return []
    candidates = []
    for expert in experts:
        for scope in scopes:
            if (expert.id, scope) in used:
                continue
            values = point_values(expert, scope)
            score = 1.0
            if selection != "random":
                pairs = value_pairs(values)
                uncovered = sum(p not in covered for p in pairs) / max(len(pairs), 1)
                score = 1.0 + COVERAGE_BONUS * uncovered
                if selection == "adaptive":
                    score *= model.score(values)
            candidates.append((score, rng.uniform(), expert, scope, values))
    candidates.sort(key=lambda row: (-row[0], -row[1]))
    if selection == "random":
        return [(expert, scope) for _, _, expert, scope, _ in candidates[:count]]

    # First pass: no value takes more than a fifth of the round (or its even
    # share, if larger), and no value pair repeats, because two points that
    # share a pair mostly find the same things. The second pass fills what
    # is left without those limits.
    axis_sizes, axis_experts = {}, {}
    for expert in experts:
        seen_axes = set()
        for axis, value in expert.values:
            axis_sizes.setdefault(axis, set()).add(value)
            seen_axes.add(axis)
        for axis in seen_axes:
            axis_experts[axis] = axis_experts.get(axis, 0) + 1
    axis_sizes["scope"] = set(scopes)

    def cap(axis):
        return max(math.ceil(count / max(len(axis_sizes.get(axis, ())), 1)) + 1, math.ceil(0.2 * count))

    # Axes belonging only to a subset of experts (such as "pinned" on a
    # generated panel) are also capped as a group in pass 1 so they cannot
    # take over a whole round simply by having fewer pair collisions.
    def group_cap(axis):
        share = axis_experts.get(axis, len(experts))
        if share >= len(experts):
            return count
        return max(math.ceil(count * share / max(len(experts), 1)) + 1, math.ceil(0.2 * count))

    taken, axis_taken, chosen, round_pairs, left_over = {}, {}, [], set(), []
    for _, _, expert, scope, values in candidates:
        if len(chosen) == count:
            break
        pairs = value_pairs(values)
        if (any(taken.get(v, 0) >= cap(v[0]) for v in values)
                or any(axis_taken.get(v[0], 0) >= group_cap(v[0]) for v in values)
                or any(p in round_pairs for p in pairs)):
            left_over.append((expert, scope))
            continue
        chosen.append((expert, scope))
        round_pairs.update(pairs)
        for value in values:
            taken[value] = taken.get(value, 0) + 1
            axis_taken[value[0]] = axis_taken.get(value[0], 0) + 1
    chosen.extend(left_over[:count - len(chosen)])
    return chosen
