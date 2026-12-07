#!/usr/bin/env python3
"""Run the two-firm H-1B experiment and generate the report's LaTeX tables."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import platform
import sys
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum
from functools import lru_cache
from itertools import combinations, islice, product
from math import comb, isclose, isfinite, prod
from numbers import Integral
from pathlib import Path
from typing import Dict, Iterable, Iterator, Sequence, Tuple

import numpy as np
import yaml


# Default scenario inputs for copies of this script outside the report folder.
DEFAULT_CONFIG_YAML = """\
# Normalized illustrations with no empirical calibration.
economy:
  resources: [1.25, 1.25]
  values: {FB: 2.10, FM: 2.10, FU: 2.10}
  wages: {FB: 1.05, FM: 1.05, FU: 1.05}
  outside_wages: {FB: 0.80, FM: 0.80, FU: 0.80}
  hiring_costs: {FB: 0.12, FM: 0.12, FU: 0.12}
  recruiting_cost: 0.10
  sponsorship_cost: 0.12
  recruiting_curvature: 0.30
  onboarding_curvature: 0.45

shared_supply: {FB: 2, FM: 2, FU: 2}
quotas: {unreserved: 3, reserved: 1}
policies: [ef, ru, oa, ur]

scenarios:
  private_certain:
    label: Private access, certain authorization
    market: private_certain
  private_quota:
    label: Private access with visa quotas
    market: private_quota
    # Each firm's candidates are distinct and can accommodate its
    # certainty demand under the baseline costs.
    private_supply:
      - {FB: 2, FM: 2, FU: 2}
      - {FB: 2, FM: 2, FU: 2}
  joint_caps:
    label: Shared access with finite worker and visa supplies
  type_values:
    label: Different worker values by type
    economy:
      values: {FB: 1.78, FM: 2.10, FU: 2.45}
  firm_resources:
    label: Different firm resources with the same sum
    economy:
      resources: [0.80, 1.70]
  curvature_ratio:
    label: Lower recruiting share of pair costs
    economy:
      recruiting_curvature: 0.10
      onboarding_curvature: 0.65
  linear_cost_ratio:
    label: Higher recruiting share of linear costs
    economy:
      recruiting_cost: 0.18
      hiring_costs: {FB: 0.04, FM: 0.04, FU: 0.04}
  reserve_scarcity:
    label: Fewer reserve-eligible candidates
    shared_supply: {FB: 2, FM: 2, FU: 1}
  higher_fee:
    label: Higher sponsorship fee per offer
    economy:
      sponsorship_cost: 0.35

solver:
  maximum_support_pairs: 50000
  maximum_active_systems: 250000
  maximum_vertex_systems: 100000
  tolerance: 1.0e-10
"""


# Visa allocation and worker matching


TYPES = ("FB", "FM", "FU")


class Policy(str, Enum):
    """Supported government allocation mechanisms."""

    OVER_AND_ABOVE = "oa"
    EXEMPTIONS_FIRST = "ef"
    RESERVED_INITIATED = "ru"
    UNRESERVED_INITIATED = "ur"


def canonical_expected_policy(policy: Policy) -> Policy:
    """OA and UR share an allocation distribution under uniform priorities."""
    if policy is Policy.UNRESERVED_INITIATED:
        return Policy.OVER_AND_ABOVE
    return policy


def _add_shifted(
    target: Dict[Tuple[int, int], float],
    source: Iterable[Tuple[Tuple[int, int], float]],
    probability: float,
    shift_general: int,
    shift_reserved: int,
) -> None:
    for (selected_general, selected_reserved), value in source:
        key = (
            selected_general + shift_general,
            selected_reserved + shift_reserved,
        )
        target[key] = target.get(key, 0.0) + probability * value


@lru_cache(maxsize=None)
def _ef_distribution(
    general: int,
    reserved: int,
    q_unreserved: int,
    q_reserved: int,
) -> Tuple[Tuple[Tuple[int, int], float], ...]:
    """Exact selected-count distribution for Exemptions-First."""

    if general + reserved == 0 or (q_unreserved == 0 and q_reserved == 0):
        return (((0, 0), 1.0),)

    total = general + reserved
    result: Dict[Tuple[int, int], float] = {}

    if general:
        probability = general / total
        if q_unreserved:
            continuation = _ef_distribution(
                general - 1, reserved, q_unreserved - 1, q_reserved
            )
            _add_shifted(result, continuation, probability, 1, 0)
        else:
            continuation = _ef_distribution(
                general - 1, reserved, q_unreserved, q_reserved
            )
            _add_shifted(result, continuation, probability, 0, 0)

    if reserved:
        probability = reserved / total
        if q_reserved:
            continuation = _ef_distribution(
                general, reserved - 1, q_unreserved, q_reserved - 1
            )
            _add_shifted(result, continuation, probability, 0, 1)
        elif q_unreserved:
            continuation = _ef_distribution(
                general, reserved - 1, q_unreserved - 1, q_reserved
            )
            _add_shifted(result, continuation, probability, 0, 1)
        else:
            continuation = _ef_distribution(
                general, reserved - 1, q_unreserved, q_reserved
            )
            _add_shifted(result, continuation, probability, 0, 0)

    return tuple(sorted(result.items()))


def _hypergeometric_probability(
    successes: int, failures: int, draws: int, selected_successes: int
) -> float:
    if draws < 0 or draws > successes + failures:
        return 0.0
    selected_failures = draws - selected_successes
    if not 0 <= selected_successes <= successes:
        return 0.0
    if not 0 <= selected_failures <= failures:
        return 0.0
    return (
        comb(successes, selected_successes)
        * comb(failures, selected_failures)
        / comb(successes + failures, draws)
    )


@lru_cache(maxsize=None)
def _allocation_distribution_tuple(
    policy: Policy,
    general: int,
    reserved: int,
    q_unreserved: int,
    q_reserved: int,
) -> Tuple[Tuple[Tuple[int, int], float], ...]:
    if min(general, reserved, q_unreserved, q_reserved) < 0:
        raise ValueError("applicant counts and quotas must be nonnegative")
    policy = canonical_expected_policy(policy)
    if policy is Policy.EXEMPTIONS_FIRST:
        return _ef_distribution(general, reserved, q_unreserved, q_reserved)

    result: Dict[Tuple[int, int], float] = {}
    if policy is Policy.OVER_AND_ABOVE:
        unreserved_draws = min(q_unreserved, general + reserved)
        for reserved_unreserved in range(unreserved_draws + 1):
            probability = _hypergeometric_probability(
                reserved, general, unreserved_draws, reserved_unreserved
            )
            if probability == 0.0:
                continue
            selected_general = unreserved_draws - reserved_unreserved
            selected_reserved = reserved_unreserved + min(
                q_reserved, reserved - reserved_unreserved
            )
            key = (selected_general, selected_reserved)
            result[key] = result.get(key, 0.0) + probability
    elif policy is Policy.RESERVED_INITIATED:
        selected_reserved_first = min(q_reserved, reserved)
        remaining_reserved = reserved - selected_reserved_first
        unreserved_draws = min(
            q_unreserved, general + remaining_reserved
        )
        for reserved_unreserved in range(unreserved_draws + 1):
            probability = _hypergeometric_probability(
                remaining_reserved,
                general,
                unreserved_draws,
                reserved_unreserved,
            )
            if probability == 0.0:
                continue
            selected_general = unreserved_draws - reserved_unreserved
            selected_reserved = selected_reserved_first + reserved_unreserved
            key = (selected_general, selected_reserved)
            result[key] = result.get(key, 0.0) + probability
    else:
        raise ValueError("unsupported analytical policy: {}".format(policy))

    total_probability = sum(result.values())
    if total_probability <= 0.0:
        return (((0, 0), 1.0),)
    normalized = {key: value / total_probability for key, value in result.items()}
    return tuple(sorted(normalized.items()))


@dataclass(frozen=True)
class AllocationCountMoments:
    """First and second factorial moments of category-level selections."""

    mean_general: float
    mean_reserved: float
    factorial_general: float
    factorial_reserved: float
    cross_general_reserved: float


@lru_cache(maxsize=None)
def allocation_count_moments(
    policy: Policy,
    general: int,
    reserved: int,
    q_unreserved: int,
    q_reserved: int,
) -> AllocationCountMoments:
    distribution = _allocation_distribution_tuple(
        policy, general, reserved, q_unreserved, q_reserved
    )
    mean_general = sum(g * probability for (g, _), probability in distribution)
    mean_reserved = sum(r * probability for (_, r), probability in distribution)
    factorial_general = sum(
        g * (g - 1) * probability for (g, _), probability in distribution
    )
    factorial_reserved = sum(
        r * (r - 1) * probability for (_, r), probability in distribution
    )
    cross = sum(g * r * probability for (g, r), probability in distribution)
    return AllocationCountMoments(
        mean_general=mean_general,
        mean_reserved=mean_reserved,
        factorial_general=factorial_general,
        factorial_reserved=factorial_reserved,
        cross_general_reserved=cross,
    )


def _hypergeometric_split(
    first: int, second: int, draws: int
) -> Iterable[Tuple[int, float]]:
    """Split a uniform sample between two groups of known size."""
    for selected_first in range(max(0, draws - second), min(first, draws) + 1):
        yield selected_first, _hypergeometric_probability(
            first, second, draws, selected_first
        )


@lru_cache(maxsize=4096)
def _two_firm_offer_states(
    population: int, first: int, second: int
) -> Tuple[Tuple[Tuple[int, int], float], ...]:
    """Joint law of union size and number preassigned to the first firm."""
    states: Dict[Tuple[int, int], float] = {}
    for overlap, overlap_probability in _hypergeometric_split(
        first, population - first, second
    ):
        for first_shared in range(overlap + 1):
            state = (first + second - overlap, first - overlap + first_shared)
            states[state] = overlap_probability * (comb(overlap, first_shared) / 2**overlap)
    return tuple(states.items())


def two_firm_shared_hiring_distribution(
    quotas: tuple[int, int],
    policy: Policy,
    supplies: tuple[int, int, int],
    first_strategy: tuple[int, int, int],
    second_strategy: tuple[int, int, int],
) -> dict[tuple[tuple[int, int, int], tuple[int, int, int]], float]:
    """Return the joint hire law in FB, FM, FU order for fixed offer counts.

    Each firm draws an independent uniform set of recipients within type.
    Each eligible worker then chooses uniformly and independently among sponsors.
    """
    if len(quotas) != 2 or any(not isinstance(count, Integral) or count < 0 for count in quotas):
        raise ValueError("visa quotas must be two nonnegative integers")
    for counts in (supplies, first_strategy, second_strategy):
        if len(counts) != len(TYPES) or any(
            not isinstance(count, Integral) or count < 0 for count in counts
        ):
            raise ValueError("supplies and offers must be nonnegative integers in FB, FM, FU order")

    states_by_group = []
    for group, population, first, second in zip(TYPES, supplies, first_strategy, second_strategy):
        if max(first, second) > population:
            raise ValueError(f"offers exceed shared supply for {group}")
        states_by_group.append(_two_firm_offer_states(int(population), int(first), int(second)))

    q_unreserved, q_reserved = map(int, quotas)
    distribution: dict[tuple[tuple[int, int, int], tuple[int, int, int]], float] = {}
    for combined_state in product(*states_by_group):
        states, probabilities = zip(*combined_state)
        fb, fm, fu = (state[0] for state in states)
        selected = _allocation_distribution_tuple(
            canonical_expected_policy(policy), fb + fm, fu, q_unreserved, q_reserved,
        )
        offer_probability = prod(probabilities)
        for (general, reserved), lottery_probability in selected:
            for selected_fb, split_probability in _hypergeometric_split(fb, fm, general):
                total_hires = (selected_fb, general - selected_fb, reserved)
                hires_by_group = (
                    _hypergeometric_split(first_count, union - first_count, hires)
                    for (union, first_count), hires in zip(states, total_hires)
                )
                for first_state in product(*hires_by_group):
                    first_hires, assignment_probabilities = zip(*first_state)
                    second_hires = tuple(
                        total - first for total, first in zip(total_hires, first_hires)
                    )
                    probability = (
                        offer_probability * lottery_probability * split_probability
                        * prod(assignment_probabilities)
                    )
                    state = (first_hires, second_hires)
                    distribution[state] = distribution.get(state, 0.0) + probability
    return distribution


# Hiring costs and firm payoffs


Offer = tuple[int, int, int]


@dataclass(frozen=True)
class PitchEconomy:
    """Monetary inputs ordered by FB, FM, FU and, where relevant, by firm."""

    resources: Sequence[float]
    values: Sequence[Sequence[float]]
    wages: Sequence[float]
    outside_wages: Sequence[float]
    hiring_costs: Sequence[float]
    recruiting_cost: float
    sponsorship_cost: float
    recruiting_curvature: float
    onboarding_curvature: float

    def __post_init__(self) -> None:
        shapes = {
            "resources": (2,),
            "values": (2, 3),
            "wages": (3,),
            "outside_wages": (3,),
            "hiring_costs": (3,),
        }
        for name, shape in shapes.items():
            values = np.asarray(getattr(self, name), dtype=float)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"{name} must be finite and have shape {shape}")
            immutable = tuple(map(tuple, values)) if values.ndim == 2 else tuple(values)
            object.__setattr__(self, name, immutable)

        if min(self.resources) <= 0:
            raise ValueError("firm resources must be positive")
        if min(self.outside_wages) < 0 or any(
            wage < outside for wage, outside in zip(self.wages, self.outside_wages)
        ):
            raise ValueError("wages must meet nonnegative outside earnings")
        costs = (
            self.recruiting_cost, self.sponsorship_cost, *self.hiring_costs,
            self.recruiting_curvature, self.onboarding_curvature,
        )
        if any(not isfinite(cost) or cost < 0 for cost in costs):
            raise ValueError("costs and curvature must be finite and nonnegative")


@dataclass(frozen=True)
class PitchOutcome:
    """Expected quantities and monetary outcomes for a single profile or mixture."""

    offers: np.ndarray
    hires: np.ndarray
    firm_profit_by_type: np.ndarray
    firm_profit: np.ndarray
    worker_earnings: np.ndarray
    worker_surplus: np.ndarray
    firm_value: np.ndarray
    firm_value_after_onboarding: np.ndarray


@dataclass(frozen=True)
class PitchGame:
    """A complete two-firm game over the configured feasible offer counts.

    ``expected_hire_pairs`` counts same-type pairs. ``expected_hire_pair_shares``
    allocates half of a cross-type pair to each type for profit accounting.
    ``expected_total_hire_pairs`` counts every pair at the firm.
    """

    economy: PitchEconomy
    actions: tuple[tuple[Offer, ...], tuple[Offer, ...]]
    expected_hires: np.ndarray
    expected_hire_pairs: np.ndarray
    expected_hire_pair_shares: np.ndarray
    expected_total_hire_pairs: np.ndarray
    payoff_by_type: np.ndarray
    payoffs: np.ndarray

    def pure_equilibria(self, tolerance: float = 1e-10) -> tuple[tuple[int, int], ...]:
        """Return action indices of all mutual full-bundle best responses."""
        if not isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        first, second = self.payoffs[:, :, 0], self.payoffs[:, :, 1]
        first_best = first >= first.max(axis=0, keepdims=True) - tolerance
        second_best = second >= second.max(axis=1, keepdims=True) - tolerance
        return tuple(map(tuple, np.argwhere(first_best & second_best).tolist()))

    def mixed_regions(
        self, *, maximum_support_pairs: int = 100_000, tolerance: float = 1e-10,
        maximum_active_systems: int = 250_000,
    ) -> tuple[MixedSupportRegion, ...]:
        """Read all support regions, subject to the solver's enumeration budgets."""
        return two_firm_mixed_equilibrium_regions(
            self.payoffs,
            maximum_support_pairs=maximum_support_pairs,
            tolerance=tolerance,
            maximum_active_systems=maximum_active_systems,
        )

    def profile_outcome(self, first: int, second: int) -> PitchOutcome:
        offers = np.asarray((self.actions[0][first], self.actions[1][second]), dtype=float)
        return _outcome(
            self.economy, offers, self.expected_hires[first, second],
            self.expected_total_hire_pairs[first, second], self.payoff_by_type[first, second],
        )

    def mixed_outcome(self, first: Sequence[float], second: Sequence[float]) -> PitchOutcome:
        """Average outcomes over two independent distributions of offers."""
        weights = []
        expected_offers = []
        for probabilities, actions in zip((first, second), self.actions):
            probabilities = np.asarray(probabilities, dtype=float)
            if (probabilities.shape != (len(actions),) or not np.isfinite(probabilities).all()
                    or np.any(probabilities < 0)
                    or not np.isclose(probabilities.sum(), 1, rtol=0, atol=1e-10)):
                raise ValueError("each mixed strategy must be a probability vector over its actions")
            weights.append(probabilities)
            expected_offers.append(probabilities @ np.asarray(actions))
        profile_weights = np.outer(*weights)
        return _outcome(
            self.economy, np.asarray(expected_offers),
            np.einsum("ij,ijft->ft", profile_weights, self.expected_hires),
            np.einsum("ij,ijf->f", profile_weights, self.expected_total_hire_pairs),
            np.einsum("ij,ijft->ft", profile_weights, self.payoff_by_type),
        )


def _pair_count(counts: np.ndarray) -> np.ndarray:
    return counts * (counts - 1) / 2


def _pair_shares(counts: np.ndarray) -> np.ndarray:
    """Assign half a pair to the type of each of its two members."""
    return counts * (counts.sum(axis=-1, keepdims=True) - 1) / 2


def _payoff_by_type(
    economy: PitchEconomy, offers: np.ndarray, hires: np.ndarray, hire_pair_shares: np.ndarray,
) -> np.ndarray:
    margin = np.asarray(economy.values) - economy.wages - economy.hiring_costs
    pair_cost = (
        _pair_shares(offers) * economy.recruiting_curvature
        + hire_pair_shares * economy.onboarding_curvature
    ) / np.asarray(economy.resources)[:, None]
    offer_cost = economy.recruiting_cost + economy.sponsorship_cost
    return hires * margin - offers * offer_cost - pair_cost


def _outcome(
    economy: PitchEconomy, offers: np.ndarray, hires: np.ndarray,
    total_hire_pairs: np.ndarray, payoff_by_type: np.ndarray,
) -> PitchOutcome:
    market_hires = hires.sum(axis=0)
    gross_value = (hires * economy.values).sum(axis=1)
    onboarding = total_hire_pairs * economy.onboarding_curvature / economy.resources
    return PitchOutcome(
        offers=offers,
        hires=hires,
        firm_profit_by_type=payoff_by_type,
        firm_profit=payoff_by_type.sum(axis=1),
        worker_earnings=market_hires * economy.wages,
        worker_surplus=market_hires * (np.asarray(economy.wages) - economy.outside_wages),
        firm_value=gross_value,
        firm_value_after_onboarding=gross_value - onboarding,
    )


def _counts(counts: Sequence[int], length: int, name: str) -> tuple[int, ...]:
    if len(counts) != length or any(not isinstance(n, Integral) or n < 0 for n in counts):
        raise ValueError(f"{name} must have {length} nonnegative integer entries")
    return tuple(map(int, counts))


def _actions(supplies: Sequence[int]) -> tuple[Offer, ...]:
    return tuple(product(*(range(n + 1) for n in supplies)))


def _game(
    economy: PitchEconomy, actions: tuple[tuple[Offer, ...], tuple[Offer, ...]],
    hires: np.ndarray, pairs: np.ndarray, pair_shares: np.ndarray,
) -> PitchGame:
    first, second = map(np.asarray, actions)
    offers = np.stack(np.broadcast_arrays(first[:, None, :], second[None, :, :]), axis=-2)
    # Pair shares already average over realized hires. Sum over types to
    # recover E[Z(Z-1)/2], including all cross-type pairs.
    total_pairs = pair_shares.sum(axis=-1)
    payoff_by_type = _payoff_by_type(economy, offers, hires, pair_shares)
    payoffs = payoff_by_type.sum(axis=-1)
    for array in (hires, pairs, pair_shares, total_pairs, payoff_by_type, payoffs):
        array.setflags(write=False)
    return PitchGame(economy, actions, hires, pairs, pair_shares, total_pairs, payoff_by_type, payoffs)


@lru_cache(maxsize=12)
def _shared_moments(
    supplies: Offer, quotas: tuple[int, int], policy: Policy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    actions = _actions(supplies)
    hires = np.empty((len(actions), len(actions), 2, 3))
    pairs = np.empty_like(hires)
    pair_shares = np.empty_like(hires)
    for first in range(len(actions)):
        for second in range(first, len(actions)):
            distribution = two_firm_shared_hiring_distribution(
                quotas, policy, supplies, actions[first], actions[second],
            )
            counts = np.asarray(tuple(distribution))
            probabilities = np.fromiter(distribution.values(), dtype=float, count=len(distribution))
            hires[first, second] = np.einsum("i,ift->ft", probabilities, counts)
            pairs[first, second] = np.einsum("i,ift->ft", probabilities, _pair_count(counts))
            pair_shares[first, second] = np.einsum("i,ift->ft", probabilities, _pair_shares(counts))
            if first != second:
                hires[second, first] = hires[first, second, ::-1]
                pairs[second, first] = pairs[first, second, ::-1]
                pair_shares[second, first] = pair_shares[first, second, ::-1]
    return hires, pairs, pair_shares


def build_shared_game(
    economy: PitchEconomy, supplies: Sequence[int], quotas: Sequence[int], policy: Policy,
) -> PitchGame:
    """Evaluate every offer profile with shared worker pools and visa quotas."""
    supplies = _counts(supplies, 3, "shared supplies")
    quotas = _counts(quotas, 2, "visa quotas")
    actions = _actions(supplies)
    hires, pairs, pair_shares = _shared_moments(supplies, quotas, canonical_expected_policy(Policy(policy)))
    return _game(economy, (actions, actions), hires, pairs, pair_shares)


def build_private_quota_game(
    economy: PitchEconomy, supplies: Sequence[Sequence[int]], quotas: Sequence[int], policy: Policy,
) -> PitchGame:
    """Evaluate the visa lottery over disjoint pools, with each firm's own supply."""
    if len(supplies) != 2:
        raise ValueError("private supplies must specify a separate pool for each firm")
    first, second = (_actions(_counts(pool, 3, "private supplies")) for pool in supplies)
    quota_unreserved, quota_reserved = _counts(quotas, 2, "visa quotas")
    policy = canonical_expected_policy(Policy(policy))
    hires = np.empty((len(first), len(second), 2, 3))
    pairs = np.empty_like(hires)
    pair_shares = np.empty_like(hires)
    for (i, own), (j, rival) in product(enumerate(first), enumerate(second)):
        offers = np.asarray((own, rival))
        general = sum(own[:2]) + sum(rival[:2])
        reserved = own[2] + rival[2]
        moments = allocation_count_moments(policy, general, reserved, quota_unreserved, quota_reserved)
        general_single = moments.mean_general / general if general else 0
        reserved_single = moments.mean_reserved / reserved if reserved else 0
        general_pair = moments.factorial_general / (general * (general - 1)) if general > 1 else 0
        reserved_pair = moments.factorial_reserved / (reserved * (reserved - 1)) if reserved > 1 else 0
        cross_pair = moments.cross_general_reserved / (general * reserved) if general and reserved else 0
        hires[i, j] = offers * (general_single, general_single, reserved_single)
        pairs[i, j] = _pair_count(offers) * (general_pair, general_pair, reserved_pair)
        own_general = offers[:, :2].sum(axis=1)
        own_reserved = offers[:, 2]
        # Sum each offer's joint selection probability with every other
        # offer at this firm, then assign half of that sum to its type.
        general_partners = (own_general - 1) * general_pair + own_reserved * cross_pair
        reserved_partners = own_general * cross_pair + (own_reserved - 1) * reserved_pair
        pair_shares[i, j] = offers * np.column_stack((general_partners, general_partners, reserved_partners)) / 2
    return _game(economy, (first, second), hires, pairs, pair_shares)


def private_certain_outcome(economy: PitchEconomy, tolerance: float = 1e-10) -> PitchOutcome:
    """Optimize total hiring with abundant disjoint workers and certain authorization.

    Take the smaller headcount at a profit tie and divide it evenly among
    highest-margin types, with any remainder assigned in type order.
    """
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    combined = economy.recruiting_curvature + economy.onboarding_curvature
    if combined <= 0:
        raise ValueError("the abundant private benchmark requires positive combined curvature")
    margin = (np.asarray(economy.values) - economy.wages - economy.hiring_costs
              - economy.recruiting_cost - economy.sponsorship_cost)
    hires = np.zeros_like(margin)
    for firm, resources in enumerate(economy.resources):
        per_hire = margin[firm].max()
        # At any given headcount, filling jobs from the highest-margin types
        # maximizes the linear part and leaves firm-wide pair costs fixed.
        # Search for the first headcount whose next hire does not improve
        # profit. The marginal gain falls strictly as headcount rises.
        lower, upper = 0, 1
        while per_hire - combined * upper / resources > tolerance:
            upper *= 2
        while lower < upper:
            middle = (lower + upper) // 2
            if per_hire - combined * middle / resources > tolerance:
                lower = middle + 1
            else:
                upper = middle
        headcount = lower
        best_types = np.flatnonzero(margin[firm] == per_hire)
        per_type, remainder = divmod(headcount, len(best_types))
        hires[firm, best_types] = per_type
        hires[firm, best_types[:remainder]] += 1
    total_pairs = _pair_count(hires.sum(axis=-1))
    payoffs = _payoff_by_type(economy, hires, hires, _pair_shares(hires))
    return _outcome(economy, hires.copy(), hires, total_pairs, payoffs)


# Equilibrium search


@dataclass(frozen=True)
class MixedSupportRegion:
    """Every pair of mixtures of the two vertex sets is an equilibrium.

    Vertex coordinates use the full, original action order. A declared support
    includes all actions constrained to be best responses, including actions
    with zero probability at some or all of the region's vertices.
    """

    first_support: tuple[int, ...]
    second_support: tuple[int, ...]
    first_vertices: tuple[np.ndarray, ...]
    second_vertices: tuple[np.ndarray, ...]


class MixedEquilibriumLimitError(RuntimeError):
    """The requested support budget cannot certify the full correspondence."""

    def __init__(self, support_pairs: int, maximum_support_pairs: int) -> None:
        self.support_pairs = support_pairs
        self.maximum_support_pairs = maximum_support_pairs
        super().__init__(
            f"Mixed equilibrium enumeration requires {support_pairs} support pairs "
            f"after strict dominance elimination, above the limit of {maximum_support_pairs}."
        )


class MixedEquilibriumActiveLimitError(MixedEquilibriumLimitError):
    """Vertex enumeration exceeded the budget for active constraint sets."""

    def __init__(self, active_systems: int, maximum_active_systems: int) -> None:
        self.active_systems = active_systems
        self.maximum_active_systems = maximum_active_systems
        RuntimeError.__init__(
            self,
            f"Mixed equilibrium vertex enumeration requires at least {active_systems} "
            f"active constraint systems, above the limit of {maximum_active_systems}.",
        )


class MixedEquilibriumVertexLimitError(MixedEquilibriumLimitError):
    """The two best-response polytopes exceed the active-system budget."""

    def __init__(self, vertex_systems: int, maximum_vertex_systems: int) -> None:
        self.vertex_systems = vertex_systems
        self.maximum_vertex_systems = maximum_vertex_systems
        RuntimeError.__init__(
            self,
            f"Best-response vertex enumeration requires {vertex_systems} active constraint "
            f"systems, above the limit of {maximum_vertex_systems}.",
        )


@dataclass
class _ActiveSystemsBudget:
    maximum: int
    count: int = 0

    def claim(self, amount: int) -> None:
        self.count += amount
        if self.count > self.maximum:
            raise MixedEquilibriumActiveLimitError(self.count, self.maximum)


def _normalize_payoff_differences(matrix: np.ndarray) -> np.ndarray:
    """Center each rival-action column, then set a payoff-difference scale."""
    scale = np.max(np.abs(matrix))
    if scale == 0:
        return matrix
    normalized = matrix / scale
    normalized -= normalized[:1].copy()
    difference_scale = np.max(np.abs(normalized))
    return normalized / difference_scale if difference_scale else normalized


def _undominated_actions(
    first_payoffs: np.ndarray, second_payoffs: np.ndarray, tolerance: float
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    first = tuple(range(first_payoffs.shape[0]))
    second = tuple(range(second_payoffs.shape[0]))
    while True:
        remaining_first = _prune_strictly_dominated(first_payoffs, first, second, tolerance)
        remaining_second = _prune_strictly_dominated(second_payoffs, second, first, tolerance)
        if remaining_first == first and remaining_second == second:
            return first, second
        first, second = remaining_first, remaining_second


def _prune_strictly_dominated(
    payoffs: np.ndarray,
    own: tuple[int, ...],
    rival: tuple[int, ...],
    tolerance: float,
) -> tuple[int, ...]:
    if len(own) == 1:
        return own
    reduced = payoffs[np.ix_(own, rival)]
    if len(rival) == 1:
        best = reduced.max()
        return tuple(action for action, row in zip(own, reduced) if best - row[0] <= tolerance)

    # Dominance requires improvement in every column. Start with a column
    # where payoffs vary to discard pairs before comparing whole rows.
    first_column = int(np.argmax(np.ptp(reduced, axis=0)))
    reference = reduced[:, first_column]
    remaining = []
    for action, payoff, level in zip(own, reduced, reference):
        potential = reference - level > tolerance
        if not potential.any() or not np.any(np.all(reduced[potential] - payoff > tolerance, axis=1)):
            remaining.append(action)
    return tuple(remaining)


def _strategy_vertices(
    action_count: int,
    support: tuple[int, ...],
    rival_support: tuple[int, ...],
    rival_survivors: tuple[int, ...],
    rival_payoffs: np.ndarray,
    tolerance: float,
    budget: _ActiveSystemsBudget,
) -> tuple[np.ndarray, ...]:
    """Constrain the supported rival actions to maximize against this mixture."""
    payoff_rows = rival_payoffs[:, list(support)]
    differences = payoff_rows - payoff_rows[rival_support[0]]
    equal_payoffs = differences[list(rival_support[1:])]
    better_payoffs = differences[[i for i in range(len(differences)) if i not in rival_support]]
    if np.any(np.min(better_payoffs, axis=1) > tolerance):
        return ()

    equality = np.vstack((np.ones(len(support)), equal_payoffs))
    target = np.r_[1.0, np.zeros(len(equal_payoffs))]
    left, singular, right = np.linalg.svd(equality, full_matrices=True)
    rank = np.count_nonzero(singular > tolerance)
    particular = right[:rank].T @ ((left[:, :rank].T @ target) / singular[:rank])
    if np.any(np.abs(equality @ particular - target) > tolerance):
        return ()

    if rank == len(support):
        candidates = (particular,)
    else:
        # A vertex sets enough independent inequality constraints to equality
        # to determine a unique point within the affine equality space.
        null_basis = right[rank:].T
        # Removed rival actions are strictly dominated by a surviving action
        # against every mixture searched here. Their inequalities cannot form
        # additional facets. The final check still uses all original actions.
        remaining_payoffs = differences[[i for i in rival_survivors if i not in rival_support]]
        useful_payoffs = remaining_payoffs[np.max(remaining_payoffs, axis=1) > tolerance]
        inequalities = np.vstack((-np.eye(len(support)), useful_payoffs))
        plane = inequalities @ null_basis
        offset = -(inequalities @ particular)
        budget.claim(comb(len(inequalities), null_basis.shape[1]))
        candidates = _intersections(particular, null_basis, plane, offset, tolerance)

    vertices: list[np.ndarray] = []
    for candidate in candidates:
        if np.min(candidate) < -tolerance:
            continue
        probabilities = np.maximum(candidate, 0.0)
        probabilities /= probabilities.sum()
        if (np.any(np.abs(equal_payoffs @ probabilities) > tolerance)
                or np.any(better_payoffs @ probabilities > tolerance)):
            continue
        full = np.zeros(action_count)
        full[list(support)] = probabilities
        if not any(np.max(np.abs(vertex - full)) <= tolerance for vertex in vertices):
            full.setflags(write=False)
            vertices.append(full)
    return tuple(vertices)


def _intersections(
    particular: np.ndarray,
    null_basis: np.ndarray,
    plane: np.ndarray,
    offset: np.ndarray,
    tolerance: float,
) -> Iterator[np.ndarray]:
    dimension = null_basis.shape[1]
    for active in combinations(range(len(plane)), dimension):
        rows = list(active)
        active_planes = plane[rows]
        if np.linalg.matrix_rank(active_planes, tol=tolerance) != dimension:
            continue
        coordinates = np.linalg.solve(active_planes, offset[rows])
        yield particular + null_basis @ coordinates


def _nonempty_supports(actions: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    return tuple(support for size in range(1, len(actions) + 1) for support in combinations(actions, size))


def _all_actions_are_best(
    payoffs: np.ndarray, own: tuple[int, ...], rival: tuple[int, ...], tolerance: float
) -> bool:
    best = payoffs[:, list(rival)].max(axis=0)
    return bool(np.all(best - payoffs[np.ix_(own, rival)] <= tolerance))


def _simplex_vertices(action_count: int, support: tuple[int, ...]) -> tuple[np.ndarray, ...]:
    vertices = []
    for action in support:
        vertex = np.zeros(action_count)
        vertex[action] = 1.0
        vertex.setflags(write=False)
        vertices.append(vertex)
    return tuple(vertices)


def two_firm_mixed_equilibrium_regions(
    payoffs: np.ndarray,
    maximum_support_pairs: int = 100_000,
    tolerance: float = 1e-10,
    maximum_active_systems: int = 250_000,
) -> tuple[MixedSupportRegion, ...]:
    """Find the full mixed equilibrium correspondence of a two-firm game.

    The payoff array has shape (first actions, second actions, 2). Iterated
    strict pure dominance shrinks the support search. Best-response checks
    still include every original action. The solver checks all remaining
    nonempty support pairs, or raises before enumeration if the support count
    exceeds the budget. If every surviving action is unconditionally a best
    response within the reduced game, the full product of the remaining
    strategy simplexes covers the equilibrium set. The active-system budget
    limits the total candidate constraint sets used for finding vertices.

    Vertex enumeration uses floating point. The tolerance is applied after
    centering and scaling each player's payoff differences.
    """
    payoffs = np.asarray(payoffs, dtype=float)
    if (payoffs.ndim != 3 or payoffs.shape[2] != 2 or min(payoffs.shape[:2]) == 0
            or not np.isfinite(payoffs).all()):
        raise ValueError("payoffs must be a nonempty finite array of shape (first actions, second actions, 2)")
    if (not isinstance(maximum_support_pairs, (int, np.integer)) or maximum_support_pairs < 1
            or not 0 < tolerance < 1):
        raise ValueError("mixed support budget must be a positive integer and tolerance must be in (0, 1)")
    if not isinstance(maximum_active_systems, (int, np.integer)) or maximum_active_systems < 1:
        raise ValueError("active-system budget must be a positive integer")

    first_payoffs = _normalize_payoff_differences(payoffs[:, :, 0])
    second_payoffs = _normalize_payoff_differences(payoffs[:, :, 1].T)
    first, second = _undominated_actions(first_payoffs, second_payoffs, tolerance)
    if (_all_actions_are_best(first_payoffs, first, second, tolerance)
            and _all_actions_are_best(second_payoffs, second, first, tolerance)):
        first_vertices = _simplex_vertices(len(first_payoffs), first)
        second_vertices = _simplex_vertices(len(second_payoffs), second)
        return (MixedSupportRegion(first, second, first_vertices, second_vertices),)

    support_pairs = (2 ** len(first) - 1) * (2 ** len(second) - 1)
    if support_pairs > maximum_support_pairs:
        raise MixedEquilibriumLimitError(support_pairs, maximum_support_pairs)
    first_supports = _nonempty_supports(first)
    second_supports = _nonempty_supports(second)

    budget = _ActiveSystemsBudget(maximum_active_systems)
    regions = []
    for first_support in first_supports:
        for second_support in second_supports:
            first_vertices = _strategy_vertices(len(first_payoffs), first_support, second_support,
                                                second, second_payoffs, tolerance, budget)
            if not first_vertices:
                continue
            second_vertices = _strategy_vertices(len(second_payoffs), second_support, first_support,
                                                 first, first_payoffs, tolerance, budget)
            if second_vertices:
                regions.append(MixedSupportRegion(first_support, second_support, first_vertices, second_vertices))
    if not regions:
        raise RuntimeError("No mixed equilibrium verified. Check the payoff scale and numerical tolerance.")
    return tuple(regions)


def _labeled_vertices(
    constraints: np.ndarray, bounds: np.ndarray, actions: tuple[int, ...],
    action_count: int, tolerance: float,
) -> dict[int, np.ndarray]:
    """Normalize nonzero vertices and index them by their tight constraints."""
    systems = combinations(range(len(constraints)), len(actions))
    vertices: dict[int, np.ndarray] = {}
    while batch := tuple(islice(systems, 1024)):
        indices = np.asarray(batch)
        matrices = constraints[indices]
        independent = np.linalg.svd(matrices, compute_uv=False)[:, -1] > tolerance
        if not np.any(independent):
            continue
        targets = bounds[indices[independent]][..., None]
        candidates = np.linalg.solve(matrices[independent], targets)[..., 0]
        slack = bounds - candidates @ constraints.T
        feasible = (np.min(slack, axis=1) >= -tolerance) & (candidates.sum(axis=1) > tolerance)
        for candidate, residual in zip(candidates[feasible], slack[feasible]):
            label = sum(1 << int(index) for index in np.flatnonzero(residual <= tolerance))
            # A vertex's active constraints include a full-rank system, so its
            # label set identifies it despite degenerate active systems.
            if label not in vertices:
                weights = np.maximum(candidate, 0.0)
                probabilities = np.zeros(action_count)
                probabilities[list(actions)] = weights / weights.sum()
                probabilities.setflags(write=False)
                vertices[label] = probabilities
    return vertices


def two_firm_equilibrium_vertices(
    payoffs: np.ndarray, *, tolerance: float = 1e-10, maximum_vertex_systems: int = 250_000,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Return complementary best-response vertex pairs in full action order.

    Shift each player's reduced payoffs to be positive, then enumerate the
    vertices of the polytopes x >= 0, B.T @ x <= 1 and y >= 0, A @ y <= 1.
    Their nonzero vertices form an equilibrium after normalization whenever
    their tight constraints cover every action label. Each equilibrium lies
    in a pair of faces whose vertex pairs are complementary. Normalizing a
    mixture of nonzero vertices preserves its convex-hull membership, so the
    returned pairs attain all extrema of bilinear expected outcomes. They do
    not list the interior equilibria of those faces.

    Enumeration uses floating-point tolerance. Full unilateral regret is
    checked against every original action, including actions pruned by strict
    dominance, using the normalized payoff differences.
    """
    payoffs = np.asarray(payoffs, dtype=float)
    if (payoffs.ndim != 3 or payoffs.shape[2] != 2 or min(payoffs.shape[:2]) == 0
            or not np.isfinite(payoffs).all()):
        raise ValueError("payoffs must be a nonempty finite array of shape (first actions, second actions, 2)")
    if not 0 < tolerance < 1:
        raise ValueError("tolerance must be in (0, 1)")
    if not isinstance(maximum_vertex_systems, (int, np.integer)) or maximum_vertex_systems < 1:
        raise ValueError("vertex system budget must be a positive integer")

    first_payoffs = _normalize_payoff_differences(payoffs[:, :, 0])
    second_payoffs = _normalize_payoff_differences(payoffs[:, :, 1].T)
    first, second = _undominated_actions(first_payoffs, second_payoffs, tolerance)
    if (_all_actions_are_best(first_payoffs, first, second, tolerance)
            and _all_actions_are_best(second_payoffs, second, first, tolerance)):
        return tuple(product(_simplex_vertices(len(first_payoffs), first),
                             _simplex_vertices(len(second_payoffs), second)))

    first_count, second_count = len(first), len(second)
    label_count = first_count + second_count
    vertex_systems = comb(label_count, first_count) + comb(label_count, second_count)
    if vertex_systems > maximum_vertex_systems:
        raise MixedEquilibriumVertexLimitError(vertex_systems, maximum_vertex_systems)

    first_reduced = first_payoffs[np.ix_(first, second)]
    second_reduced = second_payoffs[np.ix_(second, first)]
    first_positive = first_reduced - first_reduced.min() + 1.0
    second_positive = second_reduced - second_reduced.min() + 1.0
    first_vertices = _labeled_vertices(
        np.vstack((-np.eye(first_count), second_positive)),
        np.r_[np.zeros(first_count), np.ones(second_count)], first, len(first_payoffs), tolerance,
    )
    second_vertices = _labeled_vertices(
        np.vstack((first_positive, -np.eye(second_count))),
        np.r_[np.ones(first_count), np.zeros(second_count)], second, len(second_payoffs), tolerance,
    )

    all_labels = (1 << label_count) - 1
    result = []
    for first_label, first_weights in first_vertices.items():
        second_deviations = second_payoffs @ first_weights
        for second_label, second_weights in second_vertices.items():
            if (first_label | second_label) != all_labels:
                continue
            first_deviations = first_payoffs @ second_weights
            regret = max(first_deviations.max() - first_weights @ first_deviations,
                         second_deviations.max() - second_weights @ second_deviations)
            if regret > 10 * tolerance:
                raise RuntimeError(f"Full-bundle regret exceeds the numerical tolerance: {regret}")
            result.append((first_weights, second_weights))
    if not result:
        raise RuntimeError("No complementary equilibrium vertices verified. Check the payoff scale and tolerance.")
    return tuple(result)


# Experiment inputs, evaluation, and saved results


def load_yaml(path: Path | None = None) -> dict:
    """Read a YAML file or the built-in scenario inputs."""
    source = DEFAULT_CONFIG_YAML if path is None else path.read_text(encoding="utf-8")
    data = yaml.safe_load(source)
    if not isinstance(data, dict):
        raise ValueError("configuration root must be a mapping")
    return data


def by_type(mapping):
    if set(mapping) != set(TYPES):
        raise ValueError(f"Specify exactly these worker types: {', '.join(TYPES)}")
    return tuple(mapping[worker_type] for worker_type in TYPES)


def make_economy(config):
    values = by_type(config["values"])
    return PitchEconomy(
        resources=tuple(config["resources"]),
        values=(values, values),
        wages=by_type(config["wages"]),
        outside_wages=by_type(config["outside_wages"]),
        hiring_costs=by_type(config["hiring_costs"]),
        recruiting_cost=config["recruiting_cost"],
        sponsorship_cost=config["sponsorship_cost"],
        recruiting_curvature=config["recruiting_curvature"],
        onboarding_curvature=config["onboarding_curvature"],
    )


def outcome_metrics(outcome):
    hires_by_type = np.asarray(outcome.hires).sum(axis=0)
    metrics = {
        "offers": np.sum(outcome.offers),
        "hires": np.sum(hires_by_type),
        "worker_earnings": np.sum(outcome.worker_earnings),
        "worker_surplus": np.sum(outcome.worker_surplus),
        "firm_profit": np.sum(outcome.firm_profit),
        "firm_value": np.sum(outcome.firm_value),
        "firm_value_after_onboarding": np.sum(outcome.firm_value_after_onboarding),
    }
    for index, worker_type in enumerate(TYPES):
        metrics[f"hires_{worker_type}"] = hires_by_type[index]
        metrics[f"worker_earnings_{worker_type}"] = outcome.worker_earnings[index]
        metrics[f"worker_surplus_{worker_type}"] = outcome.worker_surplus[index]
    for firm in range(2):
        metrics[f"firm_profit_{firm + 1}"] = outcome.firm_profit[firm]
        metrics[f"firm_value_{firm + 1}"] = outcome.firm_value[firm]
        metrics[f"firm_value_after_onboarding_{firm + 1}"] = (
            outcome.firm_value_after_onboarding[firm]
        )
        for index, worker_type in enumerate(TYPES):
            metrics[f"hires_{firm + 1}_{worker_type}"] = outcome.hires[firm][index]
            metrics[f"firm_profit_{firm + 1}_{worker_type}"] = (
                outcome.firm_profit_by_type[firm][index]
            )
    return {key: float(value) for key, value in metrics.items()}


def validate_private_demand(config, outcome, tolerance):
    """Check total staffing and that each hire has the best margin."""
    margin = {
        kind: config["values"][kind] - config["wages"][kind] - config["hiring_costs"][kind]
        - config["recruiting_cost"] - config["sponsorship_cost"]
        for kind in TYPES
    }
    best_margin = max(margin.values())
    curvature = config["recruiting_curvature"] + config["onboarding_curvature"]
    rows = []
    for firm, resources in enumerate(config["resources"]):
        hires = outcome.hires[firm]
        total = sum(hires)
        last_increment = best_margin - curvature * (total - 1) / resources
        next_increment = best_margin - curvature * total / resources
        if next_increment > tolerance or (total and last_increment <= tolerance):
            raise RuntimeError(f"Private staffing validation failed at firm {firm + 1}")
        for index, worker_type in enumerate(TYPES):
            quantity = int(hires[index])
            type_margin = margin[worker_type]
            if quantity and best_margin - type_margin > tolerance:
                raise RuntimeError(f"Private demand validation failed at firm {firm + 1}, {worker_type}")
            rows.append({
                "firm": firm + 1,
                "worker_type": worker_type,
                "resources": resources,
                "private_margin": type_margin,
                "combined_curvature": curvature,
                "private_demand": quantity,
                "total_private_demand": int(total),
                "last_hire_increment": (
                    type_margin - curvature * (total - 1) / resources if quantity else None
                ),
                "next_hire_increment": type_margin - curvature * total / resources,
                "firm_profit_from_type": float(outcome.firm_profit_by_type[firm][index]),
            })
    return rows


def metric_extrema(values, metric_names):
    values = np.asarray(values, dtype=float)
    return dict(zip(metric_names, zip(values.min(axis=0), values.max(axis=0))))


def profile_metrics(game, metric_names):
    scores = np.empty((*game.payoffs.shape[:2], len(metric_names)))
    for first, second in np.ndindex(game.payoffs.shape[:2]):
        outcome = outcome_metrics(game.profile_outcome(first, second))
        scores[first, second] = [outcome[name] for name in metric_names]
    # Keep an independent check of the alignment between profile arrays and outcomes.
    for firm in range(2):
        score_column = metric_names.index(f"firm_profit_{firm + 1}")
        np.testing.assert_allclose(scores[:, :, score_column], game.payoffs[:, :, firm])
    return scores


def mixed_regret(payoffs, first, second):
    first_deviations = payoffs[:, :, 0] @ second
    second_deviations = first @ payoffs[:, :, 1]
    return max(
        0.0,
        first_deviations.max() - first @ first_deviations,
        second_deviations.max() - second_deviations @ second,
    )


def sparse_vertex(probabilities):
    return [
        [int(index), float(probabilities[index])] for index in np.flatnonzero(probabilities)
    ]


def evaluate(game, solver, metric_names):
    scores = profile_metrics(game, metric_names)
    pure = game.pure_equilibria(tolerance=solver["tolerance"])
    outer = metric_extrema(scores.reshape(-1, scores.shape[-1]), metric_names)
    ranges = {"all_profiles_outer": outer}
    if pure:
        pure_values = [scores[first, second] for first, second in pure]
        ranges["pure_nash_inner"] = metric_extrema(pure_values, metric_names)

    diagnostics = {
        "status": "full_nash",
        "bounds_basis": "all_nash",
        "actions_1": len(game.actions[0]),
        "actions_2": len(game.actions[1]),
        "pure_equilibria": len(pure),
        "equilibrium_method": "support_regions",
        "mixed_regions": None,
        "equilibrium_corners": None,
        "max_full_unilateral_regret": None,
        "support_limit_reason": None,
        "limit_reason": None,
    }
    serialized = {"pure_equilibria": [list(profile) for profile in pure], "mixed_regions": []}
    try:
        regions = game.mixed_regions(
            maximum_support_pairs=solver["maximum_support_pairs"],
            maximum_active_systems=solver["maximum_active_systems"],
            tolerance=solver["tolerance"],
        )
    except MixedEquilibriumLimitError as error:
        diagnostics.update(equilibrium_method="best_response_vertices", support_limit_reason=str(error))
        try:
            corners = two_firm_equilibrium_vertices(
                game.payoffs, tolerance=solver["tolerance"],
                maximum_vertex_systems=solver["maximum_vertex_systems"],
            )
        except MixedEquilibriumLimitError as vertex_error:
            diagnostics.update(
                status="solver_limit", bounds_basis="all_profiles_outer", limit_reason=str(vertex_error)
            )
            return scores, ranges, diagnostics, serialized
        diagnostics["equilibrium_corners"] = len(corners)
        serialized["equilibrium_corners"] = [
            [sparse_vertex(first), sparse_vertex(second)] for first, second in corners
        ]
    else:
        diagnostics["mixed_regions"] = len(regions)
        corners = (
            pair for region in regions
            for pair in product(region.first_vertices, region.second_vertices)
        )
        serialized["mixed_regions"] = [{
            "first_support": region.first_support,
            "second_support": region.second_support,
            "first_vertices": [sparse_vertex(vertex) for vertex in region.first_vertices],
            "second_vertices": [sparse_vertex(vertex) for vertex in region.second_vertices],
        } for region in regions]

    # Every expected account is bilinear in the two independent mixed
    # strategies, so the extrema occur at equilibrium corners.
    corner_values = []
    regret = 0.0
    for first, second in corners:
        corner_values.append(np.einsum("i,j,ijm->m", first, second, scores))
        regret = max(regret, mixed_regret(game.payoffs, first, second))
    payoff_scale = max(1, np.abs(game.payoffs).max())
    if regret > 10 * solver["tolerance"] * payoff_scale:
        raise RuntimeError(f"Full-bundle regret exceeds numerical tolerance: {regret}")
    diagnostics["max_full_unilateral_regret"] = regret
    ranges["all_nash"] = metric_extrema(corner_values, metric_names)
    return scores, ranges, diagnostics, serialized


def resolve_scenarios(config):
    scenarios = {}
    for key, scenario in config["scenarios"].items():
        market = scenario.get("market", "shared")
        if market not in {"private_certain", "private_quota", "shared"}:
            raise ValueError(f"Unknown market {market}")
        scenarios[key] = {
            "label": scenario["label"],
            "market": market,
            "economy": {**config["economy"], **scenario.get("economy", {})},
            "quotas": None if market == "private_certain" else config["quotas"],
            "shared_supply": (
                scenario.get("shared_supply", config["shared_supply"]) if market == "shared" else None
            ),
            "private_supply": scenario.get("private_supply"),
            "policies": ["none"] if market == "private_certain" else config["policies"],
        }
    return scenarios


def scenario_inputs(name, scenario, private_metrics):
    quotas = scenario["quotas"]
    resources = scenario["economy"]["resources"]
    supply = scenario["shared_supply"]
    if scenario["private_supply"] is not None:
        supply = {
            worker_type: sum(firm[worker_type] for firm in scenario["private_supply"])
            for worker_type in TYPES
        }
    return {
        "scenario": name,
        "label": scenario["label"],
        "market": scenario["market"],
        "q_unreserved": quotas["unreserved"] if quotas is not None else None,
        "q_reserved": quotas["reserved"] if quotas is not None else None,
        **{f"supply_{typ}": supply[typ] if supply is not None else None for typ in TYPES},
        **{f"demand_{typ}": int(private_metrics[f"hires_{typ}"]) for typ in TYPES},
        "K_1": resources[0],
        "K_2": resources[1],
    }


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(config_path: Path | None, output: Path) -> None:
    """Solve the configured scenarios and save the numerical results."""
    config = load_yaml(config_path)
    scenarios = resolve_scenarios(config)
    solver = config["solver"]
    summaries, bounds, private_rows = [], [], []
    arrays, equilibrium_regions = {}, {}
    for name, scenario in scenarios.items():
        economy = make_economy(scenario["economy"])
        private = private_certain_outcome(economy, tolerance=solver["tolerance"])
        private_metrics = outcome_metrics(private)
        metric_names = list(private_metrics)
        private_rows.extend(
            {"scenario": name, **row}
            for row in validate_private_demand(scenario["economy"], private, solver["tolerance"])
        )
        row_info = scenario_inputs(name, scenario, private_metrics)
        canonical_results = {}
        for policy_name in scenario["policies"]:
            if policy_name == "none":
                canonical = policy_name
                diagnostics = {
                    "status": "private_exact",
                    "bounds_basis": "private_exact",
                    "actions_1": None,
                    "actions_2": None,
                    "pure_equilibria": None,
                    "equilibrium_method": None,
                    "mixed_regions": None,
                    "equilibrium_corners": None,
                    "max_full_unilateral_regret": None,
                    "support_limit_reason": None,
                    "limit_reason": None,
                }
                ranges = {"private_exact": {key: (val, val) for key, val in private_metrics.items()}}
            else:
                policy = canonical_expected_policy(Policy(policy_name))
                canonical = policy.value
                if canonical not in canonical_results:
                    quotas = tuple(scenario["quotas"][slot] for slot in ("unreserved", "reserved"))
                    if scenario["market"] == "private_quota":
                        supply = tuple(map(by_type, scenario["private_supply"]))
                        game = build_private_quota_game(economy, supply, quotas, policy)
                    else:
                        supply = by_type(scenario["shared_supply"])
                        game = build_shared_game(economy, supply, quotas, policy)
                    scores, ranges, diagnostics, serialized = evaluate(game, solver, metric_names)
                    prefix = f"{name}__{canonical}"
                    arrays[f"{prefix}__actions_1"] = np.asarray(game.actions[0])
                    arrays[f"{prefix}__actions_2"] = np.asarray(game.actions[1])
                    arrays[f"{prefix}__payoffs"] = game.payoffs
                    arrays[f"{prefix}__expected_hires"] = game.expected_hires
                    arrays[f"{prefix}__expected_hire_pairs"] = game.expected_hire_pairs
                    arrays[f"{prefix}__expected_hire_pair_shares"] = game.expected_hire_pair_shares
                    arrays[f"{prefix}__expected_total_hire_pairs"] = game.expected_total_hire_pairs
                    arrays[f"{prefix}__accounts"] = scores
                    equilibrium_regions[prefix] = serialized
                    canonical_results[canonical] = ranges, diagnostics
                ranges, diagnostics = canonical_results[canonical]

            identifiers = {**row_info, "policy": policy_name, "canonical_policy": canonical}
            summary = {**identifiers, **diagnostics}
            display = ranges[diagnostics["bounds_basis"]]
            for metric, (low, high) in display.items():
                summary[f"{metric}_low"] = low
                summary[f"{metric}_high"] = high
            summaries.append(summary)
            for basis, values in ranges.items():
                for metric, (low, high) in values.items():
                    benchmark = private_metrics[metric]
                    bounds.append({
                        **identifiers, "bounds_basis": basis, "metric": metric, "low": low,
                        "high": high, "private_benchmark": benchmark, "change_low": low - benchmark,
                        "change_high": high - benchmark,
                    })
            print(
                f"{name} {policy_name}: {diagnostics['status']} "
                f"hires [{display['hires'][0]:.5f}, {display['hires'][1]:.5f}]",
                flush=True,
            )

    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "summary.csv", summaries)
    write_rows(output / "bounds.csv", bounds)
    write_rows(output / "private_demand.csv", private_rows)
    np.savez_compressed(
        output / "profile_arrays.npz", worker_types=np.asarray(TYPES),
        account_names=np.asarray(metric_names), **arrays,
    )
    with gzip.open(output / "equilibrium_regions.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(equilibrium_regions, stream, separators=(",", ":"))
    resolved = {**config, "resolved_scenarios": scenarios}
    (output / "resolved_config.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8"
    )
    metadata = {
        "method": "enumerated conditional hiring laws and finite two-firm Nash equilibrium corners",
        "arithmetic": "floating point",
        "seed": None,
        "calibration": "illustrative normalized one-period amounts",
        "selection": "enumerate support regions or use best-response vertices to bound all Nash outcomes",
        "fallback": "all action profiles provide outer bounds if both equilibrium methods hit a limit",
        "congestion": "each pair of offers or realized hires within a firm",
        "private_validation": "check firm-wide marginal increments and best-margin staffing",
        "equilibrium_validation": "all unilateral action bundles checked at each equilibrium corner",
        "cases": len(summaries),
        "full_nash_cases": sum(row["status"] == "full_nash" for row in summaries),
        "solver_limit_cases": sum(row["status"] == "solver_limit" for row in summaries),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pyyaml": yaml.__version__,
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


# Report tables from saved results

DISPLAY_POLICIES = (("ef", "EF"), ("ru", "RU"), ("oa", "OA / UR"))


# Display labels shared by the design and results tables.
CASES = {
    "private_certain": ("Private pools, certain hiring", "Abundant private pools and guaranteed authorization."),
    "private_quota": ("Private-pool lottery", "Retain disjoint pools and apply the visa quotas."),
    "joint_caps": ("Shared-pool baseline", "Use finite shared supplies and both visa quotas."),
    "type_values": ("FB and FU values", "Change the value of FB and FU hires at fixed wages."),
    "firm_resources": ("Unequal resources", "Give the firms different organizational resources."),
    "curvature_ratio": ("Congestion cost timing", "Shift congestion costs from recruiting to onboarding."),
    "linear_cost_ratio": ("Per-worker cost timing", "Shift per-worker costs from onboarding to recruiting."),
    "reserve_scarcity": ("Fewer FU workers", "Reduce the reserve-eligible worker supply."),
    "higher_fee": ("Higher sponsorship fee", "Increase the fee on each committed sponsorship."),
}


def load_results(path: Path, *keys: str) -> dict[tuple[str, ...], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    results = {tuple(row[key] for key in keys): row for row in rows}
    if len(results) != len(rows):
        raise ValueError(f"Duplicate {', '.join(keys)} keys in {path}")
    return results


def number(value: float, places: int = 2) -> str:
    """Discard solver-scale noise before rounding for a table."""
    rounded = Decimal(str(round(value, 9))).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP)
    return str(rounded if rounded else abs(rounded))


def endpoint_text(low: float, high: float, places: int = 2) -> str:
    left, right = number(low, places), number(high, places)
    return left if left == right else f"{left}--{right}"


def interval(row: dict[str, str], metric: str, *, benchmark: float | None = None) -> str:
    """Round saved endpoints for display and flag any incomplete search."""
    if row["status"] not in {"private_exact", "full_nash"} or benchmark == 0:
        return r"\textemdash"
    low, high = (float(row[f"{metric}_{end}"]) for end in ("low", "high"))
    if low > high + 1e-8:
        raise ValueError(f"Reversed bounds for {row['scenario']} and {metric}")
    if benchmark is not None:
        left, right = sorted((100 * low / benchmark, 100 * high / benchmark))
        return endpoint_text(left, right, places=1)
    return endpoint_text(low, high)


def tex_row(*cells: str) -> str:
    return " & ".join(cells) + r"\\"


def tex_vector(values, *, places: int) -> str:
    return "(" + ",".join(number(value, places) for value in values) + ")"


def tex_parameter(value) -> str:
    if isinstance(value, dict):
        values = tuple(value[worker_type] for worker_type in TYPES)
        return number(values[0]) if all(val == values[0] for val in values) else tex_vector(values, places=2)
    if isinstance(value, list):
        return tex_vector(value, places=2)
    return number(value)


def parameter_rows(config) -> tuple[list[str], list[str], list[str]]:
    """Show baseline inputs in theta order and each variant's changed entries."""
    symbols = {
        "resources": r"\mathbf K",
        "wages": r"\mathbf u",
        "recruiting_cost": r"c^R",
        "sponsorship_cost": r"c^S",
        "hiring_costs": r"c^B",
        "recruiting_curvature": r"\alpha",
        "onboarding_curvature": r"\omega",
        "outside_wages": r"u_t^0",
    }

    def group(items):
        return items[0] if len(items) == 1 else "(" + r",\,".join(items) + ")"

    economy = config["economy"]
    supply = tex_vector((config["shared_supply"][kind] for kind in TYPES), places=0)
    quotas = tex_vector((config["quotas"][slot] for slot in ("unreserved", "reserved")), places=0)
    costs = group([tex_parameter(economy[key]) for key in ("recruiting_cost", "sponsorship_cost", "hiring_costs")])
    baseline_values = (
        str(len(economy["resources"])), supply, tex_parameter(economy["resources"]), quotas,
        tex_parameter(economy["values"]), tex_parameter(economy["wages"]), costs,
        tex_parameter(economy["recruiting_curvature"]), tex_parameter(economy["onboarding_curvature"]),
        tex_parameter(economy["outside_wages"]),
    )
    baseline = [tex_row(*(rf"\({value}\)" for value in baseline_values))]
    markets, variations = [], []
    for scenario, (label, _) in CASES.items():
        if scenario not in config["resolved_scenarios"]:
            continue
        parameters = config["resolved_scenarios"][scenario]
        visa_quotas = rf"\({quotas}\)"
        if parameters["market"] == "private_certain":
            setup = "Abundant, disjoint pools"
            visa_quotas = "None"
        elif parameters["market"] == "private_quota":
            first, second = [tex_vector((pool[kind] for kind in TYPES), places=0)
                             for pool in parameters["private_supply"]]
            setup = rf"\({first}\) per firm" if first == second else rf"\({first}\) at F1 and \({second}\) at F2"
        elif scenario == "joint_caps":
            setup = rf"One shared pool of \({supply}\)"
        else:
            new_economy = parameters["economy"]
            edits = []
            for kind in TYPES:
                old_supply, new_supply = config["shared_supply"][kind], parameters["shared_supply"][kind]
                if old_supply != new_supply:
                    edits.append((rf"W_{{\mathrm{{{kind}}}}}", str(old_supply), str(new_supply)))
                old_value, new_value = economy["values"][kind], new_economy["values"][kind]
                if old_value != new_value:
                    edits.append((rf"v_{{f,\mathrm{{{kind}}}}}", number(old_value), number(new_value)))
            for key, symbol in symbols.items():
                if economy[key] != new_economy[key]:
                    edits.append((symbol, tex_parameter(economy[key]), tex_parameter(new_economy[key])))
            if edits:
                inputs, old_values, new_values = (group(items) for items in zip(*edits))
                variations.append(tex_row(label, rf"\({inputs}\)", rf"\({old_values}\)", rf"\({new_values}\)"))
            else:
                variations.append(tex_row(label, r"\multicolumn{3}{l@{}}{Baseline inputs}"))
            continue
        markets.append(tex_row(label, setup, visa_quotas))
    return baseline, markets, variations


def firm_benchmarks(private, scenario: str, parameters) -> tuple[list[str], list[float], list[float]]:
    """Reconstruct each firm's gross value and net profit under certain hiring."""
    type_values = parameters["economy"]["values"]
    demands, values, profits = [], [], []
    for firm in ("1", "2"):
        types = [private[scenario, firm, kind] for kind in TYPES]
        quantities = [int(row["private_demand"]) for row in types]
        demands.append(tex_vector(quantities, places=0))
        values.append(sum(q * type_values[kind] for q, kind in zip(quantities, TYPES)))
        profits.append(sum(float(row["firm_profit_from_type"]) for row in types))
    return demands, values, profits


def detail_rows(rows, private, config) -> dict[str, list[str]]:
    baseline, markets, variations = parameter_rows(config)
    tables = {
        "PitchBaseParameterRows": baseline,
        "PitchMarketSetupRows": markets,
        "PitchScenarioParameterRows": variations,
        "PitchFirmProfitShareRows": [],
        "PitchPrivateDemandRows": [], "PitchPrivateFirmRows": [],
        "PitchTypeHireRows": [], "PitchTypeWorkerGainRows": [],
    }
    for scenario, (label, _) in CASES.items():
        if scenario not in config["resolved_scenarios"]:
            continue
        demands, values, profits = firm_benchmarks(private, scenario, config["resolved_scenarios"][scenario])
        tables["PitchPrivateDemandRows"].append(tex_row(label, *(rf"\({demand}\)" for demand in demands)))
        tables["PitchPrivateFirmRows"].append(tex_row(label, *(number(val) for val in values + profits)))
        if (scenario, "none") in rows:
            policies = (("none", "None"),)
        else:
            policies = DISPLAY_POLICIES
        shares = [interval(rows[scenario, rule], f"firm_profit_{firm}", benchmark=profit)
                  for rule, _ in policies for firm, profit in enumerate(profits, 1)]
        if policies[0][0] == "none":
            shares = [rf"\multicolumn{{6}}{{c}}{{{' / '.join(shares)} (no lottery)}}"]
        tables["PitchFirmProfitShareRows"].append(tex_row(label, *shares))
        for index, (rule, policy_label) in enumerate(policies):
            row = rows[scenario, rule]
            for table, metric in (("PitchTypeHireRows", "hires"), ("PitchTypeWorkerGainRows", "worker_surplus")):
                cells = [interval(row, f"{metric}_{kind}") for kind in TYPES]
                tables[table].append(tex_row(label if index == 0 else "", policy_label, *cells, interval(row, metric)))

    return tables


def write_tables(results_dir: Path) -> None:
    rows = load_results(results_dir / "summary.csv", "scenario", "policy")
    private = load_results(results_dir / "private_demand.csv", "scenario", "firm", "worker_type")
    config = load_yaml(results_dir / "resolved_config.yaml")
    design, hires, welfare = [], [], []

    for scenario, (label, description) in CASES.items():
        if (scenario, "none") in rows:
            reference = rows[scenario, "none"]
            result = interval(reference, "hires")
            hire_cells = [rf"\multicolumn{{3}}{{c}}{{{result} (no lottery)}}"]
            gains = interval(reference, "worker_surplus")
            profit = interval(reference, "firm_profit")
            welfare_cells = [rf"\multicolumn{{6}}{{c}}{{{gains} worker gain, {profit} firm profit}}"]
        elif (scenario, "ef") in rows:
            # OA and UR differ in priority construction but share their
            # expected outcome law under the maintained uniform draws.
            oa, ur = rows[scenario, "oa"], rows[scenario, "ur"]
            if oa["status"] != ur["status"]:
                raise ValueError(f"OA and UR solver coverage differs for {scenario}")
            if oa["status"] == "full_nash":
                for key in oa:
                    if key.endswith(("_low", "_high")) and not isclose(float(oa[key]), float(ur[key]), abs_tol=1e-8):
                        raise ValueError(f"OA and UR disagree on {scenario} {key}")
            policies = [rows[scenario, rule] for rule, _ in DISPLAY_POLICIES]
            hire_cells = [interval(row, "hires") for row in policies]
            welfare_cells = [
                interval(row, field)
                for row in policies
                for field in ("worker_surplus", "firm_profit")
            ]
        else:
            continue

        design.append(tex_row(label, description))
        hires.append(tex_row(label, *hire_cells))
        welfare.append(tex_row(label, *welfare_cells))

    if not hires:
        raise ValueError("No recognized cases in the saved results")
    tables = {
        "PitchDesignRows": design, "PitchHiresRows": hires, "PitchWelfareRows": welfare,
        **detail_rows(rows, private, config),
    }
    definitions = [rf"\newcommand{{\{macro}}}{{" + "\n".join(body) + "}" for macro, body in tables.items()]
    (results_dir / "report_tables.tex").write_text("\n".join(definitions) + "\n", encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent
    report_config = root / "configs" / "experiments" / "final_report.yaml"
    parser = argparse.ArgumentParser(description="Run the two-firm experiment and build its LaTeX tables.")
    parser.add_argument("--config", type=Path, default=report_config if report_config.is_file() else None,
                        help="Scenario input YAML. Uses built-in defaults when the report config is absent.")
    parser.add_argument("--output", type=Path, default=root / "outputs/final_report",
                        help="Directory for numerical results and LaTeX tables.")
    parser.add_argument("--tables-only", action="store_true", help="Build tables from the saved numerical results.")
    args = parser.parse_args()
    if not args.tables_only:
        run_experiment(args.config, args.output)
    write_tables(args.output)


if __name__ == "__main__":
    main()
