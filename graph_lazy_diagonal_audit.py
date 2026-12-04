"""Replay causal, bounded refinement after an exact heat fallback."""
from argparse import ArgumentParser
from time import perf_counter

import numpy as np

from graph_diagonal_probe_audit import graph_radius_bound, grouped_upper, indicator_groups, polar_allowance, radius_from_probe
from graph_hierarchical_audit import project
from graph_regional_audit import (
    K, ROUNDING_SLACK, TIME, Chebyshev, DATASETS, polynomial_page, query_groups,
    regional_page, row_norms, slow_modes, spectral_floor, world,
)
from graph_residual_audit import RANK, diagonal_page, polynomial_diagonal, prepare_regions


class DiagonalIndex:
    def __init__(self, features, roots):
        self.features = features
        self.roots = roots.copy()
        self.plan, self.packed = prepare_regions(features, self.roots)
        self.position = np.argsort(self.plan.order)

    def tighten(self, ids, bounds):
        if not len(ids):
            return
        self.roots[ids] = np.minimum(self.roots[ids], bounds)
        positions = self.position[ids]
        self.packed[1][positions] = self.roots[ids]
        blocks = np.unique(np.searchsorted(self.plan.ends, positions, side='right') - 1)
        for block in blocks:
            lo, hi = self.plan.ends[block:block + 2]
            self.plan.worst_error[block] = self.packed[1][lo:hi].max()

    def search(self, seed, coeff, slack):
        return diagonal_page(self.features, self.roots, self.plan, self.packed, seed, coeff, slack)


def proposed_rows(state, seed, coeff, result, refined, boundary, width):
    support = np.flatnonzero(seed)
    novel = support[~refined[support]]
    if not boundary:
        return novel[:width]
    scores = state.features @ coeff
    top = np.zeros(len(scores), dtype=bool)
    top[result] = True
    threshold = .5 * (scores[top].min() + scores[~top].max())
    amplitude = state.roots[support] @ np.abs(seed[support])
    radius = state.roots * amplitude
    violation = np.where(top, threshold - (scores - radius), scores + radius - threshold)
    violation[refined] = -np.inf
    violation[support] = -np.inf
    challengers = np.argsort(-violation, kind='stable')[:max(0, width - len(novel))]
    challengers = challengers[violation[challengers] > 0.]
    return np.r_[novel[:width], challengers]


def run(policy, features, initial, measure_rows, graph, seeds, basis, discount,
        allowance, pages, groups, sequence, setup_seconds, budget, coupling=0.):
    start = perf_counter()
    state = DiagonalIndex(features, initial)
    construction = setup_seconds + perf_counter() - start
    all_nodes = len(features)
    refined = np.zeros(all_nodes, dtype=bool)
    votes = np.zeros(all_nodes, dtype=np.int32)
    seen = set()
    seen_groups = set()
    stages = []
    seconds = []
    updates = []
    for query in sequence:
        seed = seeds[query]
        start = perf_counter()
        coeff, unresolved, old_slack = project(seed, basis, discount, coupling)
        if policy == 'euler':
            result = regional_page(features, state.roots, state.plan, coeff, unresolved,
                                   old_slack, packed=state.packed)[0]
        else:
            slack = allowance * np.linalg.norm(seed) + ROUNDING_SLACK
            result = state.search(seed, coeff, slack)
        accepted = result is not None
        if not accepted:
            result = polynomial_page(graph, seed, TIME)[0]
        seconds.append(perf_counter() - start)
        np.testing.assert_array_equal(np.sort(result), pages[query])
        stages.append((accepted, query not in seen, groups[query] not in seen_groups))
        seen.add(query)
        seen_groups.add(groups[query])

        # The current response is already fixed. A completed update can only affect later requests.
        start = perf_counter()
        if not accepted and policy in ('seeds', 'eager', 'twice') and refined.sum() < budget:
            candidates = proposed_rows(state, seed, coeff, result, refined, policy != 'seeds', 24)
            votes[candidates] += 1
            if policy == 'twice':
                candidates = candidates[votes[candidates] >= 2]
            available = budget - int(refined.sum())
            candidates = candidates[:available]
            if len(candidates):
                state.tighten(candidates, measure_rows(candidates))
                refined[candidates] = True
        updates.append(perf_counter() - start)
    return np.asarray(stages, dtype=bool), np.asarray(seconds), np.asarray(updates), int(refined.sum()), construction


def audit(dataset, repeats, shift):
    graph, lap, _, seeds, labels, degree = world(dataset)
    spectrum, vectors, _ = slow_modes(lap, RANK + 1)
    eig, basis = spectrum[:RANK], np.asfortranarray(vectors[:, :RANK])
    scale = graph_radius_bound(graph, degree)
    allowance, _ = polar_allowance(lap, basis, eig, 1. + scale)
    allowance *= np.exp(TIME * (scale - 1.))
    discount = np.exp(-.5 * TIME * eig)
    features = np.ascontiguousarray(basis * discount)
    n = len(features)
    geometry, _ = prepare_regions(features, np.zeros(n))
    start = perf_counter()
    partition = indicator_groups(graph, 1024, geometry.order, 'distance-two')
    probe, _ = grouped_upper(graph, partition, scale, 'chebyshev')
    rough = radius_from_probe(probe, features, allowance)
    rough_seconds = perf_counter() - start
    weights = Chebyshev(graph, (TIME,), 1e-8).coeff[:, 0]
    tail = max(0., 1. - weights.sum()) + ROUNDING_SLACK

    def measure_rows(ids):
        upper = polynomial_diagonal(graph, weights, ids) + tail
        return radius_from_probe(upper, features[ids], allowance)

    start = perf_counter()
    full = measure_rows(np.arange(n))
    full_seconds = perf_counter() - start
    reference = Chebyshev(graph, (TIME,), 5e-13)
    pages = np.asarray([np.sort(np.argsort(-reference.apply(seed)[:, 0], kind='stable')[:K]) for seed in seeds])
    groups = query_groups(labels)
    rng = np.random.default_rng(41942)
    cohort_order = rng.permutation(np.unique(groups))
    cold = np.concatenate([rng.permutation(np.flatnonzero(groups == group)) for group in cohort_order])
    if shift:
        split = len(cohort_order) // 2
        old = cold[np.isin(groups[cold], cohort_order[:split])]
        new = cold[np.isin(groups[cold], cohort_order[split:])]
        phases = [old, *[rng.permutation(old) for _ in range(3)], new, rng.permutation(new)]
    else:
        phases = [cold, *[rng.permutation(len(seeds)) for _ in range(repeats - 1)]]
    sequence = np.concatenate(phases)
    ends = np.cumsum([len(phase) for phase in phases])
    budget = n // 10
    print(dataset, 'rows / queries / cohorts / budget / phase lengths',
          n, len(seeds), len(cohort_order), budget, [len(phase) for phase in phases],
          'rough / singleton build seconds', np.round([rough_seconds, full_seconds], 5).tolist(), flush=True)
    initial_states = {'rough': (rough, rough_seconds), 'full': (full, full_seconds)}
    coupling = 0.
    policies = ('rough', 'seeds', 'eager', 'twice', 'full')
    if shift:
        start = perf_counter()
        _, _, coupling, cut, _, _ = spectral_floor(lap, spectrum, vectors, RANK)
        depth = min(32, int(TIME * (2 - cut) / np.log(2 / cut)))
        eta = np.exp(-TIME * cut) * row_norms(lap, basis, cut, coupling, depth)
        initial_states['euler'] = eta, perf_counter() - start
        policies = (*policies, 'euler')
    for policy in policies:
        initial, startup = initial_states.get(policy, initial_states['rough'])
        stages, online, updates, nodes, build = run(
            policy, features, initial, measure_rows, graph, seeds, basis, discount,
            allowance, pages, groups, sequence, startup, budget, coupling)
        accepted, first, first_group = stages.T
        totals = [int(batch.sum()) for batch in np.split(accepted, ends[:-1])]
        cumulative = build + np.cumsum(online + updates)
        print(dataset, policy, 'early by pass', totals, 'initial cohort / later distinct views / repeated',
              [[int(accepted[mask].sum()), int(mask.sum())] for mask in (first_group, first & ~first_group, ~first)],
              'refined', nodes, 'startup / query / updates / total seconds',
              np.round([build, online.sum(), updates.sum(), cumulative[-1]], 5).tolist(),
              'total seconds after each pass', np.round(cumulative[ends - 1], 5).tolist(),
              'P95 query ms', round(float(np.quantile(online, .95) * 1e3), 5), 'wrong 0', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, action='append', required=True)
    parser.add_argument('--passes', choices=(3, 6), default=6, type=int)
    parser.add_argument('--shift', action='store_true')
    args = parser.parse_args()
    for name in args.dataset:
        audit(name, args.passes, args.shift)
