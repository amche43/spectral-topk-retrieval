"""Audit causal transfer to distinct RevisitOP query photos with frozen test snapshots."""
from argparse import ArgumentParser
from time import perf_counter

import numpy as np

from graph_diagonal_probe_audit import graph_radius_bound, grouped_upper, indicator_groups, polar_allowance, radius_from_probe
from graph_hierarchical_audit import project
from graph_lazy_diagonal_audit import DiagonalIndex, proposed_rows, run
from graph_regional_audit import K, ROUNDING_SLACK, TIME, Chebyshev, DATASETS, polynomial_page, query_groups, slow_modes, world
from graph_residual_audit import RANK, polynomial_diagonal, prepare_regions


def open_request(state, seed, basis, discount, allowance, graph, target):
    start = perf_counter()
    coeff, _, _ = project(seed, basis, discount, 0.)
    slack = allowance * np.linalg.norm(seed) + ROUNDING_SLACK
    result = state.search(seed, coeff, slack)
    accepted = result is not None
    if not accepted:
        result = polynomial_page(graph, seed, TIME)[0]
    seconds = perf_counter() - start
    np.testing.assert_array_equal(np.sort(result), target)
    return accepted, seconds, coeff, result


def audit(dataset):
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
    diagonal, _ = grouped_upper(graph, partition, scale, 'chebyshev')
    rough = radius_from_probe(diagonal, features, allowance)
    rough_time = perf_counter() - start
    weights = Chebyshev(graph, (TIME,), 1e-8).coeff[:, 0]
    tail = max(0., 1. - weights.sum()) + ROUNDING_SLACK

    def measure_rows(ids):
        upper = polynomial_diagonal(graph, weights, ids) + tail
        return radius_from_probe(upper, features[ids], allowance)

    start = perf_counter()
    fine = measure_rows(np.arange(n))
    full_time = perf_counter() - start
    reference = Chebyshev(graph, (TIME,), 5e-13)
    targets = np.asarray([np.sort(np.argsort(-reference.apply(seed)[:, 0], kind='stable')[:K]) for seed in seeds])
    groups = query_groups(labels)
    rng = np.random.default_rng(78981)
    cohorts = {g: rng.permutation(np.flatnonzero(groups == g)) for g in np.unique(groups)}
    folds = {g: np.array_split(cohort, 2) for g, cohort in cohorts.items() if len(cohort) >= 2}
    # Every eligible input photo is tested once. Across folds the roles are exchanged in a fresh state.
    outcomes = {name: [] for name in ('cold', 'related', 'unrelated', 'matched-related', 'matched-unrelated', 'full')}
    budgets = {'related': [], 'unrelated': []}
    group_order = []
    starts = []

    def warm(query_ids):
        start = perf_counter()
        index = DiagonalIndex(features, rough)
        chosen = np.zeros(n, dtype=bool)
        rows, bounds = [], []
        for query in query_ids:
            accepted, _, coeff, result = open_request(index, seeds[query], basis, discount, allowance, graph, targets[query])
            if not accepted:
                ids = proposed_rows(index, seeds[query], coeff, result, chosen, True, 24)
                if len(ids):
                    refined = measure_rows(ids)
                    index.tighten(ids, refined)
                    chosen[ids] = True
                    rows.extend(ids.tolist())
                    bounds.extend(refined.tolist())
        return index, np.asarray(rows, dtype=np.intp), np.asarray(bounds), perf_counter() - start

    for held in (0, 1):
        for group, halves in folds.items():
            test = halves[held]
            donors = halves[1 - held]
            external = np.concatenate([parts[1 - held] for gid, parts in folds.items() if gid != group])
            other = rng.choice(external, size=len(donors), replace=False)
            assert not np.intersect1d(test, np.r_[donors, other]).size
            target_support = np.flatnonzero(np.any(seeds[test] != 0, axis=0))
            related, rel_ids, rel_bounds, rel_time = warm(donors)
            unrelated, unrel_ids, unrel_bounds, unrel_time = warm(other)
            matched = min(len(rel_ids), len(unrel_ids))
            matched_related = DiagonalIndex(features, rough)
            matched_unrelated = DiagonalIndex(features, rough)
            matched_related.tighten(rel_ids[:matched], rel_bounds[:matched])
            matched_unrelated.tighten(unrel_ids[:matched], unrel_bounds[:matched])
            states = {'cold': DiagonalIndex(features, rough), 'related': related, 'unrelated': unrelated,
                      'matched-related': matched_related, 'matched-unrelated': matched_unrelated,
                      'full': DiagonalIndex(features, fine)}
            starts.append((len(donors), len(rel_ids), rel_time, len(unrel_ids), unrel_time, matched))
            for name, ids in (('related', rel_ids), ('unrelated', unrel_ids)):
                budgets[name].append([len(np.intersect1d(target_support, ids)), len(target_support)])
            for query in test:
                group_order.append(group)
                for name in rng.permutation(tuple(states)):
                    accepted, seconds, _, _ = open_request(states[name], seeds[query], basis, discount,
                                                           allowance, graph, targets[query])
                    outcomes[name].append((accepted, seconds))

    cold = np.asarray(outcomes['cold'])[:, 0]
    group_order = np.asarray(group_order)
    totals = np.bincount(group_order)
    existing = np.flatnonzero(totals)
    bootstrap = rng.choice(existing, size=(6000, len(existing)), replace=True)
    print(dataset, 'test photos / eligible cohorts / held-out query ids unique', len(cold), len(folds), True,
          'rough/full offline seconds', np.round([rough_time, full_time], 5).tolist(), flush=True)
    print(dataset, 'warm donors / related rows and sec / unrelated rows and sec / matched rows per fold-cohort mean',
          np.round(np.asarray(starts).mean(axis=0), 5).tolist(), flush=True)
    for name, observations in outcomes.items():
        early, time = np.asarray(observations).T
        contrast = np.bincount(group_order, weights=early - cold)
        interval = contrast[bootstrap].sum(axis=1) / totals[bootstrap].sum(axis=1)
        print(dataset, name, 'accepted / wrong / mean and P95 ms / cold paired difference 95% pp',
              int(early.sum()), 0, np.round(1e3 * np.array([time.mean(), np.quantile(time, .95)]), 5).tolist(),
              np.round(100. * np.quantile(interval, (.025, .975)), 3).tolist(), flush=True)
    for name in ('related', 'unrelated'):
        covered, total = np.asarray(budgets[name]).sum(axis=0)
        print(dataset, name, 'future seed coverage', int(covered), int(total), flush=True)
    # One-pass traffic has no photo reuse. Both orders evaluate the same distinct inputs exactly once.
    pool = [rows.copy().tolist() for rows in cohorts.values()]
    alternating = [rows[i] for i in range(max(map(len, pool))) for rows in pool if i < len(rows)]
    for name, order in (('interleaved', alternating), ('random', rng.permutation(len(seeds)))):
        assert len(np.unique(order)) == len(seeds)
        stages, seconds, updates, count, start = run('eager', features, rough, measure_rows, graph,
                                                     seeds, basis, discount, allowance, targets,
                                                     groups, order, rough_time, n // 10)
        print(dataset, name, 'accepted / total / wrong / refined / startup+queries+updates seconds and P95 ms',
              int(stages[:, 0].sum()), len(order), 0, count,
              round(float(start + seconds.sum() + updates.sum()), 5),
              round(float(1e3 * np.quantile(seconds, .95)), 5), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, action='append', required=True)
    args = parser.parse_args()
    for dataset in args.dataset:
        audit(dataset)
