"""Locate certificate slack and test a sparse-seed heat-energy bound."""
from argparse import ArgumentParser
from time import perf_counter

import numpy as np

from graph_hierarchical_audit import project
from graph_regional_audit import (
    K, ROUNDING_SLACK, TIME, Chebyshev, DATASETS, partition_regions,
    polynomial_page, query_groups, regional_page, row_norms, slow_modes, spectral_floor, world,
)
from graph_competitiveness_audit import working_set_mib


RANK = 192
PAIR_WIDTH = 8


def heat_block(graph, coefficients, seed):
    older = seed
    current = graph @ older
    heat = coefficients[0] * older + coefficients[1] * current
    for weight in coefficients[2:]:
        older, current = current, 2 * (graph @ current) - older
        heat += weight * current
    return heat


def polynomial_diagonal(graph, coefficients, rows):
    diagonal = np.empty(len(rows))
    for begin in range(0, len(rows), 64):
        end = min(begin + 64, len(rows))
        selected = rows[begin:end]
        diagonal_index = selected, np.arange(end - begin)
        older = np.zeros((graph.shape[0], end - begin))
        older[diagonal_index] = 1.
        current = graph @ older
        values = coefficients[0] + coefficients[1] * current[diagonal_index]
        for weight in coefficients[2:]:
            older, current = current, 2 * (graph @ current) - older
            values += weight * current[diagonal_index]
        diagonal[begin:end] = values
    return diagonal


def compact_heat_diagonal(graph, features, coupling, tolerance=1e-8):
    """Upper bound sqrt(diag(K)) using only the heat kernel diagonal."""
    coefficients = Chebyshev(graph, (TIME,), tolerance).coeff[:, 0]
    polynomial_error = max(0., 1. - coefficients.sum()) + ROUNDING_SLACK
    diagonal = polynomial_diagonal(graph, coefficients, np.arange(len(features)))
    retained = np.einsum('ij,ij->i', features, features)
    upper = diagonal - retained + polynomial_error + TIME * coupling
    return np.sqrt(np.maximum(upper, 0.)), len(coefficients) - 1


def prepare_regions(features, diagonal):
    regions = partition_regions(features, diagonal, 128)
    return regions, (np.ascontiguousarray(features[regions.order]), diagonal[regions.order])


def diagonal_page(features, diagonal, regions, packed, seed, coeff, slack):
    ids = np.flatnonzero(seed)
    radius = float(diagonal[ids] @ np.abs(seed[ids]))
    return regional_page(features, diagonal, regions, coeff, radius, slack, packed=packed)[0]


class HeatEnergy:
    def __init__(self, graph, basis, coupling, width=PAIR_WIDTH):
        """Cache upper bounds on the complement heat diagonal and local seed pairs."""
        n = basis.shape[0]
        residual_slack = TIME * coupling + ROUNDING_SLACK
        diagonal = np.empty(n)
        exact_rows = np.empty(n)
        neighbors = np.full((n, width), -1, dtype=np.int32)
        pair_upper = np.zeros((n, width))
        coeff = Chebyshev(graph, (TIME,), 5e-13).coeff[:, 0]
        for begin in range(0, n, 64):
            end = min(begin + 64, n)
            indices = np.arange(begin, end)
            residual = np.ascontiguousarray(-(basis @ basis[begin:end].T))
            residual[indices, indices - begin] += 1.
            evaluated = heat_block(graph, coeff, residual)
            evaluated -= basis @ (basis.T @ evaluated)
            diagonal[begin:end] = evaluated[indices, indices - begin]
            exact_rows[begin:end] = np.linalg.norm(evaluated, axis=0)
            for j, row in enumerate(indices):
                lo, hi = graph.indptr[row:row + 2]
                order = np.argsort(-graph.data[lo:hi], kind='stable')[:width]
                near = graph.indices[lo:hi][order]
                neighbors[row, :len(near)] = near
                pair_upper[row, :len(near)] = evaluated[near, j] + residual_slack
        self.diagonal = np.sqrt(np.maximum(diagonal + residual_slack, 0.))
        self.exact_rows = exact_rows
        self.neighbors = neighbors
        self.pair_upper = pair_upper

    def radius(self, query, use_pairs):
        ids = np.flatnonzero(query)
        values = query[ids]
        roots = self.diagonal[ids]
        absolute = np.abs(values)
        if not use_pairs:
            return float(roots @ absolute)
        # Stored off-diagonal entries bound the signed element from above.
        # Signed inputs require absolute diagonal bounds for unknown/lower sides.
        if np.any(values < 0):
            return float(roots @ absolute)
        bounds = np.outer(roots, roots)
        neighbors = self.neighbors[ids]
        pos, other, slot = np.nonzero(neighbors[:, None, :] == ids[None, :, None])
        improved = np.minimum(bounds[pos, other], self.pair_upper[ids[pos], slot])
        np.minimum.at(bounds, (pos, other), improved)
        np.minimum.at(bounds, (other, pos), improved)
        return np.sqrt(max(0., float(values @ bounds @ values)) + ROUNDING_SLACK * (absolute.sum() ** 2))


def margins(scores, radius, top, outside):
    lo = (scores[top] - radius[top]).min()
    hi = (scores[outside] + radius[outside]).max()
    return float(lo - hi)


def setup(dataset):
    graph, lap, _, sources, labels, _ = world(dataset)
    eigen, modes, _ = slow_modes(lap, RANK + 1)
    eig, basis, coupling, cut, _, _ = spectral_floor(lap, eigen, modes, RANK)
    depth = min(32, int(TIME * (2 - cut) / np.log(2 / cut)))
    assert depth >= 0 and depth * np.log(2 / cut) <= TIME * (2 - cut)
    start = perf_counter()
    eta = np.exp(-TIME * cut) * row_norms(lap, basis, cut, coupling, depth)
    old_build = perf_counter() - start
    start = perf_counter()
    energy = HeatEnergy(graph, basis, coupling)
    print(dataset, 'Euler and heat diagonal+pair build seconds',
          np.round([old_build, perf_counter() - start], 4).tolist(), 'cut / depth', cut, depth,
          'equivalent replacement diagonal bytes / optional pair bytes',
          energy.diagonal.nbytes, energy.neighbors.nbytes + energy.pair_upper.nbytes, flush=True)
    discount = np.exp(-.5 * TIME * eig)
    features = np.ascontiguousarray(basis * discount)
    return graph, sources, labels, basis, coupling, cut, eta, energy, discount, features


def audit(dataset, repeats):
    graph, sources, labels, basis, coupling, cut, eta, energy, discount, features = setup(dataset)
    reference = Chebyshev(graph, (TIME,), 5e-13)
    nodes = len(features)
    flat = partition_regions(features, eta, 128)
    heat = partition_regions(features, energy.diagonal, 128)
    assert np.array_equal(flat.order, heat.order)
    packed_features = np.ascontiguousarray(features[flat.order])
    packed_flat = packed_features, eta[flat.order]
    packed_heat = packed_features, energy.diagonal[heat.order]
    names = ('actual-error', 'exact-cauchy', 'exact-cauchy-plus-slack', 'euler-no-slack',
             'current', 'uniform-cut', 'ideal-heat-energy', 'heat-diagonal', 'heat-pairs')
    safe = {'exact-cauchy-plus-slack', 'current', 'heat-diagonal', 'heat-pairs'}
    looseness = {name: [] for name in names}
    true_pages = []
    raw_hits = 0
    for seed in sources:
        actual = reference.apply(seed)[:, 0]
        order = np.argsort(-actual, kind='stable')
        top, outside = order[:K], order[K:]
        true_pages.append(np.sort(top))
        gap = float(actual[order[K - 1]] - actual[order[K]])
        coeff, unresolved, slack = project(seed, basis, discount, coupling)
        approx = features @ coeff
        errors = np.abs(actual - approx)
        raw_hits += np.array_equal(np.sort(np.argsort(-approx, kind='stable')[:K]), np.sort(top))
        projected = seed - basis @ (basis.T @ seed)
        full_energy = np.sqrt(max(0., float(projected @ reference.apply(projected)[:, 0])))
        radii = (
            errors + ROUNDING_SLACK,
            energy.exact_rows * unresolved,
            energy.exact_rows * unresolved + 2 * slack,
            eta * unresolved,
            eta * unresolved + slack,
            np.full(nodes, np.exp(-TIME * cut) * unresolved + slack),
            energy.diagonal * full_energy + slack,
            energy.diagonal * energy.radius(seed, False) + slack,
            energy.diagonal * energy.radius(seed, True) + slack,
        )
        for name, radius in zip(names, radii):
            if name in safe:
                assert np.all(errors <= radius + 2e-12), (dataset, name, float((errors - radius).max()))
            margin = margins(approx, radius, top, outside)
            boundary_scale = (radius[order[K - 1]] + radius[order[K]]) / gap
            looseness[name].append((margin, boundary_scale))
    print(dataset, 'raw correct', raw_hits, 'queries', len(sources), flush=True)
    old_fail = np.array(looseness['current'])[:, 0] <= 0
    for name, result in looseness.items():
        values = np.asarray(result)
        ratios = values[old_fail, 1] if old_fail.any() else values[:, 1]
        print(dataset, name, 'accepted / old failures recovered / median radius-sum-to-gap on old failures',
              [int(np.count_nonzero(values[:, 0] > 0)), int(np.count_nonzero((values[:, 0] > 0) & old_fail)),
               round(float(np.median(ratios)), 5)], flush=True)

    methods = ('regional', 'regional+diagonal', 'regional+pairs')
    times = np.empty((len(methods), repeats, len(sources)))
    accepted = np.zeros((len(methods), len(sources)), dtype=bool)
    conditioned = np.zeros_like(times)
    fallback = np.zeros_like(times)
    rng = np.random.default_rng(2499)
    for rep in range(repeats):
        for query in rng.permutation(len(sources)):
            seed = sources[query]
            for method in rng.permutation(len(methods)):
                start = perf_counter()
                coeff, unresolved, slack = project(seed, basis, discount, coupling)
                page, _ = regional_page(features, eta, flat, coeff, unresolved, slack, packed=packed_flat)
                if method and page is None:
                    refine = perf_counter()
                    radius = energy.radius(seed, use_pairs=method == 2)
                    page, _ = regional_page(features, energy.diagonal, heat, coeff, radius, slack, packed=packed_heat)
                    conditioned[method, rep, query] = 1e3 * (perf_counter() - refine)
                accepted[method, query] = page is not None
                if page is None:
                    back = perf_counter()
                    page = polynomial_page(graph, seed, TIME)[0]
                    fallback[method, rep, query] = 1e3 * (perf_counter() - back)
                times[method, rep, query] = 1e3 * (perf_counter() - start)
                np.testing.assert_array_equal(np.sort(page), true_pages[query])
    groups = query_groups(labels)
    counts = np.bincount(groups)
    samples = rng.integers(0, len(counts), (5000, len(counts)))
    for method, name in enumerate(methods):
        saved = (times[0] - times[method]).mean(axis=0)
        sums = np.bincount(groups, weights=saved)
        intervals = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
        print(dataset, name, 'accepted / wrong', int(accepted[method].sum()), 0,
              'mean/P95/P99 ms', np.round([times[method].mean(), *np.quantile(times[method], (.95, .99))], 5).tolist(),
              'mean added check / fallback ms', np.round([conditioned[method].mean(), fallback[method].mean()], 5).tolist(),
              'mean saved / grouped 95% interval ms',
              [round(float(saved.mean()), 5), np.round(np.quantile(intervals, (.025, .975)), 5).tolist()], flush=True)


def diagonal_only_audit(dataset):
    """Build and verify the compact certificate without a spectral-floor check."""
    graph, lap, _, sources, _, _ = world(dataset)
    start = perf_counter()
    eigen, modes, _ = slow_modes(lap, RANK + 1)
    basis = np.asfortranarray(modes[:, :RANK])
    eig = eigen[:RANK]
    coupling = 2 * np.linalg.norm(lap @ basis - basis * eig, 'fro') + ROUNDING_SLACK
    discount = np.exp(-.5 * TIME * eig)
    features = np.ascontiguousarray(basis * discount)
    spectral_seconds = perf_counter() - start
    start = perf_counter()
    diagonal, degree = compact_heat_diagonal(graph, features, coupling)
    regions, packed = prepare_regions(features, diagonal)
    print(dataset, 'without inertia: spectral seconds / diagonal+layout seconds / degree / coupling',
          [round(spectral_seconds, 5), round(perf_counter() - start, 5), degree, float(coupling)],
          'process RSS / peak MiB', working_set_mib(), flush=True)
    reference = Chebyshev(graph, (TIME,), 5e-13)
    early = 0
    for seed in sources:
        coeff, _, slack = project(seed, basis, discount, coupling)
        true = reference.apply(seed)[:, 0]
        active = np.flatnonzero(seed)
        factor = float(diagonal[active] @ np.abs(seed[active]))
        assert np.all(np.abs(true - features @ coeff) <= diagonal * factor + slack + 2e-12)
        page = diagonal_page(features, diagonal, regions, packed, seed, coeff, slack)
        early += page is not None
        if page is None:
            page = polynomial_page(graph, seed, TIME)[0]
        np.testing.assert_array_equal(np.sort(page), np.sort(np.argsort(-true, kind='stable')[:K]))
    print(dataset, 'without inertia: accepted / wrong / queries', early, 0, len(sources), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, action='append')
    parser.add_argument('--repeats', type=int, choices=(3, 5, 7), default=5)
    parser.add_argument('--diagonal-only', action='store_true')
    args = parser.parse_args()
    for dataset in args.dataset or DATASETS:
        if args.diagonal_only:
            diagonal_only_audit(dataset)
        else:
            audit(dataset, args.repeats)
