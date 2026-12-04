"""Check polar-corrected residual certificates and nonnegative heat probes."""
from argparse import ArgumentParser
from decimal import Decimal, localcontext
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from graph_competitiveness_audit import working_set_mib
from graph_hierarchical_audit import project
from graph_natural_scale_audit import image_prefix
from graph_regional_audit import (
    K, ROUNDING_SLACK, TIME, Chebyshev, polynomial_page, query_groups,
    regional_page, row_norms, slow_modes, spectral_floor, world,
)
from graph_residual_audit import (
    RANK, diagonal_page, heat_block, polynomial_diagonal, prepare_regions,
)
from graph_retrieval_shift_audit import normalized_graph, query_seeds


def gamma(terms):
    u = np.finfo(np.float64).eps / 2
    if terms * u >= .5:
        raise ValueError('binary64 roundoff bound exceeds the supported range')
    return terms * u / (1. - terms * u)


def polar_allowance(lap, basis, eig, operator_norm=2.):
    """Upper bound heat perturbation without assuming stored Ritz vectors are orthogonal."""
    rows, cols = basis.shape
    gram = basis.T @ basis
    # Frobenius upper bounds use absolute inputs and the standard rounded-dot model.
    gram_round = gamma(rows + 4) * np.linalg.norm(np.abs(basis).T @ np.abs(basis), 'fro')
    delta = (np.linalg.norm(gram - np.eye(cols), 'fro') + gram_round) * (1. + gamma(rows + cols + 16))
    if not 0. <= delta < .5 or np.min(eig) < 0.:
        raise ValueError('rank and nonnegative Ritz preconditions failed')
    polar = delta / (1. + np.sqrt(1. - delta))
    spectral_norm = float(np.max(np.abs(eig)))
    residual = lap @ basis - basis * eig
    max_entries = int(np.diff(lap.indptr).max())
    residual_scale = abs(lap) @ np.abs(basis) + np.abs(basis) * np.abs(eig)
    residual_norm = (np.linalg.norm(residual, 'fro')
                     + gamma(max_entries + 5) * np.linalg.norm(residual_scale, 'fro'))
    rho = 2. * (residual_norm + (operator_norm + spectral_norm) * polar)
    change = (1. + np.sqrt(1. + delta)) * polar
    heat_error = (TIME * rho + change) * (1. + gamma(rows + cols + 32)) + ROUNDING_SLACK
    return heat_error, (delta, residual_norm, polar, rho, change)


def graph_radius_bound(graph, degree):
    """Bound the absolute spectrum of the stored symmetric nonnegative graph."""
    if np.any(graph.data < 0.) or (graph - graph.T).nnz:
        raise ValueError('requires a symmetric nonnegative adjacency')
    weight = np.sqrt(np.where(degree > 0, degree, 1.))
    factor = 1. + 2 * gamma(int(np.diff(graph.indptr).max()) + 4)
    return max(1., np.nextafter(float(np.max((graph @ weight) / weight)) * factor, np.inf))


def indicator_groups(graph, panels, order, method):
    n = graph.shape[0]
    if method == 'random':
        order = np.random.default_rng(1793).permutation(n)
    if method != 'distance-two':
        group = np.empty(n, dtype=np.int32)
        group[order] = np.arange(n) % panels
        return group

    edge = graph.astype(bool).tocsr()
    edge.eliminate_zeros()
    adjacent = (edge + (edge @ edge)).tocsr()
    group = np.full(n, -1, dtype=np.int32)
    loads = np.zeros(panels, dtype=np.int32)
    cap = int(np.ceil(n / panels)) + 1
    allowed = np.empty(panels, dtype=bool)
    for index, vertex in enumerate(order):
        first, last = adjacent.indptr[vertex:vertex + 2]
        assigned = group[adjacent.indices[first:last]]
        np.less(loads, cap, out=allowed)
        allowed[assigned[assigned >= 0]] = False
        wish = index % panels
        if allowed[wish]:
            chosen = wish
        elif allowed.any():
            chosen = int(np.flatnonzero(allowed)[0])
        else:
            # Coloring is a tightness heuristic; collisions preserve the upper bound.
            chosen = int(np.argmin(loads))
        group[vertex] = chosen
        loads[chosen] += 1
    return group


def far_pairs(graph, features, order):
    """Match weakly coupled pairs using only the existing gallery spectrum."""
    size = len(order) // 2
    left, right = order[:size], order[size:2 * size]
    _, components = connected_components(graph)
    left = left[np.argsort(-np.linalg.norm(features[left], axis=1), kind='stable')]
    matching = np.empty(size, dtype=np.int32)
    remaining = right.copy()
    for first in range(0, size, 128):
        last = min(first + 128, size)
        indices = left[first:last]
        predicted = features[indices] @ features[remaining].T
        predicted[components[indices, None] != components[remaining][None, :]] -= 10.
        taken = np.zeros(len(remaining), dtype=bool)
        for i, scores in enumerate(predicted):
            scores[taken] = np.inf
            match = int(np.argmin(scores))
            matching[first + i] = remaining[match]
            taken[match] = True
        remaining = remaining[~taken]
    labels = np.empty(len(order), dtype=np.int32)
    labels[left] = np.arange(size)
    labels[matching] = np.arange(size)
    labels[order[2 * size:]] = size
    return labels, int(np.count_nonzero(components[left] != components[matching]))


def poisson_weights(scale, degree=128):
    """Rounded upper weights and geometric tail for positive heat propagation."""
    if not 0. < TIME * scale < degree + 2:
        raise ValueError('increase the degree for this spectral radius')
    with localcontext() as context:
        context.prec = 75
        t = Decimal.from_float(TIME)
        a = Decimal.from_float(scale)
        coefficient = (-t).exp()
        weights = [np.nextafter(float(coefficient), np.inf)]
        for k in range(1, degree + 1):
            coefficient = coefficient * t / k
            weights.append(np.nextafter(float(coefficient), np.inf))
        first_tail = coefficient * t / (degree + 1) * a**(degree + 1)
        tail = first_tail / (1 - t * a / (degree + 2))
    return np.asarray(weights), np.nextafter(float(tail), np.inf)


def grouped_upper(graph, groups, scale, engine):
    """One entrywise upper bound per vertex from its own group indicator."""
    n = graph.shape[0]
    counts = np.bincount(groups)
    order = np.argsort(groups, kind='stable')
    ends = np.r_[0, np.cumsum(counts)]
    if engine == 'positive':
        weights, tail = poisson_weights(scale)
        relative = 2 * gamma((len(weights) + 2) * (int(np.diff(graph.indptr).max()) + 5))
    else:
        # Scale the stored matrix so the three-term recurrence is on a contraction.
        # The adjustment below covers one division of each stored matrix entry.
        divisor = scale * (1. + 16 * np.finfo(float).eps)
        scaled = graph / divisor
        heat_scale = TIME * divisor
        weights = np.exp(heat_scale - TIME) * Chebyshev(scaled, (heat_scale,), 1e-8).coeff[:, 0]
        tail = max(0., np.exp(heat_scale - TIME) - float(weights.sum())) + ROUNDING_SLACK
    upper = np.empty(n)
    for first in range(0, len(counts), 32):
        last = min(first + 32, len(counts))
        node = order[ends[first]:ends[last]]
        column = groups[node] - first
        block = np.zeros((n, last - first))
        block[node, column] = 1.
        if engine == 'positive':
            value = weights[0] * block
            for weight in weights[1:]:
                block = graph @ block
                value += weight * block
            upper[node] = value[node, column] * (1. + relative) + tail * np.sqrt(counts[groups[node]])
        else:
            values = heat_block(scaled, weights, block)
            upper[node] = values[node, column] + tail * np.sqrt(counts[groups[node]])
    return upper, len(weights) - 1


def radius_from_probe(upper, features, allowance):
    retained = np.einsum('ij,ij->i', features, features)
    hi = upper - retained + allowance + gamma(4 * features.shape[1]) * retained
    return np.sqrt(np.maximum(0., hi))


def load_data(args):
    if args.dataset in ('roxford5k', 'rparis6k'):
        graph, lap, _, seeds, labels, degree = world(args.dataset)
        return graph, lap, seeds, query_groups(labels), degree, None
    index = image_prefix(args.gallery, 10_000_000, args.size)
    queries = image_prefix(args.queries, 100_000, 70)
    graph, degree = normalized_graph(index)
    graph = ((graph + graph.T) * .5).tocsr()
    graph.eliminate_zeros()
    lap = sparse.eye(args.size, format='csr') - graph
    _, seeds, _ = query_seeds(index, queries)
    return graph, lap, seeds, np.arange(len(seeds)), degree, index


def run_scale(args, graph, degree, index):
    rows = np.linspace(0, graph.shape[0] - 1, 128, dtype=np.intp)
    scale = graph_radius_bound(graph, degree)
    coef = Chebyshev(graph, (TIME,), 1e-8).coeff[:, 0]
    start = perf_counter()
    exact = polynomial_diagonal(graph, coef, rows)
    sample_seconds = perf_counter() - start
    print('100k reference diagonal sample seconds and peak', round(sample_seconds, 4), working_set_mib(), flush=True)
    # The order derives from gallery geometry alone. This needs no Ritz cache at scale.
    order = np.lexsort((index[:, 1], index[:, 0]))
    for kind, panels in (('random', 256), ('distance-two', 256)):
        start = perf_counter()
        groups = indicator_groups(graph, panels, order, kind)
        partition_seconds = perf_counter() - start
        start = perf_counter()
        estimate, degree = grouped_upper(graph, groups, scale, 'chebyshev')
        elapsed = perf_counter() - start
        excess = estimate[rows] - exact
        assert excess.min() >= -2e-8
        print('100k', kind, panels, 'partition / propagation seconds',
              np.round([partition_seconds, elapsed], 5).tolist(), 'degree', degree,
              'sample true median / excess median / excess p95',
              np.round([np.median(exact), np.median(excess), np.quantile(excess, .95)], 8).tolist(),
              'working set / peak MiB', working_set_mib(), flush=True)


def run_full(args, graph, lap, seeds, groups, graph_degree):
    n = graph.shape[0]
    scale = graph_radius_bound(graph, graph_degree)
    start = perf_counter()
    eigen, modes, _ = slow_modes(lap, RANK + 1)
    eig, basis, coupling, cut, dense_time, _ = spectral_floor(lap, eigen, modes, RANK)
    allowance, terms = polar_allowance(lap, basis, eig, 1. + scale)
    allowance *= np.exp(TIME * (scale - 1.))
    print(args.dataset, 'spectrum seconds / dense Euler check ms / S upper / polar heat allowance',
          round(perf_counter() - start, 5), round(dense_time, 5), scale, allowance,
          'polar diagnostics', [float(value) for value in terms], flush=True)
    discount = np.exp(-.5 * TIME * eig)
    features = np.ascontiguousarray(basis * discount)
    start = perf_counter()
    depth = min(32, int(TIME * (2 - cut) / np.log(2 / cut)))
    eta = np.exp(-TIME * cut) * row_norms(lap, basis, cut, coupling, depth)
    euler_regions, euler_blocks = prepare_regions(features, eta)
    euler_seconds = perf_counter() - start
    start = perf_counter()
    coefficients = Chebyshev(graph, (TIME,), 1e-8).coeff[:, 0]
    exact_diag = polynomial_diagonal(graph, coefficients, np.arange(n))
    singleton_upper = exact_diag + max(0., 1. - coefficients.sum()) + ROUNDING_SLACK
    singleton = radius_from_probe(singleton_upper, features, allowance)
    singleton_seconds = perf_counter() - start
    diagnostics = {'singleton': (singleton, singleton_seconds)}
    methods = ([('far-pairs', (n + 1) // 2, 'chebyshev')] if args.pair_pilot else
               [('random', 256, 'chebyshev'), ('spectral', 256, 'chebyshev'),
                ('distance-two', 256, 'chebyshev'), ('distance-two', 1024, 'chebyshev'),
                ('distance-two', 1024, 'positive')])
    for kind, panels, engine in methods:
        start = perf_counter()
        if kind == 'far-pairs':
            assignment, disconnected = far_pairs(graph, features, euler_regions.order)
            print(args.dataset, kind, 'pairs across disconnected components', disconnected, flush=True)
        else:
            assignment = indicator_groups(graph, panels, euler_regions.order, kind)
        upper, order = grouped_upper(graph, assignment, scale, engine)
        roots = radius_from_probe(upper, features, allowance)
        seconds = perf_counter() - start
        name = f'{kind}-{panels}-{engine}'
        diagnostics[name] = (roots, seconds)
        excess = upper - exact_diag
        assert excess.min() >= -2e-8
        print(args.dataset, name, 'seconds / degree / used groups / excess p50,p95 / singleton median residual',
              round(seconds, 5), order, int(np.unique(assignment).size),
              np.round(np.quantile(excess, (.5, .95)), 9).tolist(),
              round(float(np.median(singleton**2)), 9), flush=True)

    ref = Chebyshev(graph, (TIME,), 5e-13)
    truth = np.column_stack([ref.apply(seed)[:, 0] for seed in seeds]).T
    pages = np.argsort(-truth, axis=1, kind='stable')[:, :K + 1]
    unique = truth[np.arange(len(seeds)), pages[:, K - 1]] - truth[np.arange(len(seeds)), pages[:, K]] > 2e-10
    ordered_groups = np.random.default_rng(2849).permutation(np.unique(groups))
    is_calibration = np.isin(groups, ordered_groups[:max(1, len(ordered_groups) // 3)])
    methods = ('euler', *diagnostics)
    layouts = {name: prepare_regions(features, roots) for name, (roots, _) in diagnostics.items()}
    print(args.dataset, 'split calibration / held-out; untied',
          int(is_calibration.sum()), int((~is_calibration).sum()), int(unique.sum()),
          'offline euler / singleton seconds excluding shared costs', euler_seconds, singleton_seconds, flush=True)
    early = {name: np.zeros(len(seeds), dtype=bool) for name in methods}
    times = {name: np.empty((3, len(seeds))) for name in methods}
    cache = []
    for i, seed in enumerate(seeds):
        coeff, unresolved, slack = project(seed, basis, discount, coupling)
        cache.append((coeff, unresolved, slack))
        raw = features @ coeff
        support = np.flatnonzero(seed)
        for name, (roots, _) in diagnostics.items():
            bound = roots * (roots[support] @ np.abs(seed[support])) + allowance * np.linalg.norm(seed) + ROUNDING_SLACK
            assert np.all(np.abs(truth[i] - raw) <= bound + 2e-12), (args.dataset, name, i)
    rng = np.random.default_rng(69352)
    for rep in range(3):
        for i in rng.permutation(len(seeds)):
            seed = seeds[i]
            coeff, unresolved, slack = cache[i]
            for name in rng.permutation(methods):
                start = perf_counter()
                if name == 'euler':
                    page = regional_page(features, eta, euler_regions, coeff, unresolved, slack,
                                         packed=euler_blocks)[0]
                else:
                    roots, _ = diagnostics[name]
                    plan, packed = layouts[name]
                    page = diagonal_page(features, roots, plan, packed, seed, coeff,
                                         allowance * np.linalg.norm(seed) + ROUNDING_SLACK)
                early[name][i] = page is not None
                if page is None:
                    page = polynomial_page(graph, seed, TIME)[0]
                times[name][rep, i] = 1e3 * (perf_counter() - start)
                assert np.min(truth[i, page]) >= truth[i, pages[i, K - 1]] - 2e-10
                if unique[i]:
                    np.testing.assert_array_equal(np.sort(page), np.sort(pages[i, :K]))
    # Select only between the two deployed, single-array certificate families.
    chosen = max(('euler', 'singleton'), key=lambda name: int(early[name][is_calibration].sum()))
    print(args.dataset, 'selected on calibration, ties favor Euler:', chosen, flush=True)
    for name in methods:
        values = times[name]
        print(args.dataset, name, 'calibration/heldout/total passes',
              [int(early[name][is_calibration].sum()), int(early[name][~is_calibration].sum()), int(early[name].sum())],
              'heldout mean / all mean/P95 ms',
              np.round([values[:, ~is_calibration].mean(), values.mean(), np.quantile(values, .95)], 6).tolist(), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('roxford5k', 'rparis6k', 'yfcc'), required=True)
    parser.add_argument('--size', type=int, choices=(10_000, 100_000), default=10_000)
    parser.add_argument('--gallery', type=Path)
    parser.add_argument('--queries', type=Path)
    parser.add_argument('--pair-pilot', action='store_true')
    args = parser.parse_args()
    if args.dataset == 'yfcc' and not (args.gallery and args.queries):
        parser.error('YFCC requires both feature prefix paths')
    start = perf_counter()
    graph, lap, seeds, groups, degree, index = load_data(args)
    print(args.dataset, graph.shape[0], 'world seconds / nnz', round(perf_counter() - start, 4), graph.nnz, flush=True)
    if graph.shape[0] == 100_000:
        run_scale(args, graph, degree, index)
    else:
        run_full(args, graph, lap, seeds, groups, degree)
