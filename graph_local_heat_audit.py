"""Compare an independent weighted HK-relax implementation on the same Top-10 task."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

from numba import njit
import numpy as np
from scipy.stats import poisson

from graph_boundary_refinement import pooled_world
from graph_frontier_audit import evaluate, mnist_graph, tail_amplification
from graph_retrieval_adaptive_audit import K, ROUNDING_SLACK, polynomial_weights
from graph_retrieval_shift_audit import Chebyshev


@njit
def separated_top(scores, weight, remainder, mask):
    """Top by current lower scores, with an outside upper bound."""
    ids = np.full(K, -1, dtype=np.int64)
    values = np.full(K, -np.inf)
    used = 0
    for i in range(len(scores)):
        value = scores[i]
        if value <= values[-1]:
            continue
        pos = min(K - 1, used)
        while pos > 0 and values[pos - 1] < value:
            values[pos] = values[pos - 1]
            ids[pos] = ids[pos - 1]
            pos -= 1
        values[pos] = value
        ids[pos] = i
        used = min(K, used + 1)
    for i in ids:
        mask[i] = True
    upper = -np.inf
    for i in range(len(scores)):
        if not mask[i]:
            upper = max(upper, scores[i] + weight[i] * remainder)
    for i in ids:
        mask[i] = False
    return ids, values[-1] - upper > 2. * ROUNDING_SLACK


@njit
def relax(indptr, indices, data, weight, ids, seed_values, time, tail, influence, relative_tolerance):
    """FIFO relaxation by Taylor degree, with a positive weighted error envelope."""
    n = len(weight)
    scores = np.zeros(n)
    cur, nxt = np.zeros(n), np.zeros(n)
    current, following = np.empty(n, np.int32), np.empty(n, np.int32)
    mask = np.zeros(n, np.bool_)
    count = len(ids)
    seed_peak = 0.
    for i in range(count):
        node = ids[i]
        current[i] = node
        cur[node] = np.exp(-time) * seed_values[i]
        seed_peak = max(seed_peak, seed_values[i] / weight[node])
    omitted = 0.
    edges = 0
    stop = len(tail) - 1
    for order in range(stop + 1):
        next_count = 0
        discarded_peak = 0.
        per_level = relative_tolerance * seed_peak / ((stop + 1) * influence[order])
        scale = time / (order + 1)
        for slot in range(count):
            node = current[slot]
            value = cur[node]
            cur[node] = 0.
            if order and value <= per_level * weight[node]:
                discarded_peak = max(discarded_peak, value / weight[node])
                continue
            scores[node] += value
            if order == stop:
                continue
            for edge in range(indptr[node], indptr[node + 1]):
                target = indices[edge]
                contribution = scale * value * data[edge]
                if contribution > 0.:
                    if nxt[target] == 0.:
                        following[next_count] = target
                        next_count += 1
                    nxt[target] += contribution
                edges += 1
        omitted += influence[order] * discarded_peak
        error = omitted + tail[order] * seed_peak
        if order % 2 == 0 or order == stop or next_count == 0:
            top, passed = separated_top(scores, weight, error, mask)
            if passed:
                return top, True, edges, scores, error
            if next_count == 0:
                return top, False, edges, scores, error
        cur, nxt = nxt, cur
        current, following = following, current
        count = next_count
    return top, False, edges, scores, error


def terms(time):
    stop = int(poisson.isf(5e-13, time))
    tail = poisson.sf(np.arange(stop + 1), time)
    influence = np.ones(stop + 1)
    for j in range(stop - 1, -1, -1):
        influence[j] += time / (j + 1) * influence[j + 1]
    return tail, influence


def audit(graph, raw_degree, seeds, time, repeats):
    weight = np.sqrt(np.where(raw_degree > 0., raw_degree, 1.))
    assert np.all(graph @ weight <= (1. + 1e-12) * weight)
    columns = graph.tocsc()
    tail, influence = terms(time)
    coeff, _ = polynomial_weights(time)
    amplification = tail_amplification(coeff)
    reference = Chebyshev(graph, (time,), 5e-13)
    points = [np.flatnonzero(q) for q in seeds]
    # Exclude JIT compilation from every online timing.
    relax(columns.indptr, columns.indices, columns.data, weight, points[0], seeds[0][points[0]],
          time, tail, influence, .0001)
    refs = [reference.apply(q)[:, 0] for q in seeds]
    pages = [np.sort(np.argsort(-s, kind='stable')[:K]) for s in refs]
    modes = ('chebyshev', 'switch', 'hk-relax-1e-3', 'hk-relax-1e-4', 'hk-no-drop')
    limits = dict(zip(modes[2:], (.001, .0001, 0.)))
    stats = {mode: [] for mode in modes}
    touches = {mode: [] for mode in modes}
    passes = {mode: 0 for mode in modes}
    rng = np.random.default_rng(427)
    for rep in range(repeats):
        for i in rng.permutation(len(seeds)):
            for mode in rng.permutation(modes):
                seed = seeds[i]
                start = perf_counter()
                if mode in limits:
                    ids, ok, edges, scores, error = relax(
                        columns.indptr, columns.indices, columns.data, weight,
                        points[i], seed[points[i]], time, tail, influence, limits[mode],
                    )
                    if not ok:
                        full = evaluate(graph, columns, seed, time, 'dense', amplification)
                        ids = full.ids
                        edges += full.edges
                else:
                    page = evaluate(graph, columns, seed, time,
                                    'dense' if mode == 'chebyshev' else mode, amplification)
                    ids, ok, edges = page.ids, page.certified, page.edges
                stats[mode].append(1000. * (perf_counter() - start))
                if mode in limits and rep == 0:
                    assert np.all(scores <= refs[i] + 2e-11)
                    assert np.all(refs[i] - scores <= weight * error + 2e-11)
                np.testing.assert_array_equal(np.sort(ids), pages[i])
                if rep == 0:
                    touches[mode].append(edges)
                    passes[mode] += int(ok)
    print('local heat nodes / t / queries / repeats', graph.shape[0], time, len(seeds), repeats, flush=True)
    for mode in modes:
        print(mode, 'mean / p50 / p95 ms',
              np.round([np.mean(stats[mode]), *np.quantile(stats[mode], (.5, .95))], 4).tolist(),
              'median edges', int(np.median(touches[mode])), 'certified', passes[mode], 'wrong 0',
              flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--mnist', type=Path)
    parser.add_argument('--times', type=float, nargs='+', choices=(4., 16., 64.), default=(4., 16.))
    parser.add_argument('--repeats', type=int, choices=(3, 5), default=3)
    args = parser.parse_args()
    if args.mnist:
        graph, seeds, degree = mnist_graph(args.mnist, 32, heldout=True, return_degree=True)
    else:
        graph, _, _, seeds, _, degree = pooled_world()
        seeds = seeds[np.random.default_rng(472).choice(len(seeds), 32, replace=False)]
    for time in args.times:
        audit(graph, degree, seeds, time, args.repeats)
