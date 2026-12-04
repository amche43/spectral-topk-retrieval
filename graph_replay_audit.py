"""Measure how much existing graph-retrieval time could be recovered by avoiding replay."""
from argparse import ArgumentParser
import cProfile
from pathlib import Path
import pstats
from time import perf_counter

import numpy as np

from graph_boundary_refinement import pooled_world
from graph_frontier_audit import (
    audited_queries, evaluate, frontier_page, mnist_graph, renormalize_stress, tail_amplification,
)
from graph_retrieval_adaptive_audit import K, polynomial_weights
from graph_retrieval_shift_audit import Chebyshev


def summarize(times):
    return np.round([np.mean(times), *np.quantile(times, (.5, .95))], 4).tolist()


def audit(graph, seeds, copies, time, repeats):
    columns = graph.tocsc()
    coeff, _ = polynomial_weights(time)
    amplification = tail_amplification(coeff)
    queries = list(audited_queries(graph, seeds, copies))
    reference = Chebyshev(graph, (time,), 5e-13)
    pages = [np.sort(np.argsort(-reference.apply(seed)[:, 0], kind='stable')[:K]) for seed in queries]
    shape = (repeats, len(queries))
    switch, budget, replay = (np.empty(shape) for _ in range(3))
    rng = np.random.default_rng(377)
    for attempt in range(repeats):
        for i in rng.permutation(len(queries)):
            for method in rng.permutation(('switch', 'budget')):
                start = perf_counter()
                page = evaluate(graph, columns, queries[i], time, method, amplification)
                elapsed = 1000. * (perf_counter() - start)
                np.testing.assert_array_equal(np.sort(page.ids), pages[i])
                if method == 'switch':
                    switch[attempt, i] = elapsed
                else:
                    budget[attempt, i] = elapsed
                    replay[attempt, i] = page.replay_ms
    replayed = replay[0] > 0
    assert np.all((replay > 0) == replayed)
    zero_replay = budget - replay
    print('nodes / t / queries / repeats / replays', graph.shape[0], time, len(queries),
          repeats, int(replayed.sum()), flush=True)
    for name, values in (('switch', switch), ('budget', budget), ('zero replay counterfactual', zero_replay)):
        print(name, 'mean/p50/p95 ms', summarize(values), flush=True)
    print('replay cost averaged over all / triggered requests only ms',
          round(float(replay.mean()), 4),
          round(float(replay[:, replayed].mean()), 4) if np.any(replayed) else None, flush=True)
    print('budget minus switch by query (replay / no replay) ms',
          [round(float((budget-switch)[:, mask].mean()), 4) if mask.any() else None
           for mask in (replayed, ~replayed)], 'wrong 0', flush=True)


def budget_sweep(graph, seeds, time, repeats):
    """Compare fixed budgets on exactly the same queries in interleaved order."""
    columns = graph.tocsc()
    coeff, _ = polynomial_weights(time)
    amplification = tail_amplification(coeff)
    reference = Chebyshev(graph, (time,), 5e-13)
    pages = [np.sort(np.argsort(-reference.apply(seed)[:, 0], kind='stable')[:K]) for seed in seeds]
    fractions = (0., .025, .05, .10)
    times = {fraction: np.empty((repeats, len(seeds))) for fraction in fractions}
    replay = {fraction: np.empty(len(seeds), dtype=bool) for fraction in fractions}
    rng = np.random.default_rng(744)
    for attempt in range(repeats):
        for i in rng.permutation(len(seeds)):
            for fraction in rng.permutation(fractions):
                start = perf_counter()
                method = 'budget' if fraction else 'switch'
                page = frontier_page(graph, columns, seeds[i], time, method, amplification,
                                     budget_fraction=fraction)
                times[fraction][attempt, i] = 1000. * (perf_counter() - start)
                np.testing.assert_array_equal(np.sort(page.ids), pages[i])
                if attempt == 0:
                    replay[fraction][i] = page.replayed
    print('budget sweep nodes / t / queries / repeats', graph.shape[0], time, len(seeds),
          repeats, flush=True)
    boot = rng.integers(0, len(seeds), (5000, len(seeds)))
    for fraction in fractions:
        delta = (times[fraction] - times[0.]).mean(axis=0)
        interval = np.round(np.quantile(delta[boot].mean(axis=1), (.025, .975)), 4).tolist()
        print('budget fraction', fraction, 'mean/p50/p95 ms', summarize(times[fraction]),
              'replays', int(replay[fraction].sum()), 'paired mean difference / 95% interval ms',
              round(float(delta.mean()), 4), interval, 'wrong 0', flush=True)


def profile_budget(graph, seeds, time):
    """Report Python-profiler attribution separately from clean latency runs."""
    columns = graph.tocsc()
    coeff, _ = polynomial_weights(time)
    amplification = tail_amplification(coeff)
    for method in ('switch', 'budget'):
        capture = cProfile.Profile()
        capture.enable()
        pages = [evaluate(graph, columns, seed, time, method, amplification) for seed in seeds]
        capture.disable()
        assert all(page.certified for page in pages)
        stats = pstats.Stats(capture)
        entries = sorted(stats.stats.items(), key=lambda item: item[1][2], reverse=True)
        print('profile', method, 'time', time, 'queries', len(seeds),
              'sum of profiler self time ms', round(1000. * stats.total_tt, 3), flush=True)
        for (file, lineno, function), (_, calls, self_time, cumulative, _) in entries[:16]:
            print(Path(file).name, lineno, function, 'calls', calls, 'self/ inclusive ms',
                  [round(self_time * 1000., 3), round(cumulative * 1000., 3)], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--mnist', type=Path)
    parser.add_argument('--copies', type=int, nargs='+', choices=(1, 5, 9), default=(1, 5, 9))
    parser.add_argument('--times', type=float, nargs='+', choices=(4., 16.), default=(4., 16.))
    parser.add_argument('--queries', type=int, default=32, choices=(32, 64))
    parser.add_argument('--repeats', type=int, default=5, choices=(3, 5, 7))
    parser.add_argument('--heldout', action='store_true')
    parser.add_argument('--sweep', action='store_true')
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    if (args.heldout or args.sweep or args.profile) and not args.mnist:
        parser.error('--heldout, --sweep, and --profile require --mnist')
    if args.sweep and args.profile:
        parser.error('Run --sweep and --profile separately')
    if args.mnist:
        graph, seeds = mnist_graph(args.mnist, args.queries, heldout=args.heldout)
        print('query set', 'heldout' if args.heldout else 'original', flush=True)
        for time in args.times:
            if args.profile:
                profile_budget(graph, seeds, time)
            elif args.sweep:
                budget_sweep(graph, seeds, time, args.repeats)
            else:
                audit(graph, seeds, 1, time, args.repeats)
        return
    graph, _, _, seeds, _, degree = pooled_world()
    sample = np.random.default_rng(472).choice(len(seeds), args.queries, replace=False)
    for copies in args.copies:
        case = renormalize_stress(graph, degree, copies, 512, .08)
        for time in args.times:
            audit(case, seeds[sample], copies, time, args.repeats)


if __name__ == '__main__':
    main()
