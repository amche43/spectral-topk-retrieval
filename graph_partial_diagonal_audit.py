"""Measure residual interference and calibration-guided partial diagonal construction."""
from argparse import ArgumentParser
from time import perf_counter

import numpy as np

from graph_diagonal_probe_audit import graph_radius_bound, grouped_upper, indicator_groups, polar_allowance, radius_from_probe
from graph_hierarchical_audit import project
from graph_regional_audit import K, ROUNDING_SLACK, TIME, Chebyshev, DATASETS, polynomial_page, query_groups, slow_modes, world
from graph_residual_audit import RANK, diagonal_page, heat_block, polynomial_diagonal, prepare_regions


FRACTIONS = (.05, .10, .20, .50)


def diagnose(graph, features, partitions):
    """Accumulate same-group interference without storing a dense heat kernel."""
    n = len(features)
    weights = Chebyshev(graph, (TIME,), 5e-13).coeff[:, 0]
    collected = [np.zeros((3, n)) for _ in partitions]
    for begin in range(0, n, 64):
        rows = np.arange(begin, min(begin + 64, n))
        column = np.arange(len(rows))
        unit = np.zeros((n, len(rows)))
        unit[rows, column] = 1.
        heat = heat_block(graph, weights, unit)
        residual = heat - features @ features[rows].T
        for assignment, totals in zip(partitions, collected):
            same = assignment[:, None] == assignment[rows][None, :]
            same[rows, column] = False
            totals[0, rows] = np.sum(heat, axis=0, where=same)
            totals[1, rows] = np.sum(np.abs(residual), axis=0, where=same)
            totals[2, rows] = np.sum(residual, axis=0, where=same)
    return collected


def local_oracle(scores, truth_top, active, weights, coarse, fine, common):
    """Smallest mandatory refinement at any strict interval separator, with seeds fixed fine."""
    inside = np.zeros(len(scores), dtype=bool)
    inside[truth_top] = True
    amplitude = float(fine[active] @ weights)
    low_fine = scores - fine * amplitude - common
    high_fine = scores + fine * amplitude + common
    lower, upper = high_fine[~inside].max(), low_fine[inside].min()
    if lower >= upper:
        return None
    original = coarse.copy()
    original[active] = fine[active]
    lo = scores - original * amplitude - common
    hi = scores + original * amplitude + common
    edges = lo[inside & (lo > lower) & (lo < upper)]
    thresholds = np.nextafter(np.r_[edges, upper], -np.inf)
    best = None
    for threshold in thresholds[thresholds > lower]:
        needed = np.flatnonzero((inside & (lo <= threshold)) | (~inside & (hi >= threshold)))
        if best is None or len(needed) < len(best):
            best = needed
    return best


def audit(dataset, repetitions, coverage_only):
    graph, lap, _, seeds, labels, degree = world(dataset)
    spectrum, modes, _ = slow_modes(lap, RANK + 1)
    eigen, basis = spectrum[:RANK], np.asfortranarray(modes[:, :RANK])
    scale = graph_radius_bound(graph, degree)
    allowance, _ = polar_allowance(lap, basis, eigen, 1. + scale)
    allowance *= np.exp(TIME * (scale - 1.))
    discount = np.exp(-.5 * TIME * eigen)
    features = np.ascontiguousarray(basis * discount)
    n = len(features)
    geometry, _ = prepare_regions(features, np.zeros(n))
    assignment = [indicator_groups(graph, count, geometry.order, 'distance-two')
                  for count in ((1024,) if coverage_only else (256, 1024))]
    start = perf_counter()
    rough_diagonal, polynomial_degree = grouped_upper(graph, assignment[-1], scale, 'chebyshev')
    rough = radius_from_probe(rough_diagonal, features, allowance)
    rough_seconds = perf_counter() - start
    coeffs = Chebyshev(graph, (TIME,), 1e-8).coeff[:, 0]
    tail = max(0., 1. - coeffs.sum()) + ROUNDING_SLACK
    start = perf_counter()
    singleton = polynomial_diagonal(graph, coeffs, np.arange(n))
    exact_roots = radius_from_probe(singleton + tail, features, allowance)
    full_seconds = perf_counter() - start
    start = perf_counter()
    diagnostic = [] if coverage_only else diagnose(graph, features, assignment)
    print(dataset, 'rough 1024 / singleton / diagnostic seconds',
          np.round([rough_seconds, full_seconds, perf_counter() - start], 5).tolist(), 'degree', polynomial_degree,
          'polar heat allowance', float(allowance), flush=True)
    reference = Chebyshev(graph, (TIME,), 5e-13)
    actual = np.stack([reference.apply(seed)[:, 0] for seed in seeds])
    pages = np.argsort(-actual, axis=1, kind='stable')[:, :K]
    prepared = [project(seed, basis, discount, 0.)[0] for seed in seeds]
    scores = np.stack([features @ coeff for coeff in prepared])
    support = [np.flatnonzero(seed) for seed in seeds]
    masses = [np.abs(seed[items]) for seed, items in zip(seeds, support)]
    common = allowance * np.linalg.norm(seeds, axis=1) + ROUNDING_SLACK
    groups = query_groups(labels)
    order = np.random.default_rng(2849).permutation(np.unique(groups))
    calibration = np.isin(groups, order[:max(1, len(order) // 3)])

    def pass_count(roots):
        factor = np.asarray([roots[items] @ mass for items, mass in zip(support, masses)])
        radii = factor[:, None] * roots + common[:, None]
        lo = np.take_along_axis(scores - radii, pages, axis=1).min(axis=1)
        hi = scores + radii
        np.put_along_axis(hi, pages, -np.inf, axis=1)
        return lo > hi.max(axis=1)

    print(dataset, 'calibration / held out', int(calibration.sum()), int((~calibration).sum()), flush=True)
    for count, (heat, residual_abs, residual_signed) in zip((256, 1024), diagnostic):
        ratios = np.quantile(np.stack([heat, residual_abs, np.abs(residual_signed), exact_roots**2]), (.5, .95), axis=1)
        # Use exact within-group cross terms solely to measure headroom, not as an index builder.
        ideal = radius_from_probe(singleton + tail + residual_abs, features, allowance)
        signed = radius_from_probe(singleton + tail + np.maximum(0., residual_signed + residual_abs), features, allowance)
        print(dataset, count, 'median/p95 heat / abs residual / abs signed residual / singleton square',
              np.round(ratios, 11).tolist(), 'negative signed interference', int(np.count_nonzero(residual_signed < 0)),
              'ideal abs surcharge passes total / held out', int(pass_count(ideal).sum()),
              int(pass_count(ideal)[~calibration].sum()), 'signed plus abs surcharge passes',
              int(pass_count(signed).sum()), flush=True)

    fine = np.minimum(rough, exact_roots)
    votes = np.zeros(n)
    fallback_votes = np.zeros(n)
    practical = np.zeros(n)
    relaxed_counts = np.full(len(seeds), n + 1, dtype=int)
    heldout_targets = []
    for i, (seed, items, weights) in enumerate(zip(seeds, support, masses)):
        if calibration[i]:
            rank = np.argsort(-scores[i], kind='stable')
            margin = rough * float(rough[items] @ weights)
            practical[items] += 4
            practical[rank[:32]] += 2
            practical[np.argsort(-(scores[i] + margin), kind='stable')[:64]] += 1
        needed = local_oracle(scores[i], pages[i], items, weights, rough, fine, common[i])
        if needed is None:
            continue
        relaxed_counts[i] = len(needed)
        if not calibration[i]:
            heldout_targets.append(np.union1d(needed, items))
        if calibration[i]:
            votes[np.union1d(needed, items)] += 1
            fallback_votes[items] += 1
            fallback_votes[np.argsort(-scores[i], kind='stable')[:32]] += 1
    if heldout_targets:
        union = np.unique(np.concatenate(heldout_targets))
        hindsight = rough.copy()
        hindsight[union] = fine[union]
        print(dataset, 'hindsight heldout union nodes / fraction / heldout passes',
              len(union), round(len(union) / n, 6), int(pass_count(hindsight)[~calibration].sum()),
              'local witness size p50/p95 including seeds',
              np.quantile([len(target) for target in heldout_targets], (.5, .95)).tolist(), flush=True)
    if coverage_only:
        return
    # Exact calibration rows identify blocking candidates; held-out queries never vote.
    preference = np.lexsort((np.arange(n), -rough, -fallback_votes, -votes))
    practical_order = np.lexsort((np.arange(n), -rough, -practical))
    random = np.random.default_rng(9833).permutation(n)
    print(dataset, 'baseline coarse / singleton passes', int(pass_count(rough).sum()), int(pass_count(fine).sum()),
          'calibration voting nonzeros', int(np.count_nonzero(votes)), flush=True)
    options = {'rough': rough, 'singleton': fine}
    for fraction in FRACTIONS:
        budget = int(fraction * n)
        selected = preference[:budget]
        start = perf_counter()
        values = polynomial_diagonal(graph, coeffs, selected)
        elapsed = perf_counter() - start
        np.testing.assert_allclose(values, singleton[selected], rtol=0, atol=2e-13)
        built = rough.copy()
        built[selected] = np.minimum(rough[selected], radius_from_probe(values + tail, features[selected], allowance))
        options[f'cal-{100*fraction:.0f}'] = built
        control = rough.copy()
        control[random[:budget]] = fine[random[:budget]]
        achieved, random_pass = pass_count(built), pass_count(control)
        online_ready = rough.copy()
        plausible = practical_order[:budget]
        online_ready[plausible] = fine[plausible]
        practical_pass = pass_count(online_ready)
        if fraction == .20:
            start = perf_counter()
            practical_diag = polynomial_diagonal(graph, coeffs, plausible)
            print(dataset, 'coarse-only selection 20% actual partial propagation seconds',
                  round(perf_counter() - start, 5), flush=True)
            np.testing.assert_allclose(practical_diag, singleton[plausible], rtol=0, atol=2e-13)
            online_ready[plausible] = np.minimum(rough[plausible], radius_from_probe(
                practical_diag + tail, features[plausible], allowance))
            options['coarse-only-20'] = online_ready
        print(dataset, 'budget / partial build extra s / fraction', budget, round(elapsed, 5), fraction,
              'heldout per-query optimistic cap (free precise seeds) / oracle-calibrated / coarse-calibrated / random',
              int(np.count_nonzero((relaxed_counts <= budget) & ~calibration)),
              int(achieved[~calibration].sum()), int(practical_pass[~calibration].sum()), int(random_pass[~calibration].sum()),
              'calibration passed', int(achieved[calibration].sum()), flush=True)

    rng = np.random.default_rng(47119)
    test = np.flatnonzero(~calibration)
    layouts = {name: prepare_regions(features, roots) for name, roots in options.items()}
    times = {name: [] for name in options}
    early = dict.fromkeys(options, 0)
    for repeat in range(repetitions):
        for i in rng.permutation(test):
            for name in rng.permutation(tuple(options)):
                roots = options[name]
                plan, packed = layouts[name]
                start = perf_counter()
                result = diagonal_page(features, roots, plan, packed, seeds[i], prepared[i], common[i])
                if result is None:
                    result = polynomial_page(graph, seeds[i], TIME)[0]
                else:
                    early[name] += repeat == 0
                times[name].append(1e3 * (perf_counter() - start))
                np.testing.assert_array_equal(np.sort(result), np.sort(pages[i]))
    for name, cost in times.items():
        print(dataset, name, 'heldout verified / wrong / mean / P95 ms',
              early[name], 0, round(float(np.mean(cost)), 5), round(float(np.quantile(cost, .95)), 5), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, action='append', required=True)
    parser.add_argument('--repeats', choices=(3, 5), type=int, default=3)
    parser.add_argument('--coverage-only', action='store_true')
    args = parser.parse_args()
    for name in args.dataset:
        audit(name, args.repeats, args.coverage_only)
