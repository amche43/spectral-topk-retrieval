"""Measure why known-correct 192-mode heat rankings still need certification."""
from argparse import ArgumentParser

import numpy as np

from graph_hierarchical_audit import project
from graph_regional_audit import (
    K, ROUNDING_SLACK, TIME, Chebyshev, DATASETS, row_norms, slow_modes,
    spectral_floor, world,
)


RANK = 192
POOL = 384


def best_indices(values, count):
    return np.argsort(-values, kind='stable')[:count]


def audit(name):
    graph, lap, _, sources, _, _ = world(name)
    eigen, modes, _ = slow_modes(lap, POOL + 1)
    eig, basis, coupling, cut, _, _ = spectral_floor(lap, eigen, modes, RANK)
    depth = min(32, int(TIME * (2 - cut) / np.log(2 / cut)))
    sensitivity = np.exp(-TIME * cut) * row_norms(lap, basis, cut, coupling, depth)
    discount = np.exp(-.5 * TIME * eig)
    features = np.ascontiguousarray(basis * discount)
    modes = np.ascontiguousarray(modes[:, :POOL])
    pool_discount = np.exp(-TIME * eigen[:POOL])
    low = np.arange(RANK)
    ref = Chebyshev(graph, (TIME,), 5e-13)
    result = {method: [] for method in ('lowest', 'energy-oracle', 'boundary-oracle', '384-modes')}
    misses = []
    for seed in sources:
        actual = ref.apply(seed)[:, 0]
        ordered = best_indices(actual, 2 * K)
        top, border = ordered[:K], ordered[K:]
        outside = np.ones(len(seed), dtype=bool)
        outside[top] = False
        coeff, unresolved, slack = project(seed, basis, discount, coupling)
        low_scores = features @ coeff
        operational = sensitivity * unresolved + slack
        accepted = (low_scores[top] - operational[top]).min() > (low_scores[outside] + operational[outside]).max()
        active = np.flatnonzero(seed)
        weights = (modes[active].T @ seed[active]) * pool_discount
        energy = best_indices(np.abs(weights), RANK)
        spread = np.ptp(modes[ordered], axis=0)
        decision = best_indices(np.abs(weights) * spread, RANK)
        exact_cut_gap = actual[top].min() - actual[border].max()
        slack_ratio = ((operational[top].max() + operational[border].max()) / exact_cut_gap)
        if not accepted:
            misses.append((exact_cut_gap, slack_ratio))
        for method, columns, scores in (
            ('lowest', low, low_scores),
            ('energy-oracle', energy, modes[:, energy] @ weights[energy]),
            ('boundary-oracle', decision, modes[:, decision] @ weights[decision]),
            ('384-modes', np.arange(POOL), modes @ weights),
        ):
            raw_correct = np.array_equal(np.sort(best_indices(scores, K)), np.sort(top))
            # Tightest retrospective symmetric interval for this exact score center.
            # The actual residual is deliberately revealed, so this is not an online checker.
            error = np.abs(actual - scores) + ROUNDING_SLACK
            perfect = (scores[top] - error[top]).min() > (scores[outside] + error[outside]).max()
            first_omitted = np.flatnonzero(~np.isin(low, columns))
            cutoff = eigen[first_omitted[0]] if len(first_omitted) else eigen[len(columns)]
            result[method].append((raw_correct, perfect, accepted, cutoff,
                                   np.sum(columns >= RANK)))
    for method, values in result.items():
        values = np.asarray(values)
        print(name, method, 'correct raw / ideal symmetric accepted / rescued from current failures',
              [int(values[:, 0].sum()), int(values[:, 1].sum()),
               int(np.count_nonzero((values[:, 1] == 1) & (values[:, 2] == 0)))],
              'current accepts', int(values[:, 2].sum()), 'out of', len(sources),
              'median first omitted Ritz / median higher modes',
              np.round(np.median(values[:, 3:], axis=0), 7).tolist(), flush=True)
    print(name, 'failed queries true boundary gap (median) / error-to-gap ratio (median)',
          np.median(misses, axis=0).tolist(), 'verified lowest cutoff', cut, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, action='append')
    args = parser.parse_args()
    for dataset in args.dataset or DATASETS:
        audit(dataset)
