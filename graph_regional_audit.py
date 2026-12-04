"""Test whether certified region pruning saves score calculations and time."""
from argparse import ArgumentParser
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from graph_retrieval_adaptive_audit import (
    K, ROUNDING_SLACK, polynomial_page, query_groups, row_norms, spectral_floor, world,
)
from graph_retrieval_shift_audit import Chebyshev, DATASETS, slow_modes


RANK = 192
TIME = 64.
DEPTH = 32


@dataclass
class Regions:
    order: np.ndarray
    ends: np.ndarray
    middle: np.ndarray
    reach: np.ndarray
    centers: np.ndarray
    radii: np.ndarray
    worst_error: np.ndarray

    @property
    def bytes(self):
        return sum(array.nbytes for array in (
            self.order, self.ends, self.middle, self.reach, self.centers,
            self.radii, self.worst_error,
        ))

    def nodes(self, regions):
        return np.concatenate([self.order[self.ends[index]:self.ends[index + 1]] for index in regions])


def partition_regions(features, sensitivity, leaf_size, geometry=True):
    """Split heat-weighted spectral rows deterministically without query labels."""
    def leaves(ids):
        if len(ids) <= leaf_size:
            return [ids]
        if geometry:
            points = features[ids, :24]
            axis = int(np.argmax(np.ptp(points, axis=0)))
            key = points[:, axis]
            ids = ids[np.argpartition(key, len(ids) // 2)]
        middle = len(ids) // 2
        return leaves(ids[:middle]) + leaves(ids[middle:])

    parts = leaves(np.arange(len(features), dtype=np.intp))
    lo, hi, centers, radii, error = [], [], [], [], []
    for ids in parts:
        data = features[ids]
        center = data.mean(axis=0)
        lo.append(data.min(axis=0))
        hi.append(data.max(axis=0))
        centers.append(center)
        radii.append(np.linalg.norm(data - center[None, :], axis=1).max())
        error.append(sensitivity[ids].max())
    lo, hi = np.array(lo), np.array(hi)
    ends = np.array([0, *np.cumsum([len(part) for part in parts])])
    return Regions(np.concatenate(parts), ends, .5 * (lo + hi), .5 * (hi - lo),
                   np.array(centers), np.array(radii), np.array(error))


def region_upper(regions, coeff, unresolved, slack):
    box = regions.middle @ coeff + regions.reach @ np.abs(coeff)
    ball = regions.centers @ coeff + regions.radii * np.linalg.norm(coeff)
    return np.minimum(box, ball) + regions.worst_error * unresolved + slack


def certify_subset(nodes, low, high):
    selected = np.argpartition(-low, K - 1)[:K]
    floor = float(low[selected].min())
    high[selected] = -np.inf
    return (nodes[selected] if floor > high.max() else None), floor


def full_page(features, sensitivity, nodes, coeff, unresolved, slack):
    scores = features @ coeff
    radius = sensitivity * unresolved + slack
    return certify_subset(nodes, scores - radius, scores + radius)[0]


def regional_page(features, sensitivity, regions, coeff, unresolved, slack,
                  *, packed=None, cap=False, regional_upper=None, initial_regions=4):
    if regional_upper is None:
        regional_upper = region_upper(regions, coeff, unresolved, slack)
    initial_count = min(initial_regions, len(regional_upper))
    first = np.argpartition(-regional_upper, initial_count - 1)[:initial_count]
    todo = np.ones(len(regional_upper), dtype=bool)
    todo[first] = False

    def intervals(selected_regions):
        if packed is None:
            nodes = regions.nodes(selected_regions)
            values = features[nodes] @ coeff
            radius = sensitivity[nodes] * unresolved + slack
        else:
            blocks, errors = packed
            spans = [slice(regions.ends[i], regions.ends[i + 1]) for i in selected_regions]
            nodes = np.concatenate([regions.order[span] for span in spans])
            values = np.concatenate([blocks[span] @ coeff for span in spans])
            radius = np.concatenate([errors[span] for span in spans]) * unresolved + slack
        return nodes, values - radius, values + radius

    nodes, low, high = intervals(first)
    ids, floor = certify_subset(nodes, low, high.copy())
    eligible = todo & (regional_upper >= floor)
    if not eligible.any():
        return ids, len(nodes)
    more = np.flatnonzero(eligible)
    if cap and sum(np.diff(regions.ends)[more]) + len(nodes) >= .50 * len(features):
        blocks, errors = packed
        page = full_page(blocks, errors, regions.order, coeff, unresolved, slack)
        return page, len(features) + len(nodes)
    rest, next_low, next_high = intervals(more)
    ids, new_floor = certify_subset(np.concatenate((nodes, rest)),
                                    np.concatenate((low, next_low)), np.concatenate((high, next_high)))
    # Omitted regions were below the first lower boundary. The new boundary
    # can only rise after adding candidates, so every omitted image is excluded.
    assert new_floor + ROUNDING_SLACK >= floor
    return ids, len(nodes) + len(rest)


def audit(name, repeats, leaf_size):
    graph, lap, _, sources, labels, _ = world(name)
    eigen, basis, _ = slow_modes(lap, RANK + 1)
    eig, basis, coupling, cut, _, _ = spectral_floor(lap, eigen, basis, RANK)
    assert DEPTH * np.log(2 / cut) <= TIME * (2 - cut)
    sensitivity = np.exp(-TIME * cut) * row_norms(lap, basis, cut, coupling, DEPTH)
    sqrt_discount = np.exp(-.5 * TIME * eig)
    features = np.ascontiguousarray(basis * sqrt_discount)
    start = perf_counter()
    plans = {k: partition_regions(features, sensitivity, leaf_size, geometry)
             for k, geometry in (('index-blocks', False), ('spectral-blocks', True))}
    spectral = plans['spectral-blocks']
    packed = (np.ascontiguousarray(features[spectral.order]), sensitivity[spectral.order])
    print(name, 'leaf size/blocks/metadata KiB/setup ms',
          [leaf_size, len(plans['spectral-blocks'].radii),
           round(plans['spectral-blocks'].bytes / 1024, 3), round((perf_counter() - start) * 1000, 3)],
          flush=True)
    exact = Chebyshev(graph, (TIME,), 5e-13)
    pages, projections = [], []
    for seed in sources:
        true = exact.apply(seed)[:, 0]
        pages.append(np.sort(np.argsort(-true, kind='stable')[:K]))
        active = np.flatnonzero(seed)
        q = basis[active].T @ seed[active]
        norm = np.linalg.norm(seed)
        projections.append((sqrt_discount * q, np.sqrt(max(0., norm**2 - q @ q)),
                            TIME * coupling * norm + ROUNDING_SLACK))
    methods = ('full-row', *plans, 'packed-blocks', 'packed-capped')
    all_nodes = np.arange(len(basis))
    rng = np.random.default_rng(6229)
    checks = {method: np.empty((repeats, len(sources))) for method in methods}
    costs = {method: np.empty((repeats, len(sources))) for method in methods}
    visits = {method: [] for method in methods}
    accepts = {method: [] for method in methods}
    for replicate in range(repeats):
        for i in rng.permutation(len(sources)):
            coeff, unresolved, slack = projections[i]
            for method in rng.permutation(methods):
                start = perf_counter()
                if method == 'full-row':
                    page = full_page(features, sensitivity, all_nodes, coeff, unresolved, slack)
                    count = len(basis)
                else:
                    page, count = regional_page(
                        features, sensitivity, plans.get(method, spectral), coeff, unresolved, slack,
                        packed=packed if method.startswith('packed') else None,
                        cap=method == 'packed-capped',
                    )
                checks[method][replicate, i] = (perf_counter() - start) * 1000
                accepted = page is not None
                if not accepted:
                    page = polynomial_page(graph, sources[i], TIME)[0]
                costs[method][replicate, i] = (perf_counter() - start) * 1000
                np.testing.assert_array_equal(np.sort(page), pages[i])
                if replicate == 0:
                    visits[method].append(count)
                    accepts[method].append(accepted)
    groups = query_groups(labels)
    counts = np.bincount(groups)
    samples = rng.integers(0, len(counts), (5000, len(counts)))
    for method in methods:
        checked, total = checks[method], costs[method]
        work = np.asarray(visits[method])
        certified = np.asarray(accepts[method])
        saved = (costs['full-row'] - total).mean(axis=0)
        sums = np.bincount(groups, weights=saved)
        values = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
        print(name, method, 'certified / queries', int(certified.sum()), len(certified),
              'scored mean % / median / p95 / certified median',
              [round(100 * float(work.mean()) / len(basis), 2),
               *np.round(np.quantile(work, (.5, .95)), 1).tolist(),
               round(float(np.median(work[certified])), 1) if certified.any() else None],
              'check mean / p95 ms', np.round([checked.mean(), np.quantile(checked,.95)], 4).tolist(),
              'with fallback mean / p95 ms', np.round([total.mean(), np.quantile(total,.95)], 4).tolist(),
              'saved ms / grouped 95% interval',
              [round(float(saved.mean()), 4), np.round(np.quantile(values, (.025, .975)), 4).tolist()],
              'wrong 0', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--leaf-size', type=int, choices=(128, 256), default=128)
    parser.add_argument('--repeats', type=int, choices=(3, 5, 7), default=5)
    args = parser.parse_args()
    for dataset in DATASETS:
        audit(dataset, args.repeats, args.leaf_size)
