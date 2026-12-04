"""Profile and compare identical-cache bounds for full-heat top-ten retrieval."""
from argparse import ArgumentParser
from heapq import heappop, heappush
from time import perf_counter

import numpy as np

from graph_regional_audit import (
    K, ROUNDING_SLACK, TIME, Chebyshev, DATASETS, certify_subset,
    partition_regions, polynomial_page, query_groups, regional_page,
    row_norms, slow_modes, spectral_floor, world,
)


TREE_METHODS = ('ball', 'cone', 'box-ball', 'augmented-ball', 'affine')
HEAD = 24


class HeadBounds:
    def __init__(self, regions, packed_features):
        self.middle = np.ascontiguousarray(regions.middle[:, :HEAD])
        self.reach = np.ascontiguousarray(regions.reach[:, :HEAD])
        tails = np.linalg.norm(packed_features[:, HEAD:], axis=1)
        self.tail = np.maximum.reduceat(tails, regions.ends[:-1])
        self.error = regions.worst_error

    def upper(self, coeff, unresolved, slack):
        head = coeff[:HEAD]
        return (self.middle @ head + self.reach @ np.abs(head)
                + self.tail * np.linalg.norm(coeff[HEAD:]) + self.error * unresolved + slack)

    @property
    def bytes(self):
        return sum(array.nbytes for array in (self.middle, self.reach, self.tail, self.error))


class RegionTree:
    def __init__(self, features, sensitivity, regions):
        self.order = regions.order
        self.features = np.ascontiguousarray(features[self.order])
        self.error = sensitivity[self.order]
        lo, hi, children = [], [], []

        def build(first, last):
            node = len(lo)
            lo.append(regions.ends[first])
            hi.append(regions.ends[last])
            children.append((-1, -1))
            if last - first > 1:
                middle = (first + last) // 2
                children[node] = (build(first, middle), build(middle, last))
            return node

        build(0, len(regions.radii))
        self.lo, self.hi, self.children = map(np.asarray, (lo, hi, children))
        self.leaves = np.flatnonzero(self.children[:, 0] < 0)
        centers, radii, mids, widths, errors, directions, cosines, norms = [], [], [], [], [], [], [], []
        affine, remainder, offsets, augmented = [], [], [], []
        # Match the units of a typical heat-weighted row and error coefficient.
        # This uses only the gallery and is shared by all its augmented-ball queries.
        self.scale = np.median(np.linalg.norm(features, axis=1)) / max(np.median(sensitivity), 1e-15)
        for begin, end in zip(lo, hi):
            rows = self.features[begin:end]
            error = self.error[begin:end]
            center = rows.mean(axis=0)
            deviation = rows - center
            radius = np.linalg.norm(deviation, axis=1)
            minimum, maximum = rows.min(axis=0), rows.max(axis=0)
            row_norm = np.linalg.norm(rows, axis=1)
            direction = center / max(np.linalg.norm(center), 1e-300)
            cosine = np.min((rows @ direction) / np.maximum(row_norm, 1e-300))
            centers.append(center)
            radii.append(radius.max())
            mids.append(.5 * (maximum + minimum))
            widths.append(.5 * (maximum - minimum))
            directions.append(direction)
            cosines.append(cosine)
            norms.append((row_norm.min(), row_norm.max()))
            error_mean = error.mean()
            delta = error - error_mean
            errors.append((error.min(), error_mean, error.max()))
            denomin = delta @ delta
            slope = (delta @ deviation) / denomin if denomin > 1e-30 else np.zeros_like(center)
            affine.append(slope)
            offsets.append((delta.min(), delta.max()))
            remainder.append(np.linalg.norm(deviation - delta[:, None] * slope, axis=1).max())
            augmented.append(np.hypot(radius, self.scale * delta).max())

        self.center, self.radius, self.mid, self.width, self.errors = map(
            np.asarray, (centers, radii, mids, widths, errors))
        self.direction, self.row_norm = np.asarray(directions), np.asarray(norms)
        self.cosine = np.clip(cosines, -1, 1)
        self.sine = np.sqrt(1 - self.cosine**2)
        self.slope, self.remainder, self.offsets, self.aug_radius = map(
            np.asarray, (affine, remainder, offsets, augmented))

    def upper(self, method, coeff, unresolved, slack):
        coeff_norm = np.linalg.norm(coeff)
        worst = self.errors[:, 2] * unresolved
        if method == 'cone':
            cosine = np.clip(self.direction @ coeff / max(coeff_norm, 1e-300), -1, 1)
            angle = np.where(cosine >= self.cosine, 1.,
                             cosine * self.cosine + np.sqrt(1 - cosine**2) * self.sine)
            norm = np.where(angle < 0, self.row_norm[:, 0], self.row_norm[:, 1])
            return angle * norm * coeff_norm + worst + slack
        center = self.center @ coeff
        ball = center + self.radius * coeff_norm + worst
        if method == 'ball':
            return ball + slack
        if method == 'augmented-ball':
            scale = np.hypot(coeff_norm, unresolved / self.scale)
            return center + self.errors[:, 1] * unresolved + self.aug_radius * scale + slack
        box = self.mid @ coeff + self.width @ np.abs(coeff) + worst
        if method == 'box-ball':
            return np.minimum(box, ball) + slack
        if method != 'affine':
            raise ValueError(method)
        tilt = self.slope @ coeff + unresolved
        edge = np.where(tilt < 0, self.offsets[:, 0], self.offsets[:, 1])
        joint = center + self.errors[:, 1] * unresolved + self.remainder * coeff_norm + edge * tilt
        return np.minimum(np.minimum(box, ball), joint) + slack

    def metadata_bytes(self, method):
        layout = (self.order, self.lo, self.hi, self.children)
        error_vector_bytes = self.errors[:, 0].nbytes
        summaries = {
            'ball': (self.center, self.radius),
            'cone': (self.direction, self.cosine, self.sine, self.row_norm),
            'box-ball': (self.center, self.radius, self.mid, self.width),
            'augmented-ball': (self.center, self.aug_radius),
            'affine': (self.center, self.radius, self.mid, self.width,
                       self.slope, self.remainder, self.offsets),
        }
        error_vectors = 2 if method == 'affine' else 1
        return sum(array.nbytes for array in (*layout, *summaries[method])) + error_vectors * error_vector_bytes

    def search(self, upper, coeff, unresolved, slack):
        heap = [(-upper[0], 0)]
        floor = -np.inf
        best_k = np.full(K, -np.inf)
        spans, lows, highs = [], [], []
        visited = 0
        while heap and -heap[0][0] >= floor:
            _, node = heappop(heap)
            visited += 1
            left, right = self.children[node]
            if left >= 0:
                for child in (left, right):
                    if upper[child] >= floor:
                        heappush(heap, (-upper[child], child))
                continue
            span = slice(self.lo[node], self.hi[node])
            scores = self.features[span] @ coeff
            radius = self.error[span] * unresolved + slack
            low, high = scores - radius, scores + radius
            spans.append(span)
            lows.append(low)
            highs.append(high)
            combined = np.concatenate((best_k, low))
            best_k = np.partition(combined, len(low))[len(low):]
            floor = best_k[0]
        nodes = np.concatenate([self.order[span] for span in spans])
        page, _ = certify_subset(nodes, np.concatenate(lows), np.concatenate(highs))
        return page, len(nodes), visited


def project(seed, basis, discount, coupling):
    active = np.flatnonzero(seed)
    q = basis[active].T @ seed[active]
    norm = np.linalg.norm(seed)
    return discount * q, np.sqrt(max(0., norm**2 - q @ q)), TIME * coupling * norm + ROUNDING_SLACK


def audit(dataset, rank, leaf_size, repeats):
    graph, lap, _, sources, labels, _ = world(dataset)
    eigen, basis, _ = slow_modes(lap, rank + 1)
    eig, basis, coupling, cut, _, _ = spectral_floor(lap, eigen, basis, rank)
    depth = min(32, int(TIME * (2 - cut) / np.log(2 / cut)))
    assert depth >= 0 and depth * np.log(2 / cut) <= TIME * (2 - cut)
    sensitivity = np.exp(-TIME * cut) * row_norms(lap, basis, cut, coupling, depth)
    discount = np.exp(-.5 * TIME * eig)
    features = np.ascontiguousarray(basis * discount)
    start = perf_counter()
    flat = partition_regions(features, sensitivity, leaf_size)
    flat_build = (perf_counter() - start) * 1e3
    start = perf_counter()
    tree = RegionTree(features, sensitivity, flat)
    tree_build = (perf_counter() - start) * 1e3
    packed = (tree.features, tree.error)
    head = HeadBounds(flat, tree.features)
    print(dataset, 'rows/queries/rank/time/depth/max leaf/tree nodes',
          len(features), len(sources), rank, TIME, depth, leaf_size, len(tree.lo),
          'offline build ms flat / additional shared tree diagnostics',
          np.round([flat_build, tree_build], 3).tolist(), flush=True)
    exact = Chebyshev(graph, (TIME,), 5e-13)
    checks = ('full-row', 'flat', 'flat-one', 'head', 'head-one', *TREE_METHODS)
    oracle = []
    references = []
    all_nodes = np.arange(len(features))
    for seed in sources:
        true = exact.apply(seed)[:, 0]
        references.append(np.sort(np.argsort(-true, kind='stable')[:K]))
        coeff, residual, slack = project(seed, basis, discount, coupling)
        scores = tree.features @ coeff
        upper = scores + tree.error * residual + slack
        assert np.all(np.abs(true[tree.order] - scores) <= tree.error * residual + slack)
        _, floor = certify_subset(tree.order, scores - tree.error * residual - slack, upper.copy())
        separate_count = joint_count = 0
        for node, (begin, end) in enumerate(zip(tree.lo, tree.hi)):
            exact_upper = upper[begin:end].max()
            if tree.children[node, 0] < 0:
                separate = scores[begin:end].max() + tree.errors[node, 2] * residual + slack
                assert exact_upper <= separate + 1e-13
                separate_count += (end - begin) * (separate >= floor)
                joint_count += (end - begin) * (exact_upper >= floor)
        for method in TREE_METHODS:
            bounds = tree.upper(method, coeff, residual, slack)
            for bound, begin, end in zip(bounds, tree.lo, tree.hi):
                assert bound >= upper[begin:end].max() - 1e-13, (dataset, method, bound)
        for bound, begin, end in zip(head.upper(coeff, residual, slack), flat.ends[:-1], flat.ends[1:]):
            assert bound >= upper[begin:end].max() - 1e-13, (dataset, 'head', bound)
        oracle.append((separate_count, joint_count))
    oracle = np.asarray(oracle)
    print(dataset, 'ideal leaf scan separate / joint % and queries reduced',
          np.round(100 * oracle.mean(axis=0) / len(features), 3).tolist(),
          int(np.sum(oracle[:, 1] < oracle[:, 0])), flush=True)

    rng = np.random.default_rng(94489)
    latencies = {method: np.empty((repeats, len(sources), 3)) for method in checks}
    work = {method: np.empty((len(sources), 3), dtype=int) for method in checks}
    stages = np.empty((repeats, len(sources), 4))
    for repeat in range(repeats):
        for i in rng.permutation(len(sources)):
            seed = sources[i]
            for method in rng.permutation(checks):
                start = perf_counter()
                coeff, residual, slack = project(seed, basis, discount, coupling)
                projected = perf_counter()
                if method == 'full-row':
                    scores = features @ coeff
                    scored = perf_counter()
                    radius = sensitivity * residual + slack
                    page, _ = certify_subset(all_nodes, scores - radius, scores + radius)
                    rows, visited = len(features), 0
                elif method in ('flat', 'flat-one', 'head', 'head-one'):
                    upper = head.upper(coeff, residual, slack) if method.startswith('head') else None
                    page, rows = regional_page(features, sensitivity, flat, coeff, residual,
                                               slack, packed=packed, regional_upper=upper,
                                               initial_regions=1 if method.endswith('-one') else 4)
                    visited = len(flat.radii)
                else:
                    upper = tree.upper(method, coeff, residual, slack)
                    page, rows, visited = tree.search(upper, coeff, residual, slack)
                checked = perf_counter()
                early = page is not None
                if not early:
                    page = polynomial_page(graph, seed, TIME)[0]
                finish = perf_counter()
                latencies[method][repeat, i] = checked - start, finish - start, finish - checked
                if method == 'full-row':
                    stages[repeat, i] = projected - start, scored - projected, checked - scored, finish - checked
                if repeat == 0:
                    work[method][i] = rows, visited, early
                np.testing.assert_array_equal(np.sort(page), references[i])
    groups = query_groups(labels)
    counts = np.bincount(groups)
    samples = rng.integers(0, len(counts), (5000, len(counts)))

    def interval(pairs_ms):
        sums = np.bincount(groups, weights=pairs_ms.mean(axis=0))
        means = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
        return np.round(np.quantile(means, (.025, .975)), 4).tolist()

    projection, score, certificate, fallback = stages.mean(axis=(0, 1)) * 1e3
    total = projection + score + certificate + fallback
    print(dataset, 'full-row stages ms projection / score / intervals / fallback',
          np.round([projection, score, certificate, fallback], 4).tolist(),
          'free score mean ms / savings % / score 95% interval ms',
          [round(float(total - score), 4), round(float(100 * score / total), 2),
           interval(stages[:, :, 1] * 1e3)],
          flush=True)
    for method in checks:
        checked, total, fallback = np.moveaxis(1e3 * latencies[method], -1, 0)
        rows, visited, early = work[method].T
        paired = 1e3 * (latencies['full-row'][:, :, 1] - latencies[method][:, :, 1])
        paired_flat = 1e3 * (latencies['flat'][:, :, 1] - latencies[method][:, :, 1])
        if method in TREE_METHODS:
            metadata = tree.metadata_bytes(method)
        elif method.startswith('head'):
            metadata = flat.order.nbytes + flat.ends.nbytes + head.bytes
        else:
            metadata = flat.bytes if method.startswith('flat') else 0
        print(dataset, method, 'scored % / visited nodes / certified',
              [*np.round([100 * rows.mean() / len(features), visited.mean()], 3).tolist(), int(early.sum())],
              'mean check / mean total / p95 total / fallback ms',
              np.round([checked.mean(), total.mean(), np.quantile(total, .95), fallback.mean()], 4).tolist(),
              'saved vs full ms / 95% CI', [round(float(paired.mean()), 4), interval(paired)],
              'saved vs flat ms / 95% CI', [round(float(paired_flat.mean()), 4), interval(paired_flat)],
              'metadata KiB', round(metadata / 1024, 2), 'wrong 0', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--rank', type=int, choices=(96, 192), default=192)
    parser.add_argument('--leaf-size', type=int, choices=(128, 256), default=128)
    parser.add_argument('--repeats', type=int, choices=(3, 5, 7), default=5)
    args = parser.parse_args()
    for name in DATASETS:
        audit(name, args.rank, args.leaf_size, args.repeats)
