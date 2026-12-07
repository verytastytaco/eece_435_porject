"""EECE 435 U5 | Union find with multiplicative slack

Each shot flips data qubits independently with probability p on a rotated
surface code. Checks are perfect. We compute the cheapest correction in each
logical class, then score every multiplicative slack and one actual union-find
correction on exactly the same noise.

Reading the results:
    W* = min(W_right, W_wrong) is the minimum weight for the syndrome.
    Δ = W_wrong - W* is the extra weight needed to permit a logical error.
    The worst-case decoder fails whenever Δ <= εW*. Union-find fails when
    its correction and the sampled error have different top-row parities.
    |C| - W* measures how many extra qubits union-find flips, even on shots
    where it successfully restores the logical qubit.

Quick start (Python 3.10+, from the directory containing this file):
    python -m pip install numpy scipy matplotlib pymatching==2.4.0 ldpc==2.4.1
    python qec_union_find_and_slack.py validate
    python qec_union_find_and_slack.py run --out demo
    python qec_union_find_and_slack.py plot --out demo

Pressing Run in an editor runs the quick validation and prints the full-run commands.

In a Colab or Jupyter cell, run this file's contents once, then use:
    main(["run", "--full", "--out", "study"])
    main(["plot", "--out", "study"])

Shared threshold check and team-plan run:
    python qec_union_find_and_slack.py validate --threshold
    python qec_union_find_and_slack.py run --full --out study
    python qec_union_find_and_slack.py plot --out study

To add only the three low error rates to a completed run, use its output folder.
    python qec_union_find_and_slack.py run --full --percent 0.5 1.5 2.5 --out study
    python qec_union_find_and_slack.py plot --out study

The demo uses 500 shots at d = 5, 9, 13 and p = 3%, 5%, 7%. The full run uses
100,000 per point at d = 5, 9, ..., 41 (small distances first). It covers
0.5%, 1.5%, 2.5%, and every whole rate from 2% to 12%. Each completed point
is saved before the next starts and reused on subsequent runs.
One .npz per point contains aligned shot arrays w_right, w_wrong, uf_weight,
uf_failed plus scalar distance, percent, shots and seed. Right/wrong are
relative to the sampled error. The plot command reads only these files.
The plots against distance include one panel per saved error rate, with
up to four panels per PNG. Continuation images end in _2, _3, and so on.

decoder_summary.csv gives counts and weights. crossovers.csv reports the
first sampled distance where mean εW* reaches mean Δ for each (p, ε).
This compares means; the failure curve counts the event shot by shot.
The shaded bands are pointwise 95% Wilson intervals. The reference lines in
the excess-weight figure default to α = 0.25 and ε = 0.20; change them with
plot --alpha and --epsilon.

The same plot command writes six additional figures and two CSVs in analysis/.
The figures cover every saved (d, p) and show paired logical outcomes, the
wrong corrections that fit within union-find's actual weight, excess-weight
percentiles, budget exceedances, critical ε, and normalized weight and gap.
analysis_metrics.csv includes counts, failure fractions, and confidence
intervals for each decoder's failure fraction. An undefined conditional rate
is nan. For a shot with W* = 0 and Δ > 0, its critical ε is infinite because
no finite ε gives enough slack. epsilon_breakdown_distances.csv reports the
first sampled d reaching 10%, 50%, and 90% failure for each p and fixed ε.

Method detail for the report: the ldpc peeling graph has one shared boundary
node. Its check is redundant, so the allowed corrections are exactly those
of the planar patch. This choice can affect cluster growth and which valid
correction union-find returns.
"""

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from ldpc import UnionFindDecoder
from pymatching import Matching
from scipy import sparse


EPSILON_PERCENT = (2, 5, 10, 20, 30, 50)
FAILURE_TARGETS = (10, 50, 90)
DEFAULT_ALPHA = 0.25
DEFAULT_EPSILON = 0.2
STUDY_RATES = (3, 5, 7)  # Physical error rates for the multiplicative study.
LOW_RATES = (0.5, 1.5, 2.5)
FULL_RATES = (*range(2, 13), *LOW_RATES)
BATCH = 256              # Limit memory independently of the requested shot count.


# 1. Geometry and decoding

@dataclass
class RotatedCode:
    distance: int
    checks: sparse.csr_matrix
    matching: Matching
    union_find: UnionFindDecoder

    @classmethod
    def build(cls, distance):
        """Number the d² data qubits row by row, starting at the top left."""
        d = distance
        if d < 3 or d % 2 == 0:
            raise ValueError("Code distance must be odd and at least 3.")

        # Alternating plaquettes carry Z checks. Clip the squares at the
        # left/right edges to make two-qubit checks; top/bottom stay open.
        supports = []
        for row in range(d - 1):
            for col in range(-1, d):
                if (row + col) % 2 == 0:
                    supports.append([r * d + c for r in (row, row + 1)
                                     for c in (col, col + 1) if 0 <= c < d])
        indices = [q for support in supports for q in support]
        offsets = np.cumsum([0] + [len(support) for support in supports])
        checks = sparse.csr_matrix((np.ones(len(indices), dtype=np.uint8),
                                    indices, offsets), shape=(len(supports), d * d))

        # A full column is a logical X. Its overlap with the top row is odd.
        # Adding that row as a detector forces a correction into either class.
        top = np.zeros((1, d * d), dtype=np.uint8)
        top[0, :d] = 1
        constrained = sparse.vstack([checks, top], format="csc")
        matching = Matching.from_check_matrix(constrained, weights=1)
        # For peeling, join all dangling edges to one explicit boundary node.
        # Its row is the XOR of the physical checks: interior qubits appear
        # twice and cancel. This preserves every valid physical correction
        # and avoids ldpc 2.4.1's unreliable peeling of one-ended edges.
        boundary = np.asarray(checks.getnnz(axis=0) == 1, dtype=np.uint8)
        closed = sparse.vstack([checks, boundary], format="csr")

        # ldpc 2.4.1 takes a string but tests its truth value. The empty
        # string selects its False branch (peel_decode).
        return cls(d, checks, matching, UnionFindDecoder(closed, uf_method=""))

    def syndromes(self, errors):
        """Each syndrome bit is the parity of flips touching one Z check."""
        return np.ascontiguousarray((self.checks @ errors.T).T % 2)

    def top_parity(self, patterns):
        return patterns[:, :self.distance].sum(axis=1) % 2

    def class_weights(self, syndromes, error_parity):
        """Two unit-weight matching solves give W_right and W_wrong per shot."""
        forced = np.column_stack([syndromes, error_parity]).astype(np.uint8)
        _, right = self.matching.decode_batch(forced, return_weights=True)
        forced[:, -1] ^= 1
        _, wrong = self.matching.decode_batch(forced, return_weights=True)
        return right.astype(int), wrong.astype(int)

    def union_find_results(self, syndromes, error_parity):
        """Peel using only the syndrome. Use the hidden error solely for scoring."""
        # The boundary syndrome is derived from the observed checks alone.
        boundary = syndromes.sum(axis=1) % 2
        observed = np.column_stack([syndromes, boundary]).astype(np.uint8)
        corrections = np.stack([self.union_find.decode(s) for s in observed])
        if not np.array_equal(self.syndromes(corrections), syndromes):
            raise RuntimeError("Union-find returned a correction with the wrong syndrome.")
        return corrections.sum(axis=1, dtype=int), self.top_parity(corrections) != error_parity


# 2. Sampling and validation

def sample_batches(code, p, shots, seed):
    """Independent, reproducible stream for each (seed, d, p), regardless of run order."""
    rng = np.random.default_rng([seed, code.distance, round(p * 10000)])
    for offset in range(0, shots, BATCH):
        count = min(BATCH, shots - offset)
        errors = (rng.random((count, code.distance ** 2)) < p).astype(np.uint8)
        yield code.syndromes(errors), code.top_parity(errors)


def validate_small_code():
    """Independent d=3 oracle: enumerate every nine-bit correction and error."""
    code = RotatedCode.build(3)
    patterns = ((np.arange(512)[:, None] >> np.arange(9)) & 1).astype(np.uint8)
    # Checks written directly from the 3x3 patch, with qubits 0..8 in row order.
    supports = [(0, 1, 3, 4), (2, 5), (3, 6), (4, 5, 7, 8)]
    syndromes = np.column_stack([patterns[:, qubits].sum(axis=1) % 2
                                 for qubits in supports]).astype(np.uint8)
    parity = patterns[:, 0] ^ patterns[:, 1] ^ patterns[:, 2]
    labels = syndromes @ (1 << np.arange(4))
    minimum = np.full((16, 2), 10)
    np.minimum.at(minimum, (labels, parity), patterns.sum(axis=1, dtype=int))
    np.testing.assert_array_equal(code.syndromes(patterns), syndromes)
    np.testing.assert_array_equal(code.top_parity(patterns), parity)
    right, wrong = code.class_weights(syndromes, parity)
    np.testing.assert_array_equal(right, minimum[labels, parity])
    np.testing.assert_array_equal(wrong, minimum[labels, 1 - parity])

    weight, failed = code.union_find_results(syndromes, parity)
    if np.any(weight < np.where(failed, wrong, right)):
        raise AssertionError("Union-find beat its class minimum.")
    if np.any(failed[patterns.sum(axis=1) <= 1]):
        raise AssertionError("Union-find failed on a correctable single flip.")
    print("d=3 passed: 512 errors, all 16 syndromes, both class minima and union-find.")


def validate_threshold(shots, seed, folder):
    """Estimate the zero-slack crossing of d=9 and d=25 from a separate noise scan."""
    distances = (9, 25)
    rates = np.arange(90, 116, 5) / 1000
    curves = []
    rows = []
    for d in distances:
        code = RotatedCode.build(d)
        curve = []
        for p in rates:
            failures = 0
            for syndromes, parity in sample_batches(code, p, shots, seed):
                right, wrong = code.class_weights(syndromes, parity)
                failures += np.count_nonzero(wrong <= right)
            rows.append((d, p, shots, failures))
            curve.append(failures / shots)
        curves.append(curve)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "zero_slack_check.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["distance", "p", "shots", "failures"])
        writer.writerows(rows)
    print(f"Saved threshold counts in {folder / 'zero_slack_check.csv'}.")
    print(f"Zero-slack logical failure ({shots:,} shots per point)")
    print("    p       d=9      d=25")
    for p, small, large in zip(rates, *curves):
        print(f"{p:7.1%}   {small:7.3%}   {large:7.3%}")
    diff = np.subtract(curves[1], curves[0])
    crossings = []
    for i in range(1, len(rates)):
        if diff[i-1] < 0 <= diff[i]:
            fraction = -diff[i-1] / (diff[i] - diff[i-1])
            crossings.append(rates[i-1] + fraction * (rates[i] - rates[i-1]))
    if crossings:
        print("Interpolated finite-size crossing(s):", ", ".join(f"{x:.2%}" for x in crossings))
    else:
        print("No upward crossing resolved in this scan.")
    print("Reference threshold ~10.3%; finite sizes and sampling affect this comparison.")


def run_point(code, percent, shots, seed, folder):
    """Save a finished point atomically so interrupted sweeps can be resumed."""
    # Preserve the filenames of previously simulated whole-percent points.
    rate = f"{abs(percent):05.2f}".rstrip("0").rstrip(".")
    path = folder / f"d{code.distance:02d}_p{rate}.npz"
    if path.exists():
        with np.load(path) as saved:
            if (int(saved["shots"]), int(saved["seed"])) != (shots, seed):
                raise ValueError(f"{path} uses different settings. Choose another --out.")
        print(f"Already complete: {path}", flush=True)
        return

    print(f"d={code.distance}, p={percent:g}%, {shots:,} shots", flush=True)
    batches = []
    for syndromes, parity in sample_batches(code, percent / 100, shots, seed):
        right, wrong = code.class_weights(syndromes, parity)
        weight, failed = code.union_find_results(syndromes, parity)
        if np.any(weight < np.where(failed, wrong, right)):
            raise RuntimeError("Union-find weight falls below its class minimum.")
        batches.append((right, wrong, weight, failed))
    right, wrong, weight, failed = map(np.concatenate, zip(*batches))
    with NamedTemporaryFile(dir=folder, delete=False, suffix=".tmp") as temp:
        np.savez_compressed(temp, distance=code.distance, percent=percent, shots=shots,
                            seed=seed, w_right=right, w_wrong=wrong,
                            uf_weight=weight, uf_failed=failed)
    Path(temp.name).replace(path)


# 3. Analysis from saved shots

def wilson_interval(counts, shots):
    """Pointwise 95% Wilson interval for a binomial fraction."""
    n = np.asarray(shots)
    rate = np.asarray(counts) / n
    z = 1.96
    center = (rate + z**2 / (2 * n)) / (1 + z**2 / n)
    radius = z * np.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return np.maximum(0, center - radius), np.minimum(1, center + radius)


def relative_to_minimum(weight, best):
    """Compute weight/W*, including the conventions for a zero minimum."""
    ratio = np.where(weight == 0, 0.0, np.inf)
    np.divide(weight, best, out=ratio, where=best > 0)
    return ratio


def shot_metrics(distance, best, gap, excess, uf_failed, alpha, epsilon):
    """Summarize paired outcomes, budget comparisons, and empirical ε targets."""
    shots = len(best)
    zero_slack_failed = gap == 0
    uf_succeeded = ~uf_failed
    wrong_fits = gap <= excess
    exceeds_alpha = excess / distance > alpha
    exceeds_epsilon = relative_to_minimum(excess, best) > epsilon

    zero_slack_failures = np.count_nonzero(zero_slack_failed)
    uf_failures = np.count_nonzero(uf_failed)
    zero_slack_only = np.count_nonzero(zero_slack_failed & uf_succeeded)
    uf_only = np.count_nonzero(uf_failed & ~zero_slack_failed)
    wrong_fits_count = np.count_nonzero(wrong_fits)
    lo, hi = wilson_interval([zero_slack_failures, uf_failures], shots)
    median, p95, p99 = np.percentile(excess, [50, 95, 99])

    # The kth smallest Δ/W* is the first ε permitting at least k failures.
    critical_epsilon = relative_to_minimum(gap, best)
    ranks = [(shots * target - 1) // 100 for target in FAILURE_TARGETS]
    critical_at_target = np.partition(critical_epsilon, ranks)[ranks]
    metrics = {
        "zero_slack_failures": zero_slack_failures,
        "zero_slack_only_failures": zero_slack_only,
        "uf_only_failures": uf_only,
        "zero_slack_failure_rate": zero_slack_failures / shots,
        "zero_slack_ci_low": lo[0],
        "zero_slack_ci_high": hi[0],
        "uf_failure_rate": uf_failures / shots,
        "uf_ci_low": lo[1],
        "uf_ci_high": hi[1],
        "uf_minus_zero_slack_rate": (uf_only - zero_slack_only) / shots,
        "decoder_disagreement_rate": (uf_only + zero_slack_only) / shots,
        "wrong_fits_shots": wrong_fits_count,
        "wrong_fits_rate": wrong_fits_count / shots,
        "wrong_fits_positive_gap_rate": np.mean(wrong_fits & ~zero_slack_failed),
        "uf_success_with_wrong_fit_rate": np.mean(wrong_fits & uf_succeeded),
        "uf_failure_given_wrong_fit": np.count_nonzero(uf_failed & wrong_fits) / wrong_fits_count
        if wrong_fits_count else np.nan,
        "nonminimum_weight_rate": np.mean(excess > 0),
        "median_excess_per_d": median / distance,
        "p95_excess_per_d": p95 / distance,
        "p99_excess_per_d": p99 / distance,
        "exceeds_alpha_rate": np.mean(exceeds_alpha),
        "exceeds_epsilon_rate": np.mean(exceeds_epsilon),
        "success_exceeds_alpha_rate": np.mean(uf_succeeded & exceeds_alpha),
        "success_exceeds_epsilon_rate": np.mean(uf_succeeded & exceeds_epsilon),
        "mean_minimum_per_qubit": best.mean() / distance**2,
        "mean_gap_per_d": gap.mean() / distance,
        "infinite_critical_epsilon_rate": np.mean(np.isinf(critical_epsilon)),
    }
    metrics.update({f"epsilon_for_{target}pct": value
                    for target, value in zip(FAILURE_TARGETS, critical_at_target)})
    return metrics


@dataclass
class Point:
    distance: int
    percent: float
    shots: int
    mean_best: float
    mean_gap: float
    mean_excess: float
    max_excess: int
    uf_failures: int
    epsilon_failures: dict[int, int]
    metrics: dict[str, int | float]

    @classmethod
    def load(cls, path, alpha=DEFAULT_ALPHA, epsilon=DEFAULT_EPSILON):
        with np.load(path) as data:
            distance = int(data["distance"])
            percent = float(data["percent"])
            best = np.minimum(data["w_right"], data["w_wrong"])
            gap = data["w_wrong"] - best
            excess = data["uf_weight"] - best
            uf_failed = data["uf_failed"].astype(bool, copy=False)
            # Equality counts as failure. Integer comparisons preserve equality
            # exactly, even for epsilon values such as 0.30.
            counts = {e: int(np.count_nonzero(100 * gap <= e * best)) for e in EPSILON_PERCENT}
        metrics = shot_metrics(distance, best, gap, excess, uf_failed, alpha, epsilon)
        return cls(distance, percent, len(best), best.mean(), gap.mean(), excess.mean(),
                   int(excess.max()), np.count_nonzero(uf_failed), counts, metrics)


def write_tables(folder, points):
    with (folder / "decoder_summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["distance", "p", "shots", "mean_w_star", "mean_gap", "mean_uf_excess",
                         "max_uf_excess", "uf_failures", "epsilon", "worst_case_failures"])
        for pt in points:
            for e, count in pt.epsilon_failures.items():
                writer.writerow([pt.distance, pt.percent / 100, pt.shots, pt.mean_best,
                                 pt.mean_gap, pt.mean_excess, pt.max_excess, pt.uf_failures,
                                 e / 100, count])
    with (folder / "crossovers.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["p", "epsilon", "first_sampled_d_mean_slack_ge_mean_gap", "max_d_tested"])
        for p in sorted({pt.percent for pt in points}):
            series = [pt for pt in points if pt.percent == p]
            for e in EPSILON_PERCENT:
                first = next((pt.distance for pt in series if e * pt.mean_best >= 100 * pt.mean_gap),
                             "not reached")
                writer.writerow([p / 100, e / 100, first, series[-1].distance])


def plot_rates(ax, x, counts, shots, label):
    """Draw a failure fraction with its pointwise 95% binomial Wilson interval."""
    rate = np.asarray(counts) / np.asarray(shots)
    lower, upper = wilson_interval(counts, shots)
    line, = ax.plot(x, rate, ".-", label=label)
    ax.fill_between(x, lower, upper, color=line.get_color(), alpha=0.12)


def make_figures(folder, points, alpha, epsilon):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.savefig(folder / name, dpi=180, bbox_inches="tight")
        plt.close(fig)

    rates = sorted({pt.percent for pt in points})
    panels_per_image = 4
    columns = 2 if len(rates) >= panels_per_image else 1
    # One panel per physical error rate, ordered from lowest to highest.
    for start in range(0, len(rates), panels_per_image):
        image_rates = rates[start:start + panels_per_image]
        rows = (len(image_rates) + columns - 1) // columns
        suffix = f"_{start // panels_per_image + 1}" if start else ""
        for name, ylabel in [("epsilon_failure", "Worst-case logical failure probability"),
                             ("mean_gap", "Mean weight (qubits)"),
                             ("union_find_excess", "Weight above minimum (qubits)")]:
            fig, axes = plt.subplots(rows, columns, figsize=(7 * columns, 3 * rows),
                                     squeeze=False, layout="constrained")
            for ax in axes.flat[len(image_rates):]:
                ax.set_visible(False)
            for p, ax in zip(image_rates, axes.flat):
                series = [pt for pt in points if pt.percent == p]
                ds = np.array([pt.distance for pt in series])
                best = np.array([pt.mean_best for pt in series])
                if name == "epsilon_failure":
                    for e in EPSILON_PERCENT:
                        plot_rates(ax, ds, [pt.epsilon_failures[e] for pt in series],
                                   [pt.shots for pt in series], f"ε = {e/100:g}")
                elif name == "mean_gap":
                    ax.plot(ds, [pt.mean_gap for pt in series], "ko-", label="Mean gap Δ")
                    for e in EPSILON_PERCENT:
                        ax.plot(ds, e / 100 * best, ".--", label=f"ε = {e/100:g}")
                else:
                    ax.plot(ds, [pt.mean_excess for pt in series], "o-", label="Mean UF excess")
                    ax.plot(ds, [pt.max_excess for pt in series], ".:", label="Largest observed")
                    ax.plot(ds, alpha * ds, "--", label=f"αd (α = {alpha:g})")
                    ax.plot(ds, epsilon * best, "-.", label=f"Mean εW* (ε = {epsilon:g})")
                ax.set(title=f"Physical bit-flip rate p = {p:g}%", xlabel="Code distance d", ylabel=ylabel)
                ax.grid(alpha=0.2)
                ax.legend(ncol=2, fontsize=8)
            save(fig, f"{name}{suffix}.png")

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for d in sorted({pt.distance for pt in points}):
        series = [pt for pt in points if pt.distance == d]
        plot_rates(ax, [pt.percent for pt in series], [pt.uf_failures for pt in series],
                   [pt.shots for pt in series], f"d = {d}")
    ax.set(xlabel="Physical bit-flip rate p (%)", ylabel="Logical failure probability",
           title="Union-find peeling with a shared boundary node")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    save(fig, "union_find_failure.png")


# 4. Report figures and tables

def write_analysis_tables(folder, points, alpha, epsilon):
    with (folder / "analysis_metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["distance", "p", "shots", "alpha", "epsilon",
                         "uf_failures", *points[0].metrics])
        for pt in points:
            writer.writerow([pt.distance, pt.percent / 100, pt.shots, alpha, epsilon,
                             pt.uf_failures, *pt.metrics.values()])

    with (folder / "epsilon_breakdown_distances.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["p", "epsilon", "min_d_tested", "max_d_tested", "peak_failure_rate",
                         *(f"first_d_at_{target}pct_failure" for target in FAILURE_TARGETS)])
        for p in sorted({pt.percent for pt in points}):
            series = [pt for pt in points if pt.percent == p]
            for e in EPSILON_PERCENT:
                peak = max(pt.epsilon_failures[e] / pt.shots for pt in series)
                first_distances = [
                    next((pt.distance for pt in series
                          if 100 * pt.epsilon_failures[e] >= target * pt.shots), "not reached")
                    for target in FAILURE_TARGETS
                ]
                writer.writerow([p / 100, e / 100, series[0].distance, series[-1].distance,
                                 peak, *first_distances])


def make_analysis_figures(folder, points, alpha, epsilon):
    """Draw compact overviews even when the saved results span many rates."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, SymLogNorm

    rates = sorted({pt.percent for pt in points})
    distances = sorted({pt.distance for pt in points})
    rate_rows = {p: i for i, p in enumerate(rates)}
    distance_cols = {d: i for i, d in enumerate(distances)}
    fraction = Normalize(0, 1)
    rare_events = SymLogNorm(linthresh=0.0001, vmin=0, vmax=1)
    largest_difference = max(abs(pt.metrics["uf_minus_zero_slack_rate"]) for pt in points)
    difference_limit = max(0.001, largest_difference)
    differences = Normalize(-difference_limit, difference_limit)

    def heatmaps(filename, heading, panels, note):
        rows = (len(panels) + 1) // 2
        fig, axes = plt.subplots(rows, 2, figsize=(12, 4.4 * rows), layout="constrained")
        for ax, (key, title, scale, unit) in zip(axes.flat, panels):
            grid = np.full((len(rates), len(distances)), np.nan)
            for pt in points:
                grid[rate_rows[pt.percent], distance_cols[pt.distance]] = pt.metrics[key]
            cmap = "PuOr_r" if key == "uf_minus_zero_slack_rate" else "viridis"
            image = ax.imshow(np.ma.masked_invalid(grid), origin="lower", aspect="auto",
                              interpolation="nearest", norm=scale,
                              cmap=plt.get_cmap(cmap).with_extremes(bad="#eeeeee"))
            for row, col in np.argwhere(np.isposinf(grid)):
                ax.text(col, row, "∞", ha="center", va="center", fontsize=8)
            ax.set_xticks(range(len(distances)), distances)
            ax.set_yticks(range(len(rates)), [f"{p:g}" for p in rates])
            ax.tick_params(labelsize=8, length=0)
            ax.set(title=title, xlabel="Code distance d", ylabel="Sampled bit-flip rate p (%)")
            colorbar = fig.colorbar(image, ax=ax, label=unit, shrink=0.95)
            colorbar.ax.tick_params(labelsize=8)
        fig.suptitle(heading)
        fig.supxlabel(note, fontsize=9)
        fig.savefig(folder / filename, dpi=180)
        plt.close(fig)

    heatmaps("decoder_comparison.png", "Zero-slack matching and union-find on the same shots", [
        ("zero_slack_failure_rate", "Zero-slack logical failures", rare_events, "Fraction of shots"),
        ("uf_failure_rate", "Union-find logical failures", rare_events, "Fraction of shots"),
        ("uf_minus_zero_slack_rate", "Union-find minus zero-slack failure rate", differences,
         "Difference in failure fraction"),
        ("decoder_disagreement_rate", "Exactly one decoder fails", rare_events, "Fraction of shots"),
    ], "Paired counts and pointwise confidence intervals are in analysis_metrics.csv.")

    heatmaps("wrong_correction_opportunity.png", "When a wrong correction fits the union-find weight", [
        ("wrong_fits_rate", "Wrong correction fits", fraction, "Fraction of shots"),
        ("wrong_fits_positive_gap_rate", "Wrong correction fits despite a positive gap",
         fraction, "Fraction of shots"),
        ("uf_success_with_wrong_fit_rate", "Union-find succeeds and a wrong correction fits",
         fraction, "Fraction of shots"),
        ("uf_failure_given_wrong_fit", "Union-find fails when a wrong correction fits",
         fraction, "Fraction among shots where it fits"),
    ], "A wrong correction fits when Δ ≤ |C| − W*. Gray cells have no estimate.")

    largest_p99 = max(pt.metrics["p99_excess_per_d"] for pt in points)
    normalized_excess = Normalize(0, max(0.1, largest_p99))
    heatmaps("excess_weight_percentiles.png", "Distribution of union-find excess weight", [
        ("nonminimum_weight_rate", "Union-find uses extra weight", fraction, "Fraction of shots"),
        ("median_excess_per_d", "Median excess", normalized_excess, "Excess weight / d"),
        ("p95_excess_per_d", "95th-percentile excess", normalized_excess, "Excess weight / d"),
        ("p99_excess_per_d", "99th-percentile excess", normalized_excess, "Excess weight / d"),
    ], "The three percentiles use the same scale in units of code distance.")

    heatmaps("budget_exceedance.png", f"Reference budgets at α = {alpha:g} and ε = {epsilon:g}", [
        ("exceeds_alpha_rate", "Exceeds additive budget αd", fraction, "Fraction of shots"),
        ("exceeds_epsilon_rate", "Exceeds multiplicative budget εW*", fraction, "Fraction of shots"),
        ("success_exceeds_alpha_rate", "Succeeds and exceeds additive budget", fraction, "Fraction of shots"),
        ("success_exceeds_epsilon_rate", "Succeeds and exceeds multiplicative budget",
         fraction, "Fraction of shots"),
    ], "Every panel uses all shots at its (d, p) as the denominator.")

    finite_thresholds = [
        pt.metrics[f"epsilon_for_{target}pct"] for pt in points for target in FAILURE_TARGETS
        if np.isfinite(pt.metrics[f"epsilon_for_{target}pct"])
    ]
    epsilon_scale = SymLogNorm(linthresh=0.05, vmin=0, vmax=max([0.05, *finite_thresholds]))
    heatmaps("critical_epsilon.png", "Multiplicative slack needed to reach each failure rate", [
        *((f"epsilon_for_{target}pct", f"ε for at least {target}% worst-case failure",
           epsilon_scale, "Smallest ε") for target in FAILURE_TARGETS),
        ("infinite_critical_epsilon_rate", "Failure unavailable at any finite ε", fraction,
         "Fraction of shots"),
    ], "∞ marks a failure target that no finite ε reaches in the saved shots.")

    max_density = max(pt.metrics["mean_minimum_per_qubit"] for pt in points)
    heatmaps("weight_and_gap_scaling.png", "Scaling of the minimum weight and logical gap", [
        ("mean_minimum_per_qubit", "Mean minimum correction weight / d²",
         Normalize(0, max(0.01, max_density)), "Mean W* / d²"),
        ("mean_gap_per_d", "Mean logical gap / d", fraction, "Mean Δ / d"),
    ], "Read across a row to see how the normalized means change with distance at fixed p.")


# 5. Command-line entry point

def main(argv=None):
    """Run a project command from the terminal or an explicit list in a notebook."""
    in_kernel = Path(sys.argv[0]).stem in {"colab_kernel_launcher", "ipykernel_launcher"}
    if argv is None:
        # A notebook cell inherits the kernel's flags and connection filename.
        # IPython's %run sets argv[0] to the script, so its arguments still work.
        argv = [] if in_kernel else sys.argv[1:]
    if not argv:
        validate_small_code()
        if in_kernel:
            print("\nFor the full study, run these in the next notebook cell:")
            print('  main(["run", "--full", "--out", "study"])')
            print('  main(["plot", "--out", "study"])')
        else:
            print("\nFor the full study, enter these commands in the project terminal:")
            print("  python qec_union_find_and_slack.py run --full --out study")
            print("  python qec_union_find_and_slack.py plot --out study")
        return

    parser = argparse.ArgumentParser(prog="qec_union_find_and_slack.py", description="EECE 435 Union decoder")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("validate", help="Check exact weights and decoder behavior.")
    check.add_argument("--threshold", action="store_true", help="Also scan around p = 10.3%%.")
    check.add_argument("--shots", type=int, default=12000, help="Threshold shots per (d, p).")
    run = commands.add_parser("run", help="Simulate and save one file per (d, p).")
    run.add_argument("--full", action="store_true", help="Use the team plan's full sweep.")
    run.add_argument("--distances", nargs="+", type=int, help="Override the odd distances.")
    run.add_argument("--percent", nargs="+", type=float,
                     help="Override physical rates in percent (for example, 0.5 1.5 2.5).")
    run.add_argument("--shots", type=int, help="Override the shots per (d, p).")
    for cmd in (check, run):
        cmd.add_argument("--seed", type=int, default=435, help="Seed for the noise samples.")
    plot = commands.add_parser("plot", help="Create CSV tables and figures from saved shots.")
    plot.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="α for the excess-weight comparison.")
    plot.add_argument("--epsilon", type=float, default=DEFAULT_EPSILON, help="ε for the excess-weight comparison.")
    for cmd in (check, run, plot):
        cmd.add_argument("--out", type=Path, default=Path("decoder_results"), help="Results directory.")
    args = parser.parse_args(argv)
    if args.command == "plot":
        if not all(np.isfinite(v) and v >= 0 for v in (args.alpha, args.epsilon)):
            parser.error("Reference slacks must be finite and nonnegative.")
        points = sorted(
            (Point.load(path, args.alpha, args.epsilon) for path in args.out.glob("d*_p*.npz")),
            key=lambda pt: (pt.distance, pt.percent),
        )
        if not points:
            parser.error(f"No saved shots in {args.out}. Use the run command first.")
        write_tables(args.out, points)
        make_figures(args.out, points, args.alpha, args.epsilon)
        print(f"Wrote summaries and figures for {len(points)} points in {args.out}.")
        analysis = args.out / "analysis"
        analysis.mkdir(exist_ok=True)
        write_analysis_tables(analysis, points, args.alpha, args.epsilon)
        make_analysis_figures(analysis, points, args.alpha, args.epsilon)
        print(f"Wrote detailed analysis in {analysis}.")
        return

    if args.seed < 0 or (args.shots is not None and args.shots < 1):
        parser.error("Use a nonnegative seed and at least one shot.")
    if args.command == "validate":
        validate_small_code()
        if args.threshold:
            validate_threshold(args.shots, args.seed, args.out)
        return

    distances = args.distances or (range(5, 42, 4) if args.full else (5, 9, 13))
    rates = args.percent or (FULL_RATES if args.full else STUDY_RATES)
    shots = args.shots or (100_000 if args.full else 500)
    if any(d < 3 or d % 2 == 0 for d in distances):
        parser.error("All distances must be odd integers of at least 3.")
    # The random stream is keyed by the rate in hundredths of a percent.
    if any(not 0 <= p <= 100 or p != round(p, 2) for p in rates):
        parser.error("Physical rates must be between 0 and 100 with at most two decimal places.")
    validate_small_code()
    args.out.mkdir(parents=True, exist_ok=True)
    for d in sorted(set(distances)):
        code = RotatedCode.build(d)
        for p in sorted(set(rates)):
            run_point(code, p, shots, args.seed, args.out)


if __name__ == "__main__":
    main()

"""
run this if you want to run it in one go on one core:
    python qec_union_find_and_slack.py run --full --out "Results_full"
    
run these in different terminals if you want to use multiple cores:
    python qec_union_find_and_slack.py run --full --percent 2 6 12 --out "Results_full"
    python qec_union_find_and_slack.py run --full --percent 3 7 10 --out "Results_full"
    python qec_union_find_and_slack.py run --full --percent 4 5 11 --out "Results_full"
    python qec_union_find_and_slack.py run --full --percent 8 9 --out "Results_full"
    python qec_union_find_and_slack.py run --full --percent 0.5 1.5 2.5 --out "Results_full"


When all runs are finished, run this to plot the graphs:
    python qec_union_find_and_slack.py plot --out "Results_full"
"""
