import csv
import tempfile
import unittest
from itertools import groupby, product
from pathlib import Path
from unittest.mock import patch

from matplotlib.container import BarContainer
import numpy as np
from scipy.integrate import quad
from scipy.stats import gamma

from calc import (GammaModel, SummaryRow, check_monotonicity, classify_samples, compare_group,
                  compare_methods, relative_error, run_experiments, summarize)
from main import main
from plotting import plot_boundaries, plot_d_comparison, plot_sample_histogram


def make_case(**options):
    settings = dict(
        k_values=[1], massive_k=None, theta_values=[1], N_values=[24],
        alpha_values=[0, 0.5, 2], replays=12, seed=20261115,
    )
    case, = run_experiments(**(settings | options))
    return case


def integrate_intervals(pdf, boundaries):
    edges = (0, *boundaries, np.inf)
    return np.array([quad(pdf, left, right, epsabs=1e-10)[0]
                     for left, right in zip(edges[:-1], edges[1:], strict=True)])


class CalculationTests(unittest.TestCase):
    def test_theoretical_boundaries_and_discrepancy_integrate_the_mixture(self):
        for group in ((0.4,), (1, 2, 6), (0.4, 2, 6)):
            with self.subTest(group=group):
                case = make_case(massive_k=group, theta_values=[2], alpha_values=[0])
                theory = case.theory
                weights = np.array(case.quotas) / case.N
                shapes = np.array(group)
                component_means = gamma.mean(shapes, scale=case.theta)
                mean = np.dot(weights, component_means)
                variance = np.dot(
                    weights, gamma.var(shapes, scale=case.theta) + (component_means - mean)**2,
                )
                self.assertAlmostEqual(theory.shape, mean**2 / variance)
                self.assertAlmostEqual(theory.scale, variance / mean)

                components = gamma(shapes, scale=case.theta)

                def mixture_pdf(x):
                    return weights @ components.pdf(x)

                a, b = theory.boundaries
                self.assertLess(a, b)
                mixture_cdf = weights @ gamma.cdf([a, b], shapes[:, None], scale=case.theta)
                self.assertAlmostEqual(1 - (1 - mixture_cdf[0])**3, 0.33)
                self.assertAlmostEqual(mixture_cdf[1]**3, 0.66)
                minimum_area = quad(
                    lambda x: 3 * (weights @ components.sf(x))**2 * mixture_pdf(x), 0, a,
                    epsabs=1e-10,
                )[0]
                maximum_area = quad(
                    lambda x: 3 * (weights @ components.cdf(x))**2 * mixture_pdf(x), 0, b,
                    epsabs=1e-10,
                )[0]
                self.assertAlmostEqual(minimum_area, 0.33)
                self.assertAlmostEqual(maximum_area, 0.66)

                reference = gamma(theory.shape, scale=theory.scale)
                probabilities = integrate_intervals(reference.pdf, theory.boundaries)
                mixture_probabilities = integrate_intervals(mixture_pdf, theory.boundaries)
                np.testing.assert_allclose(theory.probabilities, probabilities)
                np.testing.assert_allclose(theory.mixture_probabilities, mixture_probabilities)
                self.assertAlmostEqual(
                    theory.error, np.sum(np.abs(mixture_probabilities - probabilities) / probabilities),
                )
                if len(group) == 1:
                    self.assertAlmostEqual(theory.error, 0)
                else:
                    self.assertGreater(theory.error, 0)

    def test_each_replay_uses_its_own_fit_and_fixed_reference(self):
        case = make_case(massive_k=(1, 2, 6), noise_mode='gaussian')
        for labels in case.component_indices:
            np.testing.assert_array_equal(np.bincount(labels), case.quotas)

        for scenario in case.noise_results:
            self.assertTrue(np.all(scenario.boundaries[:, 0] < scenario.boundaries[:, 1]))
            self.assertGreater(np.ptp(scenario.boundaries[:, 0]), 0)
            for index, sample in enumerate(scenario.samples):
                mean, variance = sample.mean(), sample.var()
                shape, scale = mean**2 / variance, variance / mean
                a, b = scenario.boundaries[index]
                limits = gamma.cdf([a, b], shape, scale=scale)
                self.assertAlmostEqual(1 - (1 - limits[0])**3, 0.33)
                self.assertAlmostEqual(limits[1]**3, 0.66)
                self.assertAlmostEqual(scenario.shapes[index], shape)
                self.assertAlmostEqual(scenario.scales[index], scale)

                counts = np.bincount(
                    [0 if x <= a else 2 if x >= b else 1 for x in sample], minlength=3,
                )
                cumulative = gamma.cdf([a, b], case.theory.shape, scale=case.theory.scale)
                probabilities = np.diff(np.r_[0, cumulative, 1])
                np.testing.assert_array_equal(scenario.counts[index], counts)
                np.testing.assert_allclose(scenario.fractions[index], counts / case.N)
                np.testing.assert_allclose(scenario.probabilities[index], probabilities)
                self.assertAlmostEqual(
                    scenario.errors[index], sum(abs(counts / case.N - probabilities) / probabilities),
                )
                np.testing.assert_allclose(scenario.contributions[index],
                                           abs(counts / case.N - probabilities) / probabilities)
            self.assertAlmostEqual(scenario.mean_error, scenario.errors.mean())
            self.assertAlmostEqual(scenario.std_error, scenario.errors.std())

    def test_inverse_transform_for_each_component(self):
        model = GammaModel((1, 2, 6), 2, 24)
        samples, labels = model.draw(3, np.random.default_rng(42))
        replay_rng = np.random.default_rng(42)
        replay_rng.permuted(np.broadcast_to(np.repeat(np.arange(3), 8), (3, 24)), axis=1)
        uniform = replay_rng.random((3, 24))
        np.testing.assert_allclose(gamma.cdf(samples, np.array([1, 2, 6])[labels], scale=2),
                                   uniform)

    def test_old_example_matches_the_three_integrals(self):
        reference = gamma(27 / 23, scale=23 / 9)
        p = integrate_intervals(reference.pdf, (0.3465080573764192, 6.053692166578364))
        self.assertAlmostEqual(relative_error(np.array([4, 17, 3]) / 24, p), 1.1461234423685183)

    def test_zero_variance_identifies_the_replay(self):
        with patch('calc.GammaModel.draw', return_value=(np.ones((2, 24)), None)):
            with self.assertRaisesRegex(ValueError, 'N=24, α=0, повтор 1: нулевая дисперсия'):
                make_case(replays=2, noise_mode='gaussian', alpha_values=(0,))

    def test_classification_counts_boundary_values_once(self):
        samples = np.array([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]])
        counts = classify_samples(samples, np.array([[1, 3], [2, 4]]))
        np.testing.assert_array_equal(counts, [[2, 1, 2], [3, 1, 1]])
        self.assertAlmostEqual(relative_error([0.25, 0.5, 0.25], [0.2, 0.6, 0.2]), 2 / 3)

    def test_gaussian_uses_the_same_clean_samples_and_standard_noise_across_alphas(self):
        case = make_case(noise_mode='gaussian')
        reordered = make_case(noise_mode='gaussian', alpha_values=(2, 0, 0.5))
        clean, moderate, strong = case.noise_results
        np.testing.assert_array_equal(clean.samples, case.clean_samples)
        np.testing.assert_array_equal(case.clean_samples, reordered.clean_samples)
        np.testing.assert_array_equal(strong.samples, reordered.noise_results[0].samples)
        mask = moderate.samples > 0
        standard_noise = (moderate.samples[mask] - clean.samples[mask]) / moderate.alpha
        np.testing.assert_allclose(
            strong.samples[mask], np.maximum(0, clean.samples[mask] + 2 * standard_noise),
        )
        self.assertGreater(np.count_nonzero(strong.samples == 0), 0)

    def test_adversarial_accepts_only_growth_and_keeps_previous_sample_on_failure(self):
        options = dict(alpha_values=[0, 1e-30, 0.5, 2], max_noise_attempts=1)
        case = make_case(**options)
        repeated = make_case(**options)
        self.assertEqual(case.noise_mode, 'adversarial')
        clean, tiny, moderate, strong = case.noise_results
        self.assertFalse(tiny.accepted.any())
        np.testing.assert_array_equal(tiny.effective_alphas, clean.effective_alphas)
        np.testing.assert_array_equal(tiny.samples, clean.samples)
        self.assertTrue(moderate.accepted.any() or strong.accepted.any())
        for previous, current in zip(case.noise_results, case.noise_results[1:]):
            accepted = current.accepted
            np.testing.assert_array_equal(current.errors > previous.errors, accepted)
            np.testing.assert_array_equal(current.samples[~accepted], previous.samples[~accepted])
            np.testing.assert_array_equal(
                current.boundaries[~accepted], previous.boundaries[~accepted],
            )
            np.testing.assert_array_equal(
                current.effective_alphas[~accepted], previous.effective_alphas[~accepted],
            )
            self.assertTrue(np.all(current.effective_alphas[accepted] == current.alpha))
        for original, replay in zip(case.noise_results, repeated.noise_results):
            np.testing.assert_array_equal(original.samples, replay.samples)
            np.testing.assert_array_equal(original.errors, replay.errors)

    def test_rejects_undersized_samples_or_unequal_quotas(self):
        for settings in ({'N_values': [1]}, {'massive_k': [1, 2, 6], 'N_values': [22]}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                make_case(**settings)


class RestoredMethodsTests(unittest.TestCase):
    def test_equal_probabilities_and_equal_widths_with_fixed_quotas(self):
        for group, quotas in (((1,), (24,)), ((1, 2, 6), (8, 8, 8)), ((0.4, 5), (11, 13))):
            with self.subTest(group=group):
                model = GammaModel(group, 2, sum(quotas), quotas=quotas)
                second = model.theory(2)
                np.testing.assert_allclose(model.cdf(second.boundaries), [1/3, 2/3])
                np.testing.assert_allclose(second.mixture_probabilities, [1/3] * 3)
                for level in (0.5, 0.7):
                    third = model.theory(3, koef=level)
                    lo, hi = third.extremes
                    dist = gamma(group, scale=2)
                    self.assertAlmostEqual(1 - np.prod(dist.sf(lo)**quotas), level)
                    self.assertAlmostEqual(1 - np.prod(dist.cdf(hi)**quotas), level)
                    widths = np.diff([lo, *third.boundaries, hi])
                    np.testing.assert_allclose(widths, (hi - lo) / 3)

    def test_historical_bounds_and_probabilities(self):
        model = GammaModel((1, 2, 6), 1, 24)
        # Контрольный пример исходных разбиений из коммита 4c3a56c.
        second, third = model.theory(2), model.theory(3)
        np.testing.assert_allclose(second.boundaries, [1.14446026212605, 3.58911809687436])
        np.testing.assert_allclose(third.extremes, [0.141357441429315, 8.65756007243509])
        np.testing.assert_allclose(third.boundaries, [2.98009165176457, 5.81882586209983])
        np.testing.assert_allclose(third.mixture_probabilities, [0.60966478, 0.22419131, 0.1661439])
        larger = GammaModel((1, 2, 6), 1, 402)
        np.testing.assert_allclose(second.boundaries, larger.theory(2).boundaries)
        self.assertNotEqual(third.extremes, larger.theory(3).extremes)

    def test_same_samples_but_separate_counts_and_errors(self):
        for mode in ('adversarial', 'gaussian'):
            source = make_case(massive_k=(1, 2, 6), noise_mode=mode)
            cases = compare_methods(source)
            self.assertIs(cases[0], source)
            self.assertEqual([case.method for case in cases], [1, 2, 3])
            for case in cases[1:]:
                self.assertIs(case.clean_samples, source.clean_samples)
                a, b = case.theory.boundaries
                components = gamma(case.k_values, scale=case.theta)
                p = integrate_intervals(lambda x: components.pdf(x).mean(), (a, b))
                shared = source if mode == 'gaussian' else cases[1]
                for base, result in zip(shared.noise_results, case.noise_results, strict=True):
                    self.assertIs(result.samples, base.samples)
                    self.assertIs(result.effective_alphas, base.effective_alphas)
                    np.testing.assert_array_equal(result.accepted, base.accepted)
                    means = result.samples.mean(axis=1)
                    variances = result.samples.var(axis=1)
                    np.testing.assert_allclose(result.shapes, means**2 / variances)
                    np.testing.assert_allclose(result.scales, variances / means)
                    np.testing.assert_allclose(result.boundaries, np.tile((a, b), (12, 1)))
                    np.testing.assert_allclose(result.probabilities, np.tile(p, (12, 1)))
                    counts = np.array([np.histogram(row, [-np.inf, a, b, np.inf])[0]
                                       for row in base.samples])
                    np.testing.assert_array_equal(result.counts, counts)
                    errors = (np.abs(counts / case.N - p) / p).sum(axis=1)
                    np.testing.assert_allclose(result.errors, errors, atol=1e-12)
                    self.assertAlmostEqual(result.mean_error, errors.mean())
                    self.assertAlmostEqual(result.std_error, errors.std())

    def test_pair_retries_are_reproducible_bounded_and_do_not_mutate_method_one(self):
        source = make_case(massive_k=(1, 2, 6), alpha_values=(1, 0, 1e-30, 0.2),
                           max_noise_attempts=3, replays=100)
        saved = [(s.samples.copy(), s.errors.copy()) for s in source.noise_results]
        first, second, third = compare_methods(source)
        repeated = compare_methods(source)
        self.assertIs(first, source)
        for scenario, (samples, errors) in zip(first.noise_results, saved, strict=True):
            np.testing.assert_array_equal(scenario.samples, samples)
            np.testing.assert_array_equal(scenario.errors, errors)
        self.assertFalse(np.array_equal(first.noise_results[0].samples, second.noise_results[0].samples))
        for case in (second, third):
            self.assertEqual([s.alpha for s in case.noise_results], [1, 0, 1e-30, 0.2])
            scenarios = sorted(case.noise_results, key=lambda s: s.alpha)
            np.testing.assert_array_equal(scenarios[0].samples, source.clean_samples)
            np.testing.assert_array_equal(scenarios[1].candidate_attempts, 3)
            self.assertFalse(scenarios[1].accepted.any())
            for prev, cur in zip(scenarios, scenarios[1:]):
                self.assertTrue(np.all(cur.errors >= prev.errors - 1e-12))
                self.assertTrue(np.all(cur.candidate_attempts <= 3))
                self.assertTrue(np.all(cur.selected_attempt <= cur.candidate_attempts))
                np.testing.assert_array_equal(cur.accepted, cur.selected_attempt > 0)
                keep = ~cur.accepted
                np.testing.assert_array_equal(cur.samples[keep], prev.samples[keep])
                np.testing.assert_array_equal(cur.effective_alphas[keep], prev.effective_alphas[keep])
            for a, b in zip(case.noise_results, repeated[case.method-1].noise_results, strict=True):
                np.testing.assert_array_equal(a.samples, b.samples)

    def test_default_grid_has_strict_growth_with_alpha_and_decline_with_n(self):
        experiments = run_experiments(
            k_values=(), massive_k=((1,), (5,), (1, 2, 6)), theta_values=(1,),
            N_values=(24, 102, 402), alpha_values=(0, 0.2, 0.5, 1), replays=2000, seed=20261115,
        )
        for group, cases in groupby(experiments, key=lambda case: case.k_values):
            rows = {1: [], 2: [], 3: []}
            for triple in compare_group(cases):
                for case in triple:
                    rows[case.method].extend(summarize(case))
            for method, points in rows.items():
                with self.subTest(group=group, method=method):
                    checks = check_monotonicity(points)
                    self.assertEqual(len(checks), 34)
                    self.assertEqual([c for c in checks if c.status != 'pass'], [])

    def test_invalid_extreme_level_or_reversed_bounds(self):
        model = GammaModel([1], 1, 2)
        for koef in (0, 1, 0.8, np.nan):
            with self.subTest(koef=koef), self.assertRaisesRegex(ValueError, 'koef'):
                model.theory(3, koef=koef)


class TrendTests(unittest.TestCase):
    @staticmethod
    def point(n, alpha, mean, std, repeats=10):
        return SummaryRow(n, alpha, 0, mean, std, 42, repeats, 'adversarial')

    def test_both_metrics_in_both_directions_even_for_unsorted_points(self):
        rows = [self.point(48, 1, 2, 1), self.point(24, 0, 3, 2),
                self.point(24, 1, 4, 3), self.point(48, 0, 1, 0.5)]
        checks = check_monotonicity(rows)
        self.assertEqual(len(checks), 8)
        self.assertEqual({check.status for check in checks}, {'pass'})

    def test_strict_comparisons_and_missing_directions(self):
        rows = [self.point(10, 0, 1, 2), self.point(10, 1, 1, 1),
                self.point(10, 2, 1 + 1e-12, 1)]
        checks = check_monotonicity(rows)
        self.assertEqual([c.status for c in checks if c.axis == 'alpha'],
                         ['fail', 'fail', 'pass', 'fail'])
        self.assertEqual({c.status for c in checks if c.axis == 'N'}, {'insufficient'})
        checks = check_monotonicity([self.point(10, 1, 1, 2, 1), self.point(20, 1, 2, 1, 1)])
        self.assertEqual([c.status for c in checks if c.axis == 'N'], ['fail', 'insufficient'])


class ReportTests(unittest.TestCase):
    def test_gaussian_comparison_keeps_both_scales_and_custom_extreme_level(self):
        with tempfile.TemporaryDirectory() as directory:
            root = main(massive_k=(1, 5), theta_values=(2, 0.5), N_values=(12,),
                        alpha_values=(0.2,), replays=4, noise_mode='gaussian', koef=0.55,
                        results_root=directory)
            self.assertFalse(list(root.rglob('noise_selection*')))
            comparison = self.read_csv(root / 'comparison_D' / 'comparison_D.csv')
            self.assertEqual([float(r['theta']) for r in comparison], [0.5, 2])
            for row in comparison:
                theta = float(row['theta'])
                for method in (1, 2, 3):
                    folder = root / f'method_{method}' / 'k_1_5'
                    summary, = self.read_csv(folder / f'comparison_theta_{theta:g}.csv')
                    self.assertEqual(summary['mean_delta'], row[f'D_method_{method}'])
                third = root / 'method_3' / 'k_1_5' / f'theory_theta_{theta:g}'
                theory, = self.read_csv(third / 'N_12' / 'theoretical_areas.csv')
                reference = gamma([1, 5], scale=theta)
                self.assertAlmostEqual(1 - np.prod(reference.sf(float(theory['x_min']))**6), 0.55)
                self.assertAlmostEqual(1 - np.prod(reference.cdf(float(theory['x_max']))**6), 0.55)

    def test_each_group_exports_consistent_delta_tables_plots_and_trends(self):
        sizes = (12, 6)
        alphas = (0.5, 0)
        groups = ((1,), (1, 2, 6))
        plotted = {}

        def capture_comparison(rows, *, k_values, theta):
            figure = plot_d_comparison(rows, k_values=k_values, theta=theta)
            self.assertEqual(len(figure.axes), 2)
            for metric, ax in zip(('mean_delta', 'std_delta'), figure.axes, strict=True):
                self.assertEqual(len(ax.lines), len(alphas))
                for line in ax.lines:
                    alpha = float(line.get_label().removeprefix('α='))
                    self.assertEqual(list(line.get_xdata()), sorted(sizes))
                    for n, value in zip(line.get_xdata(), line.get_ydata(), strict=True):
                        plotted[rows[0].method, k_values, n, alpha, metric] = value
            return figure

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch('main.plot_d_comparison', side_effect=capture_comparison):
                main(massive_k=groups, N_values=sizes, alpha_values=alphas, replays=3,
                     results_root=root)
            self.assertEqual({p.name for p in root.iterdir()},
                             {'method_1', 'method_2', 'method_3', 'comparison_D'})
            comparison = root / 'comparison_D'
            self.assertEqual({p.name for p in comparison.iterdir()},
                             {'comparison_D.csv', 'comparison_D.png'})
            self.assert_png(comparison / 'comparison_D.png')
            totals = self.read_csv(comparison / 'comparison_D.csv')
            self.assertEqual(len(totals), len(groups) * len(sizes) * len(alphas))
            means = {(r['k'], float(r['theta']), int(r['N']), float(r['alpha'])): r for r in totals}
            for method, k_values in product((1, 2, 3), groups):
                name = '_'.join(map(str, k_values))
                group = root / f'method_{method}' / f'k_{name}'
                for stem in ('comparison', 'statistics', 'monotonicity', 'theory'):
                    self.assert_png(group / f'{stem}_theta_1.png')
                checks = self.read_csv(group / 'monotonicity_theta_1.csv')
                self.assertEqual(len(checks), 8)
                for c in checks:
                    a, b = float(c['value_before']), float(c['value_after'])
                    ok = b > a if c['axis'] == 'alpha' else b < a
                    self.assertEqual(c['status'], 'pass' if ok else 'fail')
                statistics = self.read_csv(group / 'statistics_theta_1.csv')
                self.assertEqual([int(row['N']) for row in statistics], sorted(sizes))
                details = self.read_csv(group / 'probabilities_theta_1.csv')
                self.assertEqual(len(details), len(sizes) * len(alphas) * 3)
                for stats in statistics:
                    n = int(stats['N'])
                    for alpha in alphas:
                        self.assert_png(group / f'delta_theta_1_N_{n}_alpha_{alpha:g}.png')
                        folder = group / f'alpha_{alpha:g}' / f'N_{n}'
                        for stem in ('boundaries', 'sample_histogram', 'initial_histogram',
                                     'replay_histograms'):
                            self.assert_png(next(folder.glob(f'{stem}_*.png')))
                        for prefix in ('samples', 'noise_selection'):
                            saved = next(folder.glob(f'{prefix}_*.csv'))
                            if method == 3:
                                paired = root / 'method_2' / saved.relative_to(root / 'method_3')
                                self.assertEqual(saved.read_bytes(), paired.read_bytes())
                            if prefix == 'noise_selection':
                                data = self.read_csv(saved)
                                self.assertEqual('selected_attempt' in data[0], method != 1)
                        recs = [r for r in details if int(r['N']) == n and float(r['alpha']) == alpha]
                        self.assertEqual([int(r['replay']) for r in recs], [1, 2, 3])
                        self.assertEqual(recs, self.read_csv(next(folder.glob('replays_*.csv'))))
                        deltas = []
                        for record in recs:
                            total = 0
                            for area in ('left', 'middle', 'right'):
                                p = float(record[f'p_reference_{area}'])
                                q = int(record[f'{area}_count']) / n
                                self.assertEqual(q, float(record[f'p_hat_{area}']))
                                value = abs(q - p) / p
                                self.assertAlmostEqual(value, float(record[f'contribution_{area}']))
                                total += value
                            self.assertAlmostEqual(float(record['delta']), total)
                            deltas.append(total)
                        self.assertAlmostEqual(float(stats[f'M_delta_alpha_{alpha:g}']),
                                               np.mean(deltas))
                        self.assertAlmostEqual(float(stats[f'sigma_delta_alpha_{alpha:g}']),
                                               np.std(deltas))
                        point = means[', '.join(map(str, k_values)), 1, n, alpha]
                        self.assertAlmostEqual(float(point[f'D_method_{method}']), np.mean(deltas))
                rows = self.read_csv(group / 'comparison_theta_1.csv')
                self.assertEqual(len(rows), len(sizes) * len(alphas))
                for row in rows:
                    for metric in ('mean_delta', 'std_delta'):
                        key = method, k_values, int(row['N']), float(row['alpha']), metric
                        self.assertEqual(plotted[key], float(row[metric]))
                if method == 3:
                    summary = self.read_csv(group / 'theory_theta_1.csv')
                    self.assertEqual([int(record['N']) for record in summary], sorted(sizes))
                    for record in summary:
                        folder = group / 'theory_theta_1' / f"N_{record['N']}"
                        self.assert_png(folder / 'intervals.png')
                        full, = self.read_csv(folder / 'theoretical_areas.csv')
                        for key in ('x_min', 'gamma_1', 'gamma_2', 'x_max', 'D_sum'):
                            self.assertEqual(record[key], full[key])

    def test_main_exports_same_boundaries_and_discrepancy_in_csv_and_figures(self):
        case = make_case(massive_k=(1, 2, 6), alpha_values=(0, 0.5), replays=5)
        components = gamma(case.k_values, scale=case.theta)
        weights = np.array(case.quotas) / case.N
        reference = gamma(case.theory.shape, scale=case.theory.scale)
        mix_probabilities = integrate_intervals(
            lambda x: weights @ components.pdf(x), case.theory.boundaries,
        )
        probabilities = integrate_intervals(reference.pdf, case.theory.boundaries)
        theoretical_d = np.sum(np.abs(mix_probabilities - probabilities) / probabilities)

        def capture_boundaries(experiment, scenario=None):
            figure = plot_boundaries(experiment, scenario)
            bounds = experiment.theory.boundaries if scenario is None else scenario.boundaries[0]
            self.assert_vertical_lines(figure, bounds)
            if experiment.method != 1:
                x, y = figure.axes[0].lines[0].get_data()
                np.testing.assert_allclose(y, components.cdf(x[:, None]) @ weights)
                if experiment.method == 3:
                    self.assert_vertical_lines(figure, experiment.theory.extremes)
            elif scenario is None:
                minimum, maximum = figure.axes[0].lines[:2]
                for line, probability in ((minimum, components.sf), (maximum, components.cdf)):
                    x = line.get_xdata()
                    density = components.pdf(x[:, None]) @ weights
                    cumulative = probability(x[:, None]) @ weights
                    np.testing.assert_allclose(line.get_ydata(), 3 * cumulative**2 * density)
            return figure

        def capture_histogram(experiment, scenario):
            figure = plot_sample_histogram(experiment, scenario)
            self.assert_vertical_lines(figure, scenario.boundaries[0])
            count_series = [
                bars.datavalues for ax in figure.axes for bars in ax.containers
                if isinstance(bars, BarContainer) and len(bars.datavalues) == 3
            ]
            self.assertEqual(len(count_series), 2)
            for counts in (experiment.N * scenario.probabilities[0], scenario.counts[0]):
                self.assertTrue(any(np.allclose(counts, series) for series in count_series))
            return figure

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch('main.plot_boundaries', side_effect=capture_boundaries),
                patch('main.plot_sample_histogram', side_effect=capture_histogram),
            ):
                saved = main(
                    massive_k=(1, 2, 6), N_values=(24,), alpha_values=(0, 0.5),
                    replays=5, results_root=root,
                )
            self.assertEqual(saved, root)
            group = root / 'method_1' / 'k_1_2_6'
            theory_dir = group / 'theory_theta_1' / 'N_24'
            theory, = self.read_csv(theory_dir / 'theoretical_areas.csv')
            self.assertAlmostEqual(float(theory['D_sum']), theoretical_d)
            np.testing.assert_allclose(
                [float(theory['gamma_1']), float(theory['gamma_2'])], case.theory.boundaries,
            )
            self.assert_png(theory_dir / 'boundaries.png')
            summary = self.read_csv(group / 'comparison_theta_1.csv')
            self.assertEqual(len(summary), len(case.noise_results))
            self.assertGreater(len({row['mean_delta'] for row in summary}), 1)
            for row, scenario in zip(summary, case.noise_results):
                self.assertEqual(float(row['alpha']), scenario.alpha)
                expected_errors = [
                    relative_error(fractions, integrate_intervals(reference.pdf, bounds))
                    for fractions, bounds in zip(scenario.fractions, scenario.boundaries, strict=True)
                ]
                self.assertAlmostEqual(float(row['std_delta']), np.std(expected_errors))
                self.assertEqual(int(row['fallback_count']),
                                 np.count_nonzero(scenario.effective_alphas != scenario.alpha))
                self.assertAlmostEqual(float(row['mean_delta']), np.mean(expected_errors))
                output = group / f'alpha_{scenario.alpha:g}' / 'N_24'
                suffix = '_k_1_2_6_theta_1_N_24'
                for name in ('boundaries', 'sample_histogram', 'initial_histogram',
                             'replay_histograms'):
                    self.assert_png(output / f'{name}{suffix}.png')

                replays = self.read_csv(output / f'replays{suffix}.csv')
                self.assertEqual(len(replays), 5)
                samples = self.read_csv(output / f'samples{suffix}.csv')
                self.assertEqual(len(samples), 5 * case.N)
                self.assertEqual(len(self.read_csv(output / f'noise_selection{suffix}.csv')), 5)
                for index, replay in enumerate(replays):
                    boundaries = [float(replay['gamma_1']), float(replay['gamma_2'])]
                    self.assertEqual(int(replay['replay']), index + 1)
                    np.testing.assert_allclose(boundaries, scenario.boundaries[index])
                    self.assertAlmostEqual(float(replay['delta']), scenario.errors[index])
                    self.assertAlmostEqual(float(replay['delta']), expected_errors[index])

    def assert_vertical_lines(self, figure, boundaries):
        x_values = []
        for ax in figure.axes:
            for line in ax.lines:
                coordinates = line.get_xdata()
                if len(coordinates) == 2 and coordinates[0] == coordinates[1]:
                    x_values.append(coordinates[0])
        for boundary in boundaries:
            self.assertTrue(any(np.isclose(x, boundary, rtol=1e-12, atol=0) for x in x_values))

    def assert_png(self, path):
        with path.open('rb') as image:
            self.assertEqual(image.read(8), b'\x89PNG\r\n\x1a\n')

    @staticmethod
    def read_csv(path):
        with path.open(newline='', encoding='utf-8') as handle:
            return list(csv.DictReader(handle))


if __name__ == '__main__':
    unittest.main()
