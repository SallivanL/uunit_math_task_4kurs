import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from matplotlib.container import BarContainer
import numpy as np
from scipy.integrate import quad
from scipy.stats import gamma

from calc import (GammaModel, SummaryRow, check_monotonicity, classify_samples, relative_error,
                  run_experiments, summarize)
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
                self.assertAlmostEqual(scenario.gamma_errors[index],
                                       relative_error(counts / case.N, probabilities))
                self.assertAlmostEqual(
                    scenario.errors[index], sum(abs(counts / case.N - 0.33) / 0.33),
                )
                np.testing.assert_allclose(scenario.contributions[index],
                                           abs(counts / case.N - 0.33) / 0.33)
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
            before = relative_error(previous.fractions, previous.probabilities)
            after = relative_error(current.fractions, current.probabilities)
            np.testing.assert_array_equal(after > before, accepted)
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

    def test_report_reference_cannot_influence_noise_selection(self):
        case = make_case()
        with patch('calc.DELTA_REFERENCE', 0.25):
            other = make_case()
        self.assertEqual(summarize(case), summarize(other))
        for a, b in zip(case.noise_results, other.noise_results, strict=True):
            np.testing.assert_array_equal(a.samples, b.samples)
            np.testing.assert_array_equal(a.candidate_attempts, b.candidate_attempts)
            np.testing.assert_array_equal(a.probabilities, b.probabilities)
            np.testing.assert_array_equal(a.gamma_errors, b.gamma_errors)
            np.testing.assert_allclose(a.errors, np.abs(a.fractions - 0.33).sum(axis=1) / 0.33)
            np.testing.assert_allclose(b.errors, np.abs(b.fractions - 0.25).sum(axis=1) / 0.25)

    def test_rejects_undersized_samples_or_unequal_quotas(self):
        for settings in ({'N_values': [1]}, {'massive_k': [1, 2, 6], 'N_values': [22]}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                make_case(**settings)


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
                        plotted[k_values, rows[0].reference, n, alpha, metric] = value
            return figure

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch('main.plot_d_comparison', side_effect=capture_comparison):
                main(massive_k=groups, N_values=sizes, alpha_values=alphas, replays=3,
                     results_root=root)
            self.assertEqual(list(root.glob('comparison*')), [])
            for k_values, name in zip(groups, ('1', '1_2_6'), strict=True):
                group = root / f'k_{name}'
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
                fixed = group / 'delta_0.33'
                for stem in ('comparison', 'statistics', 'monotonicity'):
                    self.assert_png(fixed / f'{stem}_theta_1.png')
                fixed_stats = {int(r['N']): r for r in self.read_csv(fixed / 'statistics_theta_1.csv')}
                details = self.read_csv(group / 'probabilities_theta_1.csv')
                self.assertEqual(len(details), len(sizes) * len(alphas) * 3)
                for stats in statistics:
                    n = int(stats['N'])
                    for alpha in alphas:
                        self.assert_png(group / f'delta_theta_1_N_{n}_alpha_{alpha:g}.png')
                        folder = group / f'alpha_{alpha:g}' / f'N_{n}'
                        recs = [r for r in details if int(r['N']) == n and float(r['alpha']) == alpha]
                        self.assertEqual([int(r['replay']) for r in recs], [1, 2, 3])
                        self.assertEqual(recs, self.read_csv(next(folder.glob('replays_*.csv'))))
                        deltas = []
                        gamma_deltas = []
                        for record in recs:
                            total = 0
                            gamma_total = 0
                            for area in ('left', 'middle', 'right'):
                                p = float(record[f'p_reference_{area}'])
                                self.assertEqual(p, 0.33)
                                q = int(record[f'{area}_count']) / n
                                self.assertEqual(q, float(record[f'p_hat_{area}']))
                                value = abs(q - p) / p
                                gamma_p = float(record[f'p_gamma_{area}'])
                                gamma_total += abs(q - gamma_p) / gamma_p
                                self.assertAlmostEqual(value, float(record[f'contribution_{area}']))
                                total += value
                            self.assertAlmostEqual(float(record['delta']), total)
                            self.assertAlmostEqual(float(record['delta_gamma']), gamma_total)
                            deltas.append(total)
                            gamma_deltas.append(gamma_total)
                        for row, values, ref in ((stats, gamma_deltas, 'gamma'),
                                                 (fixed_stats[n], deltas, '0.33')):
                            self.assertEqual(row['reference'], ref)
                            self.assertAlmostEqual(float(row[f'M_delta_alpha_{alpha:g}']),
                                                   np.mean(values))
                            self.assertAlmostEqual(float(row[f'sigma_delta_alpha_{alpha:g}']),
                                                   np.std(values))
                for directory, ref in ((group, 'gamma'), (fixed, '0.33')):
                    rows = self.read_csv(directory / 'comparison_theta_1.csv')
                    self.assertEqual(len(rows), len(sizes) * len(alphas))
                    for row in rows:
                        self.assertEqual(row['reference'], ref)
                        for metric in ('mean_delta', 'std_delta'):
                            key = k_values, ref, int(row['N']), float(row['alpha']), metric
                            self.assertEqual(plotted[key], float(row[metric]))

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
            if scenario is None:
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
            group = root / 'k_1_2_6'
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
                    self.assertAlmostEqual(float(replay['delta_gamma']), expected_errors[index])
            self.assertEqual(list(root.rglob('*method*')), [])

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
