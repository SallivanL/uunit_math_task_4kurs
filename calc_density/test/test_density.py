import csv
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import exponnorm, gamma

from calc import (
    GammaModel, apply_noise, check_monotonicity, classify_samples,
    normalize_experiment_groups, run_experiments, summarize,
)
from main import main
from plotting import (
    plot_cdf, plot_comparison, plot_comparison_three_methods, plot_densities,
    plot_group_comparison, plot_noise_comparison, plot_replay_histogram,
)


def make_case(**options):
    config = dict(k_values=[1], massive_k=None, theta_values=[1], N_values=[20],
                  alpha_values=[0, 0.5, 2], koef=0.7, replays=6, seed=20261115)
    case, = run_experiments(**(config | options))
    return case


class CalculationTests(unittest.TestCase):
    def test_single_extreme_quantiles_match_full_probability_mass(self):
        model = GammaModel((8,), theta=1, N=20)
        left, right = model.extreme_boundaries(0.7)
        self.assertAlmostEqual(left, 4.117234711108874, places=10)
        self.assertAlmostEqual(right, 12.849196788193877, places=10)
        for n in (20, 1000):
            model = GammaModel((8,), 1, n)
            a, b = model.extreme_boundaries(0.7)
            self.assertAlmostEqual(1 - gamma.sf(a, 8)**n, 0.7, places=12)
            self.assertAlmostEqual(1 - gamma.cdf(b, 8)**n, 0.7, places=12)
            self.assertGreaterEqual(gamma.cdf(model.curves(model.partitions(.7)).x[-1], 8)**n,
                                    0.9999 - 1e-12)

    def test_mixed_extremes_and_base_cdf_use_the_actual_quotas(self):
        model = GammaModel((1, 8, 15), theta=2, N=21)
        self.assertEqual(model.quotas, (7, 7, 7))
        shapes = np.array(model.k_values)
        counts = np.array(model.quotas)
        first, second, third = model.partitions(0.7)
        a, b = first.boundaries
        self.assertAlmostEqual(1 - np.prod(gamma.sf(a, shapes, scale=2)**counts), 0.7)
        self.assertAlmostEqual(1 - np.prod(gamma.cdf(b, shapes, scale=2)**counts), 0.7)
        for part in (first, second, third):
            self.assertTrue(np.all(part.probabilities > 0))
            self.assertAlmostEqual(part.probabilities.sum(), 1)
        np.testing.assert_allclose(second.probabilities, [1/3] * 3, atol=1e-12)
        self.assertEqual((third.x_min, third.x_max), first.boundaries)
        np.testing.assert_allclose(
            np.diff([third.x_min, *third.boundaries, third.x_max]),
            (third.x_max - third.x_min) / 3,
        )
        cdf = np.dot(counts / model.N,
                     gamma.cdf(np.asarray(third.boundaries), shapes[:, None], scale=2))
        np.testing.assert_allclose(third.probabilities, np.diff([0, *cdf, 1]))

    def test_curve_grid_includes_exact_cutoffs_with_fractional_shape(self):
        for group in [(0.4,), (0.4, 8)]:
            model = GammaModel(group, 1, 1000)
            parts = model.partitions(0.7)
            for points in (30, 5000):
                curves = model.curves(parts, points)
                for part in parts:
                    self.assertTrue(all(boundary in curves.x for boundary in part.boundaries))
                self.assertIn(parts[2].x_min, curves.x)
                self.assertIn(parts[2].x_max, curves.x)
                for density in (curves.density, curves.minimum_density, curves.maximum_density):
                    self.assertTrue(np.isfinite(density).all())
            np.testing.assert_allclose(
                model.extreme_tail_masses(*parts[0].boundaries), [0.7, 0.7], atol=1e-12,
            )
        case = make_case(k_values=[0.4])
        self.assertEqual(case.k_values, (0.4,))

    def test_replays_share_noisy_samples_and_keep_quotas(self):
        options = dict(N_values=[21], noise_mode='gaussian')
        case = make_case(massive_k=[1, 8, 15], **options)
        reordered = make_case(massive_k=[[1, 8, 15]], alpha_values=[2, 0.5, 0], **options)
        different_seed = make_case(massive_k=[1, 8, 15], replays=2, seed=24, **options)
        for original, repeated in zip(case.partitions, different_seed.partitions):
            self.assertEqual(original.boundaries, repeated.boundaries)
            np.testing.assert_array_equal(original.probabilities, repeated.probabilities)
        np.testing.assert_array_equal(case.clean_samples, reordered.clean_samples)
        for labels in case.component_indices:
            np.testing.assert_array_equal(np.bincount(labels), case.quotas)
        clean, moderate, strong = case.noise_results
        np.testing.assert_array_equal(clean.samples, case.clean_samples)
        np.testing.assert_array_equal(strong.samples, reordered.noise_results[0].samples)
        inferred_noise = (moderate.samples - clean.samples) / moderate.alpha
        mask = moderate.samples > 0
        np.testing.assert_allclose(strong.samples[mask],
                                  np.maximum(0, clean.samples + 2 * inferred_noise)[mask])
        self.assertGreater(np.count_nonzero(strong.samples == 0), 0)
        for scenario in case.noise_results:
            for part, method in zip(case.partitions, scenario.methods):
                for sample, counts in zip(scenario.samples, method.counts):
                    a, b = part.boundaries
                    buckets = [0 if value <= a else 2 if value >= b else 1 for value in sample]
                    np.testing.assert_array_equal(counts, np.bincount(buckets, minlength=3))
                p = part.probabilities
                expected = np.sum(((p - method.counts / case.N) / p)**2, axis=1)
                np.testing.assert_allclose(method.errors, expected)

    def test_default_noise_preserves_legacy_candidate_selection(self):
        small_alpha = 1e-12
        options = dict(alpha_values=[0, small_alpha, 0.5, 2], max_noise_attempts=1,
                       with_curves=False)
        case = make_case(**options)
        explicit = make_case(noise_mode='adversarial', **options)
        self.assertEqual(case.noise_mode, 'adversarial')

        model = GammaModel(case.k_values, case.theta, case.N)
        rng = np.random.default_rng(case.seed)
        replays = len(case.clean_samples)
        clean_samples, _ = model.draw(replays, rng)
        standard_noise = rng.standard_normal(clean_samples.shape)

        def observed_errors(samples):
            errors = []
            for part in case.partitions:
                fractions = classify_samples(samples, part.boundaries) / case.N
                p = part.probabilities
                errors.append(np.sum(((p - fractions) / p)**2, axis=1))
            return np.column_stack(errors)

        current = clean_samples
        for scenario, legacy in zip(case.noise_results, explicit.noise_results):
            np.testing.assert_array_equal(scenario.samples, legacy.samples)
            np.testing.assert_array_equal(scenario.accepted, legacy.accepted)
            np.testing.assert_array_equal(scenario.candidate_attempts, legacy.candidate_attempts)
            self.assertTrue(np.all(scenario.candidate_attempts == int(scenario.alpha > 0)))

            proposed = np.maximum(0, clean_samples + scenario.alpha * standard_noise)
            prior_errors = observed_errors(current)
            proposed_errors = observed_errors(proposed)
            accepted = (np.all(proposed_errors >= prior_errors, axis=1)
                        & np.any(proposed_errors > prior_errors, axis=1))
            np.testing.assert_array_equal(scenario.accepted, accepted)
            if scenario.alpha > small_alpha:
                self.assertTrue(np.any(accepted))
                self.assertTrue(np.any(~accepted))
            np.testing.assert_array_equal(scenario.samples[accepted], proposed[accepted])
            np.testing.assert_array_equal(scenario.samples[~accepted], current[~accepted])
            np.testing.assert_allclose(
                np.column_stack([method.errors for method in scenario.methods]),
                observed_errors(scenario.samples),
            )
            current = scenario.samples

        first_step = [check for check in check_monotonicity(summarize(case))
                      if check.axis == 'alpha' and check.to_x == small_alpha]
        self.assertEqual(len(first_step), 3)
        self.assertTrue(all(not check.passed and check.from_D == check.to_D
                            for check in first_step))

    def test_boundaries_zero_and_outside_the_plot(self):
        np.testing.assert_array_equal(
            classify_samples(np.array([[0, 1, 2, 3, 100]]), (1, 3)), [[2, 1, 2]],
        )
        np.testing.assert_array_equal(
            apply_noise(np.array([[1., 2.]]), np.array([[-2., 1.]]), 1), [[0, 3]],
        )
        part = GammaModel((8,), 1, 24).partitions(0.7)[2]
        a, b = part.boundaries
        values = np.array([[0, part.x_min, a, b, part.x_max, part.x_max + 1]])
        np.testing.assert_array_equal(classify_samples(values, part.boundaries), [[3, 0, 3]])

    def test_noisy_exponential_probabilities_match_exgaussian_cdf(self):
        model = GammaModel((1,), theta=2, N=20)
        part = model.partitions(0.7)[0]
        a, b = part.boundaries
        p = part.probabilities
        self.assertAlmostEqual(part.clean_expected_error, np.sum((1 - p) / p) / model.N)
        self.assertAlmostEqual(model.partitions(0.7)[1].clean_expected_error, 6 / model.N)
        for alpha in (0.2, 2.0):
            distribution = exponnorm(2 / alpha, scale=alpha)
            left, through_middle = distribution.cdf([a, b])
            expected = [left, through_middle - left, distribution.sf(b)]
            observed, = model.noisy_component_probabilities((a, b), alpha)
            np.testing.assert_allclose(observed, expected, rtol=1e-9)
            q = np.array(expected)
            bias, variance = model.error_terms(p, observed[None, :])
            self.assertAlmostEqual(bias, np.sum(((p - q) / p)**2))
            self.assertAlmostEqual(variance, np.sum(q * (1 - q) / p**2))

    def test_reference_sizes_and_boundaries_of_mixed_samples(self):
        small, large = run_experiments(
            k_values=(), massive_k=[1, 8, 15], theta_values=[1], N_values=[24, 120],
            N_ref=24, alpha_values=[0, 0.5, 2], koef=0.7, replays=2, seed=24,
            with_curves=False, noise_mode='gaussian',
        )
        self.assertEqual(small.quotas, (8, 8, 8))
        self.assertEqual(large.quotas, (40, 40, 40))
        for small_part, large_part in zip(small.partitions[:2], large.partitions[:2]):
            self.assertEqual(small_part.boundaries, large_part.boundaries)
            np.testing.assert_array_equal(small_part.probabilities, large_part.probabilities)
        small_third, large_third = small.partitions[2], large.partitions[2]
        self.assertGreater(small_third.x_min, large_third.x_min)
        self.assertLess(small_third.x_max, large_third.x_max)
        self.assertNotEqual(small_third.boundaries, large_third.boundaries)
        for case in (small, large):
            model = GammaModel(case.k_values, case.theta, case.N)
            third = case.partitions[2]
            np.testing.assert_allclose(
                model.extreme_tail_masses(third.x_min, third.x_max), [0.7, 0.7], atol=1e-12,
            )
            self.assertEqual(
                {row.method: row.N_ref for row in summarize(case)}, {1: 24, 2: case.N, 3: case.N},
            )
        for first, second in zip(small.noise_results, large.noise_results):
            for lower, higher in zip(first.methods[:2], second.methods[:2]):
                self.assertGreater(lower.expected_error, higher.expected_error)
                self.assertAlmostEqual(lower.bias_squared, higher.bias_squared)
                self.assertAlmostEqual(lower.variance_coefficient, higher.variance_coefficient)
                if first.alpha == 0:
                    self.assertEqual(lower.bias_squared, 0)
                    self.assertAlmostEqual(lower.expected_error / higher.expected_error, 5)

    def test_invalid_parameters_and_overlapping_extreme_areas(self):
        for options in ({'k_values': [0]}, {'theta_values': [float('nan')]}, {'N_values': [3.5]},
                        {'alpha_values': [-1]}, {'replays': 0}, {'koef': 1}, {'seed': -1},
                        {'massive_k': [1, 2, 3], 'N_values': [2]},
                        {'massive_k': [1, 8], 'N_values': [21]},
                        {'massive_k': [1, 8], 'N_ref': 21}, {'N_ref': 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                make_case(**options)
        with self.assertRaisesRegex(ValueError, r'Метод 3.*k=.*θ=1, N=1, koef=0\.7'):
            make_case(N_values=[1], N_ref=24)
        with patch.object(GammaModel, 'draw') as draw:
            with self.assertRaisesRegex(ValueError, 'N=21 не делится'):
                make_case(massive_k=[[1], [1, 8]], N_values=[20, 21], N_ref=20)
            draw.assert_not_called()
        with self.assertRaises(ValueError):
            normalize_experiment_groups([1, [8, 15]], (1,))
        with self.assertRaises(ValueError):
            normalize_experiment_groups([[1, 8], [1.0, 8.0]], (1,))

    def test_actual_monotonicity_logs_equal_and_nonfinite_values_as_failures(self):
        row = summarize(make_case(alpha_values=[0], with_curves=False))[0]
        rows = [
            replace(row, N=80, alpha=1, mean_error=0.9),
            replace(row, N=40, alpha=0, mean_error=1, expected_error=8),
            replace(row, N=20, alpha=0, mean_error=2, expected_error=7),
            replace(row, N=80, alpha=0, mean_error=1),
            replace(row, N=20, alpha=1, mean_error=3),
            replace(row, N=40, alpha=1, mean_error=float('nan')),
        ]
        checks = {
            (check.axis, check.fixed_value, check.from_x, check.to_x): check
            for check in check_monotonicity(rows)
        }
        self.assertEqual(len(checks), 7)
        self.assertEqual({check.metric for check in checks.values()}, {'mean_error'})
        self.assertTrue(checks['N', 0, 20, 40].passed)
        self.assertFalse(checks['N', 0, 40, 80].passed)
        self.assertTrue(checks['alpha', 20, 0, 1].passed)
        self.assertFalse(checks['alpha', 40, 0, 1].passed)
        self.assertTrue(np.isnan(checks['alpha', 40, 0, 1].to_D))
        self.assertFalse(checks['alpha', 80, 0, 1].passed)
        equal_alpha = replace(rows[0], mean_error=1)
        check, = check_monotonicity([rows[3], equal_alpha])
        self.assertFalse(check.passed)

    def test_method_three_growth_is_allowed_only_in_the_agreed_case(self):
        row = summarize(make_case(alpha_values=[0], with_curves=False))[2]
        start = replace(row, N=24, alpha=2, mean_error=1.0)
        end = replace(start, N=102, mean_error=2.0)
        check, = check_monotonicity([start, end])
        self.assertFalse(check.passed)
        self.assertTrue(check.allowed)
        self.assertFalse(check.violated)

        for before, after in (
            (replace(start, method=1), replace(end, method=1)),
            (replace(start, alpha=1), replace(end, alpha=1)),
            (replace(start, noise_mode='gaussian'), replace(end, noise_mode='gaussian')),
            (start, replace(end, mean_error=1.0)),
            (start, replace(end, mean_error=float('inf'))),
            (replace(start, alpha=1, mean_error=2.0), replace(start, alpha=2)),
        ):
            with self.subTest(before=before, after=after):
                check, = check_monotonicity([before, after])
                self.assertTrue(check.violated)
                self.assertFalse(check.allowed)


class ReportTests(unittest.TestCase):
    def test_main_exports_the_same_data_to_csv_markdown_and_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch('main.plot_comparison_three_methods', wraps=plot_comparison_three_methods)
                as comparison_plot,
                patch('main.plot_replay_histogram', wraps=plot_replay_histogram) as initial_histogram,
                patch('main.plot_comparison', wraps=plot_comparison) as expected_plot,
                patch('main.plot_group_comparison', wraps=plot_group_comparison) as group_plot,
                patch('main.plot_noise_comparison', wraps=plot_noise_comparison) as noise_plot,
            ):
                root = main(massive_k=[[1, 8, 15], [2, 4]], N_values=(24,), theta_values=(1, 2),
                            alpha_values=(1, 0), replays=2, seed=24, results_root=tmp,
                            N_ref=30, noise_mode='gaussian')
            self.assertEqual(root, Path(tmp))
            group = root / 'k_1_8_15'
            path = group / 'alpha_0' / 'N_24'
            noisy_path = group / 'alpha_1' / 'N_24'
            suffix = '_k_1_8_15_theta_1_N_24'
            theory = group / 'theory_theta_1' / 'N_24'
            theoretical_graphs = {'initial_graphs', 'method_3_distribution'}
            theoretical_graphs.update(
                f'method_{method}_{kind}' for method in (1, 2, 3)
                for kind in ('cdf', 'theoretical_probabilities')
            )
            for graph in theoretical_graphs:
                self.assertTrue((theory / f'{graph}.png').is_file(), graph)
            base_graphs = {
                'initial_histogram', 'actual_D_by_replay', 'initial_graphs',
                'method_2_cdf', 'method_3_cdf',
            }
            base_graphs.update(f'method_{method}_replay_histograms' for method in (1, 2, 3))
            base_graphs.update(f'method_{method}_observed_probabilities' for method in (1, 2, 3))
            for graph in base_graphs:
                self.assertTrue((path / f'{graph}{suffix}.png').is_file(), graph)
                self.assertTrue((noisy_path / f'{graph}{suffix}.png').is_file(), graph)
            for method in (2, 3):
                cdf = (theory / f'method_{method}_cdf.png').read_bytes()
                for scenario_dir in (path, noisy_path):
                    self.assertEqual((scenario_dir / f'method_{method}_cdf{suffix}.png').read_bytes(), cdf)
                    old_name = f'method_{method}_histogram_with_boundaries{suffix}.png'
                    self.assertFalse((scenario_dir / old_name).exists())
            self.assertTrue((path / 'report_k_1_8_15_theta_2_N_24.md').is_file())
            self.assertTrue((group / 'alpha_0' / 'comparison_three_methods_theta_1.png').is_file())
            self.assertTrue((group / 'noise_comparison_theta_1.png').is_file())
            self.assertEqual({item.name for item in group.iterdir() if item.is_dir()},
                             {'alpha_0', 'alpha_1', 'theory_theta_1', 'theory_theta_2'})

            replays = self.read_csv(path / f'replays{suffix}.csv')
            areas = self.read_csv(path / f'chi_squared_comparison{suffix}.csv')
            clean = self.read_csv(path / f'samples{suffix}.csv')
            samples = self.read_csv(noisy_path / f'samples{suffix}.csv')
            notes = (path / f'report{suffix}.md').read_text()
            summary = self.read_csv(group / 'alpha_0' / 'comparison_three_methods_theta_1.csv')
            diagnostics = self.read_csv(group / 'alpha_1' / 'comparison_by_N_alpha_1_theta_1.csv')
            all_groups = self.read_csv(root / 'comparison_all_groups_theta_1.csv')
            self.assertEqual({row['k_group'] for row in all_groups}, {'1_8_15', '2_4'})
            self.assertEqual({row['noise_mode'] for row in all_groups}, {'gaussian'})
            group_coefficients = self.read_csv(group / 'comparison_theta_1.csv')
            coefficient_columns = [f'method_{number}_mean_actual_D' for number in (1, 2, 3)]
            self.assertEqual(list(group_coefficients[0]), ['alpha', 'N', *coefficient_columns])
            self.assertEqual([float(row['alpha']) for row in group_coefficients], [0, 1])
            for row in group_coefficients:
                matching = [item for item in all_groups
                            if item['k_group'] == '1_8_15' and item['N'] == row['N']
                            and item['alpha'] == row['alpha']]
                self.assertEqual(len(matching), 3)
                for item in matching:
                    self.assertEqual(float(row[f"method_{item['method']}_mean_actual_D"]),
                                     float(item['mean_error']))
            self.assertTrue((root / 'comparison_all_groups_theta_1_alpha_1.png').is_file())
            self.assertTrue((root / 'comparison_all_groups_theta_1_N_24.png').is_file())
            coefficients = self.read_csv(root / 'comparison_all_groups_theta_1_N_24.csv')
            self.assertEqual(len(coefficients), 4)
            for row in all_groups:
                matching = next(item for item in coefficients
                                if item['k_group'] == row['k_group'] and item['alpha'] == row['alpha'])
                self.assertEqual(float(matching[f"method_{row['method']}_mean_actual_D"]),
                                 float(row['mean_error']))
                self.assertAlmostEqual(
                    float(row['expected_pooled_error']),
                    float(row['bias_squared']) + float(row['variance_coefficient'])
                    / (int(row['N']) * int(row['replays'])),
                )
            self.assertEqual({key: summary[0][key] for key in ('alpha', 'seed', 'replays', 'N_ref')},
                             {'alpha': '0.0', 'seed': '24', 'replays': '2', 'N_ref': '30'})
            self.assertEqual(list(summary[0]), [
                'N', *coefficient_columns, 'alpha', 'seed', 'replays', 'N_ref', 'noise_mode',
            ])
            group_call = next(
                call for call in group_plot.call_args_list
                if call.kwargs['theta'] == 1 and call.kwargs['x_axis'] == 'alpha'
                and call.kwargs['fixed_value'] == 24
            )
            group_chart = plot_group_comparison(*group_call.args, **group_call.kwargs)
            for method, ax in enumerate(group_chart.axes, 1):
                self.assertEqual(ax.get_ylabel(), 'Средняя фактическая D')
                for k_values, line in zip(group_call.args[0], ax.lines):
                    k_group = '_'.join(f'{k:g}' for k in k_values)
                    observed = [row for row in coefficients if row['k_group'] == k_group]
                    observed.sort(key=lambda row: float(row['alpha']))
                    np.testing.assert_allclose(
                        line.get_ydata(),
                        [float(row[coefficient_columns[method - 1]]) for row in observed],
                    )
            self.assertIn('повторений=2', group_chart._suptitle.get_text())
            noise_call = next(
                call for call in noise_plot.call_args_list
                if call.kwargs['theta'] == 1 and call.kwargs['k_values'] == (1, 8, 15)
            )
            noise_chart = plot_noise_comparison(*noise_call.args, **noise_call.kwargs)
            for method, ax in enumerate(noise_chart.axes, 1):
                self.assertEqual(ax.get_ylabel(), 'Средняя фактическая D')
                np.testing.assert_allclose(
                    ax.lines[0].get_ydata(),
                    [float(row[coefficient_columns[method - 1]]) for row in group_coefficients],
                )
            self.assertIn('повторений=2', noise_chart._suptitle.get_text())
            expected_call = next(
                call for call in expected_plot.call_args_list
                if call.kwargs['x_axis'] == 'N' and call.kwargs['fixed_value'] == 1
                and call.kwargs['theta'] == 1 and call.kwargs['k_values'] == (1, 8, 15)
            )
            expected_chart = plot_comparison(*expected_call.args, **expected_call.kwargs)
            self.assertIn('E[D]', expected_chart._suptitle.get_text())
            noisy_notes = (noisy_path / f'report{suffix}.md').read_text()
            for ax, row in zip(expected_chart.axes, diagnostics):
                self.assertAlmostEqual(ax.lines[0].get_ydata()[0], float(row['expected_error']))
                self.assertAlmostEqual(ax.lines[1].get_ydata()[0], float(row['mean_error']))
                self.assertIn(f"| {float(row['expected_error']):.12g} |", noisy_notes)
                self.assertIn(
                    f"| Метод {row['method']} | {float(row['pooled_error']):.12g} | "
                    f"{float(row['expected_pooled_error']):.12g} |", noisy_notes,
                )
            self.assertEqual(len(replays), 2)
            self.assertEqual(len(samples), 48)
            self.assertEqual(len(areas), 9)
            self.assertEqual(list(replays[0]), [
                'replay', 'orange_count', 'blue_count', 'green_count',
                'method2_orange_count', 'method2_blue_count', 'method2_green_count',
                'method3_orange_count', 'method3_blue_count', 'method3_green_count', 'total',
                'method_1_D', 'method_2_D', 'method_3_D',
                'selected_from_k_1', 'selected_from_k_15', 'selected_from_k_8',
            ])
            self.assertEqual([s['clean'] for s in samples], [s['noisy'] for s in clean])
            self.assertIn('Σ ((p_j - p̂_j) / p_j)²', notes)
            self.assertIn('## 2. Сравнение теоретического и фактического количества точек', notes)
            self.assertIn('Квоты смешанной выборки', notes)
            comparison_call = next(
                call for call in comparison_plot.call_args_list
                if call.kwargs['alpha'] == 0 and call.kwargs['theta'] == 1
                and call.kwargs['k_values'] == (1, 8, 15)
            )
            compare_figure = plot_comparison_three_methods(*comparison_call.args,
                                                           **comparison_call.kwargs)
            histogram_call = next(
                call for call in initial_histogram.call_args_list
                if call.args[0].theta == 1 and call.args[1].alpha == 0
                and call.args[0].k_values == (1, 8, 15)
            )
            clean_case = histogram_call.args[0]
            theoretical = self.read_csv(theory / 'theoretical_areas.csv')
            self.assertEqual([row['N_ref'] for row in theoretical], ['30', '24', '24'])
            for part, row in zip(clean_case.partitions, theoretical):
                self.assertEqual((float(row['boundary_a']), float(row['boundary_b'])), part.boundaries)
                self.assertEqual(row['x_min'], '' if part.x_min is None else str(part.x_min))
                self.assertEqual(row['x_max'], '' if part.x_max is None else str(part.x_max))
            third = clean_case.partitions[2]
            for plot in (plot_densities, plot_cdf):
                ax = plot(clean_case, 3).axes[0]
                vertical_lines = {
                    x[0] for line in ax.lines
                    if len(x := line.get_xdata()) == 2 and x[0] == x[1]
                }
                self.assertTrue({third.x_min, *third.boundaries, third.x_max} <= vertical_lines)
            for method in (2, 3):
                ax = plot_cdf(clean_case, method).axes[0]
                part = clean_case.partitions[method - 1]
                points = [collection.get_offsets()[0] for collection in ax.collections]
                np.testing.assert_array_equal(points, list(zip(part.boundaries, part.cdf_levels)))
            raw_values = np.array([float(sample['noisy']) for sample in clean])
            for number in (1, 2, 3):
                method_areas = [area for area in areas if area['method'] == f'Метод {number}']
                pooled = sum(float(area['chi_squared_contribution']) for area in method_areas)
                part = clean_case.partitions[number - 1]
                a, b = part.boundaries
                raw_counts = np.array([
                    np.count_nonzero(raw_values <= a),
                    np.count_nonzero((raw_values > a) & (raw_values < b)),
                    np.count_nonzero(raw_values >= b),
                ])
                np.testing.assert_array_equal(
                    raw_counts, [int(area['observed_count']) for area in method_areas],
                )
                prefix = '' if number == 1 else f'method{number}_'
                np.testing.assert_array_equal(raw_counts, [
                    sum(int(row[f'{prefix}{area}_count']) for row in replays)
                    for area in ('orange', 'blue', 'green')
                ])
                p = part.probabilities
                direct_contributions = ((p - raw_counts / len(raw_values)) / p)**2
                np.testing.assert_allclose(
                    [float(area['chi_squared_contribution']) for area in method_areas],
                    direct_contributions,
                )
                original = next(row for row in all_groups
                                if row['k_group'] == '1_8_15' and row['alpha'] == '0.0'
                                and int(row['method']) == number)
                mean_D = np.mean([float(row[f'method_{number}_D']) for row in replays])
                self.assertAlmostEqual(float(original['mean_error']), mean_D)
                self.assertAlmostEqual(float(summary[0][coefficient_columns[number - 1]]), mean_D)
                self.assertAlmostEqual(float(original['pooled_error']), pooled)
                self.assertIn(f'**Метод {number}: итог D**', notes)
                self.assertIn(f'**{pooled:.10f}**', notes)
                mean_line = compare_figure.axes[0].containers[number - 1].lines[0]
                self.assertAlmostEqual(mean_line.get_ydata()[0], mean_D)
            self.assertEqual(compare_figure.axes[0].get_ylabel(), 'Средняя фактическая D')
            self.assertIn('повторений=2', compare_figure.axes[0].get_title())
            histogram = plot_replay_histogram(*histogram_call.args)
            np.testing.assert_allclose(
                [bar.get_height() for bar in histogram.axes[0].patches],
                [float(area['empirical_probability_p_hat']) for area in areas[:3]],
            )

    def test_require_monotonic_logs_all_groups_before_raising(self):
        def summarize_equal_errors(case):
            return [replace(row, mean_error=1.0) for row in summarize(case)]

        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch('main.summarize', side_effect=summarize_equal_errors),
                patch('matplotlib.figure.Figure.savefig'),
                self.assertRaisesRegex(ValueError, 'monotonicity_checks'),
            ):
                main(massive_k=[[1], [1, 4]], theta_values=(1,), N_values=(24,),
                     alpha_values=(1, 0), replays=1, results_root=tmp,
                     max_noise_attempts=1, require_monotonic=True)

            for group in ('k_1', 'k_1_4'):
                path = Path(tmp) / group / 'monotonicity_checks_theta_1.csv'
                rows = self.read_csv(path)
                self.assertEqual({row['metric'] for row in rows}, {'mean_error'})
                self.assertEqual({row['method'] for row in rows}, {'1', '2', '3'})
                self.assertTrue(all(row['axis'] == 'alpha' and row['passed'] == 'False'
                                    and row['from_D'] == row['to_D'] == '1.0' for row in rows))
                selection = path.parent / 'alpha_1' / 'N_24' / f'noise_selection_{group}_theta_1_N_24.csv'
                row, = self.read_csv(selection)
                self.assertEqual(row['candidate_attempts'], '1')

    def test_require_monotonic_saves_allowed_deviation_and_succeeds(self):
        def summarize_with_method_three_growth(case):
            return [replace(row, mean_error=case.N if row.method == 3 else 1 / case.N)
                    for row in summarize(case)]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch('main.summarize', side_effect=summarize_with_method_three_growth),
            patch('matplotlib.figure.Figure.savefig'),
        ):
            root = main(massive_k=[[1]], N_values=(24, 102), alpha_values=(2,), replays=1,
                        results_root=tmp, require_monotonic=True)
            path = root / 'k_1' / 'monotonicity_checks_theta_1.csv'
            checks = self.read_csv(path)
            accepted, = [check for check in checks if check['allowed'] == 'True']
            self.assertEqual(accepted['method'], '3')
            self.assertEqual((accepted['from_D'], accepted['to_D']), ('24.0', '102.0'))
            self.assertEqual(accepted['passed'], 'False')
            self.assertIn('Нарушений — 0. Допустимых отклонений — 1.',
                          path.with_suffix('.md').read_text(encoding='utf-8'))

    def test_single_alpha_exports_three_graphs_for_each_method(self):
        with tempfile.TemporaryDirectory() as tmp, patch('matplotlib.figure.Figure.savefig') as save:
            root = main(massive_k=[8], N_values=(24,), alpha_values=(0,), replays=2,
                        results_root=tmp)
        directory = root / 'k_8' / 'alpha_0' / 'N_24'
        actual = {call.args[0].name for call in save.call_args_list if call.args[0].parent == directory}
        method_graphs = ('initial_graphs', 'method_2_cdf', 'method_3_cdf')
        expected = {'initial_histogram', 'actual_D_by_replay', *method_graphs}
        expected.update(f'method_{method}_{kind}' for method in (1, 2, 3)
                        for kind in ('replay_histograms', 'observed_probabilities'))
        self.assertEqual(actual, {f'{name}_k_8_theta_1_N_24.png' for name in expected})

    @staticmethod
    def read_csv(path: Path):
        with path.open(newline='', encoding='utf-8') as handle:
            return list(csv.DictReader(handle))


if __name__ == '__main__':
    unittest.main()
