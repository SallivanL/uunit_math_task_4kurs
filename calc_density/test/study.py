"""Проверка расчёта на сетке параметров и запись сводок по режимам шума."""

from itertools import groupby

import numpy as np
from scipy.stats import gamma

from calc import SUMMARY_REFERENCES, run_experiments, summarize
from report import RESULTS_DIR, Report


SEED = 20261115
REPLAYS = 20
GROUPS = ((1,), (1, 2, 6), (1, 8, 15), (1, 4))
SIZES = (24, 102, 402, 504, 1002)
ALPHAS = (0, 0.2, 0.5, 1, 2)


def verify_case(case):
    previous_errors = None
    for scenario in case.noise_results:
        left, right = scenario.boundaries.T
        cumulative = gamma.cdf(
            scenario.boundaries, scenario.shapes[:, None], scale=scenario.scales[:, None],
        )
        np.testing.assert_allclose(1 - (1 - cumulative[:, 0])**3, 0.33, atol=1e-10)
        np.testing.assert_allclose(cumulative[:, 1]**3, 0.66, atol=1e-10)
        np.testing.assert_array_equal(scenario.counts.sum(axis=1), case.N)
        np.testing.assert_array_equal(
            np.sum(scenario.samples <= left[:, None], axis=1), scenario.counts[:, 0],
        )
        np.testing.assert_array_equal(
            np.sum(scenario.samples >= right[:, None], axis=1), scenario.counts[:, 2],
        )

        reference = gamma(case.theory.shape, scale=case.theory.scale)
        probabilities = np.column_stack((
            reference.cdf(left), reference.cdf(right) - reference.cdf(left), reference.sf(right),
        ))
        expected = np.abs(scenario.counts / case.N - 0.33).sum(axis=1) / 0.33
        scores = np.sum(np.abs(scenario.fractions - scenario.probabilities)
                        / scenario.probabilities, axis=1)
        np.testing.assert_allclose(scenario.probabilities, probabilities)
        np.testing.assert_allclose(scenario.gamma_errors, scores)
        np.testing.assert_allclose(scenario.errors, expected)
        np.testing.assert_allclose(scenario.contributions.sum(axis=1), expected)
        np.testing.assert_allclose(scenario.mean_error, expected.mean())
        np.testing.assert_allclose(scenario.std_error, expected.std())
        if case.noise_mode == 'adversarial' and previous_errors is not None:
            np.testing.assert_array_equal(scores > previous_errors, scenario.accepted)
        previous_errors = scores


def run_study(results_root):
    run = Report(results_root, isolated=True)
    for noise_mode in ('gaussian', 'adversarial'):
        report = Report(run.run_dir / noise_mode)
        cases = run_experiments(
            k_values=(), massive_k=GROUPS, theta_values=(1,), N_values=SIZES,
            alpha_values=ALPHAS, replays=REPLAYS, seed=SEED, noise_mode=noise_mode,
        )
        for (group, theta), group_cases in groupby(
            cases, key=lambda case: (case.k_values, case.theta),
        ):
            summaries = {ref: [] for ref in SUMMARY_REFERENCES}
            for case in group_cases:
                verify_case(case)
                report.save_probabilities(case, append=bool(summaries['gamma']))
                for ref, rows in summaries.items():
                    rows.extend(summarize(case, reference=ref))
            for rows in summaries.values():
                report.save_summary(group, theta, rows)
    return run.run_dir


if __name__ == '__main__':
    print(run_study(RESULTS_DIR / 'validation'))
