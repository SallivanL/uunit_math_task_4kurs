"""Запуск эксперимента и сохранение результатов."""

from itertools import groupby

from calc import EXTREME_LEVEL, compare_group, run_experiments, summarize
from plotting import (
    plot_boundaries,
    plot_d_comparison,
    plot_replay_histogram,
    plot_replays,
    plot_sample_histogram,
)
from report import Report


def _export_case(report, case, *, append, sample_source):
    report.save_theory(case, {'boundaries': plot_boundaries(case)}, group_table=not append)
    for scenario in case.noise_results:
        report.save_scenario(case, scenario, {
            'boundaries': plot_boundaries(case, scenario),
            'sample_histogram': plot_sample_histogram(case, scenario),
            'initial_histogram': plot_replay_histogram(case, scenario),
            'replay_histograms': plot_replays(case, scenario),
        }, sample_source=sample_source)
    report.save_probabilities(case, append=append)


def main(
    *, k_values=(1, 8), massive_k=((1,), (5,), (1, 2, 6)), theta_values=(1,),
    N_values=(24, 102, 402), alpha_values=(0, 0.2, 0.5, 1),
    replays=2000, seed=20261115, results_root=None, noise_mode='adversarial',
    max_noise_attempts=64, koef=EXTREME_LEVEL,
):
    experiments = run_experiments(
        k_values=k_values, massive_k=massive_k, theta_values=theta_values, N_values=N_values,
        alpha_values=alpha_values, replays=replays, seed=seed, noise_mode=noise_mode,
        max_noise_attempts=max_noise_attempts,
    )
    report = None
    comparison = {}
    for (group, theta), cases in groupby(experiments, key=lambda case: (case.k_values, case.theta)):
        by_method = {1: [], 2: [], 3: []}
        extremes = {}
        for methods in compare_group(cases, koef=koef):
            if report is None:
                report = Report(isolated=True) if results_root is None else Report(results_root)
                outputs = {i: Report(report.run_dir / f'method_{i}') for i in by_method}
            for case in methods:
                rows = by_method[case.method]
                source = None
                if case.method == 3:
                    source = outputs[2]
                elif case.method == 2 and noise_mode == 'gaussian':
                    source = outputs[1]
                _export_case(outputs[case.method], case, append=bool(rows), sample_source=source)
                rows.extend(summarize(case))
                if case.theory.extremes is not None:
                    extremes[case.N] = case.theory
        outputs[3].save_extremes(group, theta, extremes)
        for method, rows in by_method.items():
            for row in rows:
                key = (group, theta, row.alpha, row.N)
                comparison.setdefault(key, {})[method] = row.mean_error
            figure = plot_d_comparison(rows, k_values=group, theta=theta)
            checks = outputs[method].save_summary(group, theta, rows, figure=figure)
            passed = sum(c.status == 'pass' for c in checks)
            print(f'Метод {method} · k={group}, θ={theta:g} · {noise_mode}'
                  f' · пройдено {passed} из {len(checks)}'
                  f' · нарушений {sum(c.status == "fail" for c in checks)}'
                  f' · недостаточно данных {sum(c.status == "insufficient" for c in checks)}')

    report.save_method_comparison(comparison, replays, noise_mode)
    return report.run_dir


if __name__ == '__main__':
    print(main())
