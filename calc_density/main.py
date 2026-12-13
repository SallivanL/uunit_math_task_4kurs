"""Запуск эксперимента и сохранение результатов."""

from itertools import groupby

from calc import run_experiments, summarize
from plotting import (
    plot_boundaries,
    plot_d_comparison,
    plot_replay_histogram,
    plot_replays,
    plot_sample_histogram,
)
from report import Report


def main(
    *, k_values=(1, 8), massive_k=((1,),(5,)), theta_values=(1,),
    N_values=(24, 102, 402), alpha_values=(0, 0.2, 0.5, 1),
    replays=2000, seed=20261115, results_root=None, noise_mode='adversarial',
    max_noise_attempts=64,
):
    experiments = run_experiments(
        k_values=k_values, massive_k=massive_k, theta_values=theta_values, N_values=N_values,
        alpha_values=alpha_values, replays=replays, seed=seed, noise_mode=noise_mode,
        max_noise_attempts=max_noise_attempts,
    )
    report = None
    for (group, theta), cases in groupby(experiments, key=lambda case: (case.k_values, case.theta)):
        rows = []
        for case in cases:
            if report is None:
                report = Report(isolated=True) if results_root is None else Report(results_root)
            report.save_theory(case, {'boundaries': plot_boundaries(case)})
            for scenario in case.noise_results:
                report.save_scenario(case, scenario, {
                    'boundaries': plot_boundaries(case, scenario),
                    'sample_histogram': plot_sample_histogram(case, scenario),
                    'initial_histogram': plot_replay_histogram(case, scenario),
                    'replay_histograms': plot_replays(case, scenario),
                })
            rows.extend(summarize(case))
        figure = plot_d_comparison(rows, k_values=group, theta=theta)
        report.save_summary(group, theta, rows, figure=figure)

    return report.run_dir


if __name__ == '__main__':
    print(main())
