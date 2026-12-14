"""Запуск эксперимента и сохранение результатов."""

from itertools import groupby

from calc import SUMMARY_REFERENCES, run_experiments, summarize
from plotting import (
    plot_boundaries,
    plot_d_comparison,
    plot_replay_histogram,
    plot_replays,
    plot_sample_histogram,
)
from report import Report


def main(
    *, k_values=(1, 8), massive_k=((1,), (5,), (1, 2, 6)), theta_values=(1,),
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
        summaries = {ref: [] for ref in SUMMARY_REFERENCES}
        for case in cases:
            if report is None:
                report = Report(isolated=True) if results_root is None else Report(results_root)
            first = not summaries['gamma']
            report.save_theory(case, {'boundaries': plot_boundaries(case)}, group_table=first)
            for scenario in case.noise_results:
                report.save_scenario(case, scenario, {
                    'boundaries': plot_boundaries(case, scenario),
                    'sample_histogram': plot_sample_histogram(case, scenario),
                    'initial_histogram': plot_replay_histogram(case, scenario),
                    'replay_histograms': plot_replays(case, scenario),
                })
            report.save_probabilities(case, append=not first)
            for ref, rows in summaries.items():
                rows.extend(summarize(case, reference=ref))
        for rows in summaries.values():
            figure = plot_d_comparison(rows, k_values=group, theta=theta)
            checks = report.save_summary(group, theta, rows, figure=figure)
            passed = sum(c.status == 'pass' for c in checks)
            print(f'k={group}, θ={theta:g} · {noise_mode} · {rows[0].reference_label}'
                  f' · пройдено {passed} из {len(checks)}'
                  f' · нарушений {sum(c.status == "fail" for c in checks)}'
                  f' · недостаточно данных {sum(c.status == "insufficient" for c in checks)}')

    return report.run_dir


if __name__ == '__main__':
    print(main())
