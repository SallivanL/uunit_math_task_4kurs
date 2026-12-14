"""Структура каталога результатов и экспорт данных эксперимента."""

import csv
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from calc import check_monotonicity
from plotting import plot_delta_statistics, plot_intervals, plot_monotonicity


RESULTS_DIR = Path(__file__).resolve().parent / 'results'
AREA_KEYS = ('left', 'middle', 'right')
REFERENCE_COLUMNS = tuple(f'p_reference_{area}' for area in AREA_KEYS)


def _number(value):
    return format(value, '.0f') if float(value).is_integer() else str(value)


def _group_name(k_values):
    return '_'.join(_number(value) for value in k_values)


def _write_csv(path, columns, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def _save_figures(directory, suffix, figures):
    for name, figure in figures.items():
        figure.savefig(directory / f'{name}{suffix}.png', dpi=150)


class Report:
    def __init__(self, root=RESULTS_DIR, *, isolated=False):
        self.run_dir = Path(root)
        if isolated:
            timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            self.run_dir /= f'run_{timestamp}_{uuid4().hex[:8]}'
        self.run_dir.mkdir(parents=True, exist_ok=not isolated)

    def group_dir(self, k_values):
        return self.run_dir / f'k_{_group_name(k_values)}'

    def alpha_dir(self, k_values, alpha):
        return self.group_dir(k_values) / f'alpha_{_number(alpha)}'

    def save_theory(self, experiment, figures, *, group_table=True):
        """Сохраняет расчёт по теоретическим моментам чистой смеси."""
        directory = (self.group_dir(experiment.k_values)
                     / f'theory_theta_{_number(experiment.theta)}' / f'N_{experiment.N}')
        directory.mkdir(parents=True, exist_ok=True)
        _save_figures(directory, '', figures)
        theory = experiment.theory
        columns = (
            'gamma_shape', 'gamma_scale', 'gamma_1', 'gamma_2',
            *(f'p_mixture_{area}' for area in AREA_KEYS), *REFERENCE_COLUMNS, 'D_sum',
        )
        _write_csv(directory / 'theoretical_areas.csv', columns, [
            (theory.shape, theory.scale, *theory.boundaries,
             *theory.mixture_probabilities, *theory.probabilities, theory.error),
        ])

        if group_table:
            group = self.group_dir(experiment.k_values)
            stem = f'theory_theta_{_number(experiment.theta)}'
            plot_intervals(experiment).savefig(group / f'{stem}.png', dpi=150)
            data = list(zip(AREA_KEYS, theory.mixture_probabilities, theory.probabilities,
                            theory.contributions, strict=True))
            data.append(('total', theory.mixture_probabilities.sum(), theory.probabilities.sum(),
                         theory.error))
            _write_csv(group / f'{stem}.csv', ('area', 'p_mixture', 'p_reference', 'D_sum'), data)

    def save_scenario(self, experiment, scenario, figures):
        directory = self.alpha_dir(experiment.k_values, scenario.alpha) / f'N_{experiment.N}'
        group = _group_name(experiment.k_values)
        suffix = f'_k_{group}_theta_{_number(experiment.theta)}_N_{experiment.N}'
        directory.mkdir(parents=True, exist_ok=True)
        _save_figures(directory, suffix, figures)
        _write_csv(directory / f'replays{suffix}.csv', REPLAY_COLUMNS,
                   _replay_rows(experiment, scenario))
        _write_csv(directory / f'samples{suffix}.csv',
                   ('replay', 'index', 'component_k', 'clean', 'noisy'), (
            (replay, index, experiment.k_values[component], clean, noisy)
            for replay, (clean_row, noisy_row, labels) in enumerate(
                zip(experiment.clean_samples, scenario.samples, experiment.component_indices,
                    strict=True), 1
            )
            for index, (clean, noisy, component) in enumerate(
                zip(clean_row.tolist(), noisy_row.tolist(), labels.tolist(), strict=True), 1
            )
        ))
        if scenario.candidate_attempts is not None:
            _write_csv(directory / f'noise_selection{suffix}.csv',
                       ('replay', 'alpha', 'effective_alpha', 'candidate_attempts', 'accepted'), (
                (replay, scenario.alpha, effective_alpha, attempts, int(accepted))
                for replay, (effective_alpha, attempts, accepted) in enumerate(
                    zip(scenario.effective_alphas, scenario.candidate_attempts, scenario.accepted,
                        strict=True), 1
                )
            ))

    def save_probabilities(self, experiment, *, append=False):
        """Добавляет повторы одного N, чтобы не хранить все выборки группы в памяти."""
        directory = self.group_dir(experiment.k_values)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f'probabilities_theta_{_number(experiment.theta)}.csv'
        with path.open('a' if append else 'w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            if not append:
                writer.writerow(REPLAY_COLUMNS)
            for scenario in experiment.noise_results:
                writer.writerows(_replay_rows(experiment, scenario))
                stem = (f'delta_theta_{_number(experiment.theta)}_N_{experiment.N}'
                        f'_alpha_{_number(scenario.alpha)}')
                plot_intervals(experiment, scenario).savefig(directory / f'{stem}.png', dpi=150)

    def save_summary(self, k_values, theta, rows, *, figure=None):
        directory = self.group_dir(k_values)
        reference = rows[0].reference
        if any(row.reference != reference for row in rows):
            raise ValueError('В одной сводке должны быть строки с одинаковым ориентиром')
        if reference != 'gamma':
            directory /= f'delta_{reference}'
        directory.mkdir(parents=True, exist_ok=True)
        suffix = f'_theta_{_number(theta)}'
        _write_csv(directory / f'comparison{suffix}.csv',
                   ('N', 'alpha', 'mean_delta', 'std_delta', 'replays', 'fallback_count',
                    'noise_mode', 'seed', 'reference'), (
            (row.N, row.alpha, row.mean_error, row.std_error, row.replays, row.fallback_count,
             row.noise_mode, row.seed, reference)
            for row in sorted(rows, key=lambda row: (row.N, row.alpha))
        ))
        if figure is not None:
            figure.savefig(directory / f'comparison{suffix}.png', dpi=150)

        alphas = sorted({row.alpha for row in rows})
        sizes = sorted({row.N for row in rows})
        moments = {(row.N, row.alpha): (row.mean_error, row.std_error) for row in rows}
        columns = ['N']
        for alpha in alphas:
            columns.extend((f'M_delta_alpha_{_number(alpha)}', f'sigma_delta_alpha_{_number(alpha)}'))
        table = [
            (size, *(value for alpha in alphas for value in moments[size, alpha]))
            for size in sizes
        ]
        _write_csv(directory / f'statistics{suffix}.csv', [*columns, 'reference'],
                   ((*values, reference) for values in table))
        mode = rows[0].noise_mode
        statistics = plot_delta_statistics(k_values, theta, alphas, table, rows[0].replays, mode,
                                           rows[0].reference_label)
        statistics.savefig(directory / f'statistics{suffix}.png', dpi=150, bbox_inches='tight',
                           pad_inches=0.2)

        checks = check_monotonicity(rows)
        _write_csv(directory / f'monotonicity{suffix}.csv',
                   ('axis', 'required', 'metric', 'N_before', 'alpha_before', 'value_before',
                    'N_after', 'alpha_after', 'value_after', 'status', 'reference'), (
            (c.axis, 'increase' if c.axis == 'alpha' else 'decrease',
             'mean_delta' if c.metric == 'mean_error' else 'std_delta',
             c.first.N, c.first.alpha, getattr(c.first, c.metric),
             c.second.N if c.second else None, c.second.alpha if c.second else None,
             getattr(c.second, c.metric) if c.second else None, c.status, reference)
            for c in checks
        ))
        trend = plot_monotonicity(k_values, theta, checks, mode)
        trend.savefig(directory / f'monotonicity{suffix}.png', dpi=150)
        return checks


REPLAY_COLUMNS = (
    'N', 'alpha', 'effective_alpha', 'replay', 'gamma_shape', 'gamma_scale',
    'gamma_1', 'gamma_2', *(f'{area}_count' for area in AREA_KEYS),
    *(f'p_hat_{area}' for area in AREA_KEYS), *REFERENCE_COLUMNS,
    *(f'contribution_{area}' for area in AREA_KEYS), 'delta',
    *(f'p_gamma_{area}' for area in AREA_KEYS), 'delta_gamma',
)


def _replay_rows(experiment, scenario):
    """Единый формат расчётов для папок k и отдельных сценариев."""
    for j, delta in enumerate(scenario.errors):
        yield (experiment.N, scenario.alpha, scenario.effective_alphas[j], j + 1,
               scenario.shapes[j], scenario.scales[j], *scenario.boundaries[j],
               *scenario.counts[j], *scenario.fractions[j], *scenario.delta_reference[j],
               *scenario.contributions[j], delta, *scenario.probabilities[j], scenario.gamma_errors[j])
