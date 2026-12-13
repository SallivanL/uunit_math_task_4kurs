"""Структура каталога результатов и экспорт данных эксперимента."""

import csv
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


RESULTS_DIR = Path(__file__).resolve().parent / 'results'
AREA_KEYS = ('left', 'middle', 'right')
AREA_LABELS = ('Левый', 'Средний', 'Правый')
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

    def save_theory(self, experiment, figures):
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

    def save_scenario(self, experiment, scenario, figures):
        directory = self.alpha_dir(experiment.k_values, scenario.alpha) / f'N_{experiment.N}'
        group = _group_name(experiment.k_values)
        suffix = f'_k_{group}_theta_{_number(experiment.theta)}_N_{experiment.N}'
        directory.mkdir(parents=True, exist_ok=True)
        _save_figures(directory, suffix, figures)
        self._save_replays(directory / f'replays{suffix}.csv', experiment, scenario)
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
        (directory / f'report{suffix}.md').write_text(_markdown(experiment, scenario), encoding='utf-8')
        if scenario.candidate_attempts is not None:
            _write_csv(directory / f'noise_selection{suffix}.csv',
                       ('replay', 'alpha', 'effective_alpha', 'candidate_attempts', 'accepted'), (
                (replay, scenario.alpha, effective_alpha, attempts, int(accepted))
                for replay, (effective_alpha, attempts, accepted) in enumerate(
                    zip(scenario.effective_alphas, scenario.candidate_attempts, scenario.accepted,
                        strict=True), 1
                )
            ))

    def save_summary(self, k_values, theta, rows, *, figure=None):
        directory = self.group_dir(k_values)
        directory.mkdir(parents=True, exist_ok=True)
        stem = f'comparison_theta_{_number(theta)}'
        _write_csv(directory / f'{stem}.csv', ('N', 'alpha', 'D'), (
            (row.N, row.alpha, row.mean_integral_error)
            for row in sorted(rows, key=lambda row: (row.N, row.alpha))
        ))
        if figure is not None:
            figure.savefig(directory / f'{stem}.png', dpi=150)

    @staticmethod
    def _save_replays(path, experiment, scenario):
        columns = (
            'replay', 'alpha', 'effective_alpha', 'total', 'gamma_shape', 'gamma_scale',
            'gamma_1', 'gamma_2', *(f'{area}_count' for area in AREA_KEYS),
            *(f'p_hat_{area}' for area in AREA_KEYS), *REFERENCE_COLUMNS, 'delta', 'D',
        )
        _write_csv(path, columns, (
            (index + 1, scenario.alpha, effective_alpha, experiment.N, shape, scale, *boundaries,
             *counts, *fractions, *probabilities, delta, integral_error)
            for index, (effective_alpha, shape, scale, boundaries, counts, fractions, probabilities,
                        delta, integral_error) in enumerate(zip(
                scenario.effective_alphas, scenario.shapes, scenario.scales, scenario.boundaries,
                scenario.counts, scenario.fractions, scenario.probabilities, scenario.errors,
                scenario.integral_errors, strict=True
            ))
        ))


def _markdown(experiment, scenario):
    theory = experiment.theory
    replays = len(experiment.clean_samples)
    k_values = ', '.join(map(_number, experiment.k_values))
    lines = [
        '# Результаты эксперимента', '',
        f'`k = {k_values}`, `θ = {experiment.theta:g}`, `N = {experiment.N}`, '
        f'`α = {scenario.alpha:g}`, `seed = {experiment.seed}`', '',
        f'Повторов — {replays}. Режим шума — `{experiment.noise_mode}`.', '',
        '## Теоретическое расхождение', '',
        'Эталонная гамма подобрана методом моментов к чистой смеси. '
        f'Параметр формы — {theory.shape:.12g}, масштаб — {theory.scale:.12g}.', '',
        f'Границы по порядковым статистикам чистой смеси — Γ₁ = {theory.boundaries[0]:.12g} '
        f'и Γ₂ = {theory.boundaries[1]:.12g}. Таблица показывает массы смеси и гаммы '
        'в заданных этими границами интервалах.', '',
        '| Интервал | Вероятность по смеси | Вероятность по эталонной гамме |',
        '|---|---:|---:|',
    ]
    for label, mixture, reference in zip(AREA_LABELS, theory.mixture_probabilities,
                                         theory.probabilities, strict=True):
        lines.append(f'| {label} | {mixture:.8g} | {reference:.8g} |')
    lines += [
        '', f'**Теоретическое DΣ = {theory.error:.12g}.**', '',
        '## Расхождение в повторах', '',
        'Для каждой выборки заново подбирается гамма и вычисляются границы. '
        'Слева от Γ₁ находится 0,33 вероятности минимума из трёх наблюдений. '
        'Слева от Γ₂ находится 0,66 вероятности максимума из трёх наблюдений.', '',
        'Для каждого повтора `D = Σ |qᵢ − pᵢ| / pᵢ`, где `qᵢ` — интегралы плотности '
        'гаммы этого повтора, а `pᵢ` — интегралы эталонной гаммы на тех же интервалах.', '',
        f'**Среднее D — {scenario.mean_integral_error:.12g}.** Это значение записано '
        'в столбец `D` таблицы `comparison_theta_*.csv` и показано на сводном графике.', '',
        'Счётчики относятся к интервалам `[0, Γ₁]`, `(Γ₁, Γ₂)` и `[Γ₂, ∞)`. '
        'Для каждого повтора `Δ = Σ |p̂ᵢ − pᵢ| / pᵢ`, где `p̂ᵢ` — доля точек, '
        'а `pᵢ` — вероятность эталонной гаммы в интервале повтора.', '',
        f'**Средняя Δ — {scenario.mean_error:.12g}. СКО Δ — {scenario.std_error:.12g}.**', '',
        'Границы, доли, Δ и D каждого повтора приведены в таблице `replays_*.csv`. '
        'Исходные и зашумлённые наблюдения приведены в таблице `samples_*.csv`.', '',
    ]
    if scenario.candidate_attempts is not None:
        lines += [
            'В режиме `adversarial` кандидат принимается при росте Δ. '
            'Если попытки исчерпаны, используется последняя принятая выборка.', '',
            f'Принято кандидатов — {int(scenario.accepted.sum())} из {replays}. '
            f'Всего кандидатов проверено — {int(scenario.candidate_attempts.sum())}. '
            'Фактические уровни шума и число попыток приведены в таблице '
            '`noise_selection_*.csv`.', '',
        ]
    return '\n'.join(lines)
