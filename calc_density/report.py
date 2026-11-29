"""Структура results и запись файлов эксперимента."""

import csv
from dataclasses import astuple
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from uuid import uuid4


RESULTS_DIR = Path(__file__).resolve().parent / 'results'
AREA_KEYS = ('orange', 'blue', 'green')
AREA_LABELS = ('Оранжевая', 'Синяя', 'Зелёная')
METHOD_LABELS = ('Метод 1', 'Метод 2', 'Метод 3')
COEFFICIENT_COLUMNS = (
    'method_1_mean_actual_D', 'method_2_mean_actual_D', 'method_3_mean_actual_D',
)
SUMMARY_COLUMNS = (
    'N', 'alpha', 'method', 'mean_error', 'std_error', 'pooled_error', 'clean_expected_error',
    'mean_standard_error', 'expected_error', 'bias_squared', 'variance_coefficient',
    'seed', 'replays', 'N_ref', 'expected_pooled_error', 'noise_mode',
)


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
        """Один комплект теоретических результатов на (k, θ, N)."""
        directory = (self.group_dir(experiment.k_values)
                     / f'theory_theta_{_number(experiment.theta)}' / f'N_{experiment.N}')
        directory.mkdir(parents=True, exist_ok=True)
        _save_figures(directory, '', figures)
        _write_csv(directory / 'theoretical_areas.csv', (
            'method', 'N_ref', 'boundary_a', 'boundary_b',
            'p_orange', 'p_blue', 'p_green', 'clean_expected_D', 'x_min', 'x_max',
        ), (
            (method, experiment.N_ref if method == 1 else experiment.N,
             *part.boundaries, *part.probabilities,
             part.clean_expected_error, part.x_min, part.x_max)
            for method, part in enumerate(experiment.partitions, 1)
        ))

    def save_scenario(self, experiment, scenario, figures):
        directory = self.alpha_dir(experiment.k_values, scenario.alpha) / f'N_{experiment.N}'
        group = _group_name(experiment.k_values)
        suffix = f'_k_{group}_theta_{_number(experiment.theta)}_N_{experiment.N}'
        directory.mkdir(parents=True, exist_ok=True)
        _save_figures(directory, suffix, figures)
        self._save_replays(directory / f'replays{suffix}.csv', experiment, scenario)
        self._save_areas(directory / f'chi_squared_comparison{suffix}.csv', experiment, scenario)
        _write_csv(directory / f'samples{suffix}.csv',
                   ('replay', 'index', 'component_k', 'clean', 'noisy'), (
            (replay, index, experiment.k_values[component], clean, noisy)
            for replay, (clean_row, noisy_row, labels) in enumerate(
                zip(experiment.clean_samples, scenario.samples, experiment.component_indices), 1
            )
            for index, (clean, noisy, component) in enumerate(
                zip(clean_row.tolist(), noisy_row.tolist(), labels.tolist()), 1
            )
        ))
        (directory / f'report{suffix}.md').write_text(_markdown(experiment, scenario), encoding='utf-8')
        if experiment.noise_mode == 'adversarial':
            _write_csv(directory / f'noise_selection{suffix}.csv',
                       ('replay', 'alpha', 'candidate_attempts', 'accepted'),
                       ((index, scenario.alpha, int(tries), int(ok))
                        for index, (tries, ok) in enumerate(
                            zip(scenario.candidate_attempts, scenario.accepted), 1)))

    def save_method_comparison(self, k_values, theta, *, alpha, rows, figure):
        directory = self.alpha_dir(k_values, alpha)
        directory.mkdir(parents=True, exist_ok=True)
        stem = f'comparison_three_methods_theta_{_number(theta)}'
        figure.savefig(directory / f'{stem}.png', dpi=150)
        _write_csv(directory / f'{stem}.csv', (
            'N', *COEFFICIENT_COLUMNS,
            'alpha', 'seed', 'replays', 'N_ref', 'noise_mode',
        ), (
            (N, *(row.mean_error for row in methods),
             alpha, methods[0].seed, methods[0].replays, methods[0].N_ref,
             methods[0].noise_mode)
            for N, methods in _comparison_by_size(rows)
        ))

    def save_summary(self, k_values, theta, rows):
        directory = self.group_dir(k_values)
        directory.mkdir(parents=True, exist_ok=True)
        _write_csv(directory / f'comparison_theta_{_number(theta)}.csv',
                   ('alpha', 'N', *COEFFICIENT_COLUMNS), _coefficient_rows(rows))

    def save_monotonicity(self, k_values, theta, checks, *, noise_mode='gaussian'):
        """Сохраняет каждое сравнение без искусственной правки фактической D."""
        directory = self.group_dir(k_values)
        directory.mkdir(parents=True, exist_ok=True)
        stem = f'monotonicity_checks_theta_{_number(theta)}'
        _write_csv(directory / f'{stem}.csv', (
            'metric', 'method', 'axis', 'fixed_value', 'from_x', 'to_x',
            'from_D', 'to_D', 'passed', 'allowed',
        ), (astuple(check) for check in checks))
        failures = [check for check in checks if check.violated]
        allowed = [check for check in checks if check.allowed]
        lines = [
            '# Проверка монотонности', '',
            f'Проведено сравнений — {len(checks)}. Нарушений — {len(failures)}. '
            f'Допустимых отклонений — {len(allowed)}.', '',
            'При росте N средняя фактическая D должна строго уменьшаться. '
            'При росте α она должна строго увеличиваться. Равенство считается нарушением.',
            ('В режиме adversarial кандидаты отбираются по D. Если поиск исчерпан, '
             'для повтора сохраняется последняя принятая выборка. '
             'Рост средней D метода 3 по N при α=2 отмечается как допустимое отклонение.'
             if noise_mode == 'adversarial'
             else 'В режиме gaussian используется независимый нормальный шум.'), '',
        ]
        for title, selected in (('Нарушения', failures), ('Допустимые отклонения', allowed)):
            if not selected:
                continue
            lines += [f'## {title}', '']
            for ch in selected[:100]:
                lines.append(f'- `{ch.metric}`, метод {ch.method}, `{ch.axis}`, '
                             f'фиксировано {ch.fixed_value:g}: '
                             f'{ch.from_x:g} → {ch.to_x:g}, '
                             f'D: {ch.from_D:.12g} → {ch.to_D:.12g}')
            if len(selected) > 100:
                lines.append(f'- Остальные {len(selected) - 100} сравнений см. в CSV.')
            lines.append('')
        (directory / f'{stem}.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    def save_noise_comparison(self, k_values, theta, figure):
        directory = self.group_dir(k_values)
        directory.mkdir(parents=True, exist_ok=True)
        figure.savefig(directory / f'noise_comparison_theta_{_number(theta)}.png', dpi=150)

    def save_comparison(self, k_values, theta, *, x_axis, fixed_value, rows, figure):
        directory = (self.alpha_dir(k_values, fixed_value) if x_axis == 'N'
                     else self.group_dir(k_values))
        directory.mkdir(parents=True, exist_ok=True)
        fixed_name = 'alpha' if x_axis == 'N' else 'N'
        stem = f'comparison_by_{x_axis}_{fixed_name}_{_number(fixed_value)}_theta_{_number(theta)}'
        figure.savefig(directory / f'{stem}.png', dpi=150)
        _write_csv(directory / f'{stem}.csv', SUMMARY_COLUMNS, map(astuple, rows))

    def save_all_groups(self, theta, groups):
        _write_csv(self.run_dir / f'comparison_all_groups_theta_{_number(theta)}.csv',
                   ('k_group', *SUMMARY_COLUMNS), (
                       (_group_name(group), *astuple(row))
                       for group, rows in groups.items() for row in rows
                   ))

    def save_group_comparison(self, theta, *, fixed_axis, fixed_value, groups, figure):
        stem = f'comparison_all_groups_theta_{_number(theta)}_{fixed_axis}_{_number(fixed_value)}'
        figure.savefig(self.run_dir / f'{stem}.png', dpi=150)
        _write_csv(self.run_dir / f'{stem}.csv',
                   ('k_group', 'N', 'alpha', *COEFFICIENT_COLUMNS),
                   _group_coefficient_rows(groups))

    def save_validation(self, control_columns, control_rows, notes):
        _write_csv(self.run_dir / 'fixed_boundaries_control.csv', control_columns, control_rows)
        (self.run_dir / 'validation.md').write_text(notes, encoding='utf-8')

    @staticmethod
    def _save_replays(path, experiment, scenario):
        columns = (
            'replay',
            *(f'{prefix}{area}_count' for prefix in ('', 'method2_', 'method3_') for area in AREA_KEYS),
            'total', 'method_1_D', 'method_2_D', 'method_3_D',
        )
        mixed = len(experiment.k_values) > 1
        quotas = sorted(
            (f'selected_from_k_{_number(k)}', count)
            for k, count in zip(experiment.k_values, experiment.quotas)
        ) if mixed else []
        _write_csv(path, (*columns, *(key for key, _ in quotas)), (
            (replay, *(int(count) for result in scenario.methods
                        for count in result.counts[index]), experiment.N,
             *(float(result.errors[index]) for result in scenario.methods),
             *(count for _, count in quotas))
            for index, replay in enumerate(range(1, len(experiment.clean_samples) + 1))
        ))

    @staticmethod
    def _save_areas(path, experiment, scenario):
        total = experiment.N * len(experiment.clean_samples)
        _write_csv(path, (
            'method', 'area', 'theoretical_probability_p', 'empirical_probability_p_hat',
            'observed_count', 'total_count', 'chi_squared_contribution',
            'count_difference_observed_minus_theoretical', 'relative_deviation_percent',
            'chi_squared_total',
        ), (
            (method, label, f'{area.p:.12g}', f'{area.p_hat:.12g}', area.observed, total,
             f'{area.pooled_contribution:.12g}', ceil(area.difference),
             f'{area.relative_deviation_percent:.12g}', f'{result.pooled_error:.12g}')
            for method, result in zip(METHOD_LABELS, scenario.methods)
            for label, area in zip(AREA_LABELS, result.areas)
        ))


def _coefficient_rows(rows):
    by_case = {}
    for row in rows:
        by_case.setdefault((row.alpha, row.N), {})[row.method] = row.mean_error
    for (alpha, N), coefficients in sorted(by_case.items()):
        yield alpha, N, *(coefficients[method] for method in (1, 2, 3))


def _group_coefficient_rows(groups):
    for group, rows in groups.items():
        for alpha, N, *coefficients in _coefficient_rows(rows):
            yield _group_name(group), N, alpha, *coefficients


def _comparison_by_size(rows):
    data = {}
    for row in rows:
        data.setdefault(row.N, []).append(row)
    for N, methods in sorted(data.items()):
        yield N, sorted(methods, key=lambda row: row.method)


def _markdown(experiment, scenario):
    k_values = experiment.k_values
    k = _number(k_values[0]) if len(k_values) == 1 else f'[{", ".join(map(_number, k_values))}]'
    replays = len(experiment.clean_samples)
    total = experiment.N * replays
    lines = [
        '# Результаты эксперимента', '',
        f'`k = {k}`, `θ = {experiment.theta:g}`, `N = {experiment.N}`, `replays = {replays}`',
        '',
        f'`α = {scenario.alpha:g}`, `koef = {experiment.koef:g}`, `seed = {experiment.seed}`', '',
        f'`noise_mode = {experiment.noise_mode}`', '',
        f'Метод 1: фиксированное `N_ref={experiment.N_ref}`. '
        f'Методы 2 и 3: `N_ref=N={experiment.N}`. '
        'Границы и вероятности общие для всех повторений и α.', '',
        ('Для adversarial принимаются только кандидаты с неубыванием фактической D '
         'по каждому повтору одновременно у всех трёх методов и ростом D хотя бы '
         'у одного метода. Если поиск исчерпан, для повтора сохраняется последняя '
         'принятая выборка.'
         if experiment.noise_mode == 'adversarial'
         else 'Для gaussian используется независимый нормальный шум. '
              'Теоретическое E[D] рассчитано по этой модели.'), '',
    ]
    if experiment.noise_mode == 'adversarial':
        changed = int(scenario.accepted.sum())
        lines += [f'Принято новых выборок: {changed} из {replays}; '
                  f'без изменений: {replays - changed}; '
                  f'проверено кандидатов: {int(scenario.candidate_attempts.sum())}.', '']
    if len(k_values) > 1:
        quotas = ', '.join(
            f'k={value:g}: {count} элементов'
            for value, count in zip(k_values, experiment.quotas)
        )
        lines += [f'Квоты смешанной выборки: {quotas}.', '']
    lines += [
        '## 1. Коэффициент D по объединённой выборке', '',
        'Коэффициент рассчитывается по формуле `D = Σ ((p_j - p̂_j) / p_j)²`. '
        'Здесь p_j — вероятность по чистой модели, p̂_j — доля по всем повторениям.',
        '',
        '| Метод | Область | Теоретическая вероятность p_j | Экспериментальная вероятность p̂_j | Вклад в D |',
        '|---|---|---:|---:|---:|',
    ]
    for method, result in zip(METHOD_LABELS, scenario.methods):
        for label, area in zip(AREA_LABELS, result.areas):
            lines.append(f'| {method} | {label} | {area.p:.8f} | {area.p_hat:.8f} | '
                         f'{area.pooled_contribution:.10f} |')
        lines.append(f'| **{method}: итог D** | — | — | — | **{result.pooled_error:.10f}** |')
    lines += [
        '', '## 2. Сравнение теоретического и фактического количества точек', '',
        f'Теоретическое количество рассчитано для всех {replays} повторений. '
        'Разница в точках округляется вверх. Процент рассчитан до округления.',
        '',
        '| Метод | Область | Теоретическое количество точек | Фактическое количество точек | '
        'Разница (факт − теория), точек | Отклонение от теории, % |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for method, result in zip(METHOD_LABELS, scenario.methods):
        for label, area in zip(AREA_LABELS, result.areas):
            lines.append(f'| {method} | {label} | {area.expected:.4f} | {area.observed} | '
                         f'{ceil(area.difference):+d} | {area.relative_deviation_percent:+.2f}% |')
        lines.append(f'| **{method}: всего** | — | **{total:.4f}** | **{total}** | **+0** | **+0.00%** |')
    lines += [
        '', '## 3. Границы и ошибка по повторениям', '',
        'Средняя D рассчитывается из коэффициентов отдельных повторов. '
        'Метод 3 берёт L из распределения минимума, R из распределения максимума '
        'и делит отрезок между ними на три равные части. '
        'Пороги a и b задают области `x ≤ a`, `a < x < b` и `x ≥ b`.',
        ('Ожидания для adversarial не вычисляются (отбор меняет закон шума).'
         if experiment.noise_mode == 'adversarial'
         else 'Ожидания для независимого гауссовского шума рассчитываются по чистой модели '
              'и распределению шума.'), '',
        '| Метод | L | a | b | R | Средняя D | СКО D | Стандартная ошибка среднего | '
        'E[D] одного повтора при данном α | E[D] одного повтора при α=0 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for method, part, result in zip(METHOD_LABELS, experiment.partitions, scenario.methods):
        a, b = part.boundaries
        se = result.mean_standard_error
        se_text = f'{se:.12g}' if se is not None else '—'
        expected = f'{result.expected_error:.12g}' if experiment.noise_mode == 'gaussian' else '—'
        left = f'{part.x_min:.12g}' if part.x_min is not None else '—'
        right = f'{part.x_max:.12g}' if part.x_max is not None else '—'
        lines.append(f'| {method} | {left} | {a:.12g} | {b:.12g} | {right} | {result.mean_error:.12g} | '
                     f'{result.std_error:.12g} | {se_text} | {expected} | '
                     f'{part.clean_expected_error:.12g} |')
    lines += [
        '', '## 4. Ожидание объединённого коэффициента', '',
        f'Объединённая D использует все {total} наблюдений ({replays} повторов по N={experiment.N}). ',
        ('Для gaussian `E[D объединённой] = A(N, α) + B(N, α)/(N × replays)`. '
         'Коэффициенты A и B могут зависеть от N через границы областей.'
         if experiment.noise_mode == 'gaussian'
         else 'Для adversarial теоретическое ожидание объединённой D не вычисляется.'), '',
        '| Метод | Фактическая объединённая D | E[D объединённой] |',
        '|---|---:|---:|',
    ]
    for method, result in zip(METHOD_LABELS, scenario.methods):
        expected = (f'{result.expected_pooled_error:.12g}'
                    if experiment.noise_mode == 'gaussian' else '—')
        lines.append(f'| {method} | {result.pooled_error:.12g} | {expected} |')
    lines += [
        '', 'Проверки строгого снижения средней D по N и строгого роста по α '
        'записаны в `monotonicity_checks_theta_….csv`.',
    ]
    return '\n'.join(lines) + '\n'
