"""Проверка фактической D в независимых блоках по 20 повторений."""

from collections import defaultdict
from itertools import pairwise

import numpy as np

from calc import relative_error, run_experiments, summarize
from report import RESULTS_DIR, Report


SEED = 20261115
STATISTICAL_SEED = 20261120
REPLAYS = 20
BLOCKS = 256
REFERENCE_SIZE = 20
GROUPS = ((1,), (1, 2, 6), (1, 8, 15), (1, 4))
SIZES = (20, 100, 400, 500, 1000)
ALPHAS = (0, 0.2, 0.5, 1, 2)
DIAGNOSTIC_COLUMNS = (
    'check', 'k_group', 'method', 'N_from', 'N_to', 'alpha_from', 'alpha_to',
    'observed', 'expected', 'standard_error', 'deviation_in_SE',
    'wrong_direction_blocks', 'mean_wrong_direction', 'blocks', 'replays_per_block', 'seed',
)


def _experiments(replays, seed):
    return run_experiments(
        k_values=(), massive_k=GROUPS, theta_values=(1,), N_values=SIZES, alpha_values=ALPHAS,
        koef=0.7, replays=replays, seed=seed, N_ref=REFERENCE_SIZE, with_curves=False,
    )


def _check(observed, expected, se, *, check, group, method, N_from, N_to,
           alpha_from, alpha_to, blocks, seed, wrong_blocks=None, wrong_mean=None):
    if not np.all(np.isfinite((observed, expected, se))) or se < 0:
        raise AssertionError(f'{check}: значения и стандартная ошибка должны быть конечными, SE ≥ 0')
    difference = abs(observed - expected)
    if difference > 6 * se + 1e-12:
        raise AssertionError(
            f'{check}, k={group}, метод {method}, N={N_from}→{N_to}, '
            f'α={alpha_from}→{alpha_to}: отклонение {difference} больше 6 SE + 1e-12'
        )
    deviation = difference / se if se else 0.0
    return dict(zip(DIAGNOSTIC_COLUMNS, (
        check, '_'.join(f'{k:g}' for k in group), method, N_from, N_to, alpha_from, alpha_to,
        observed, expected, se, deviation, wrong_blocks, wrong_mean, blocks, REPLAYS, seed,
    )))


def analyze_blocks(cases, *, blocks=BLOCKS, seed=STATISTICAL_SEED):
    """Проверяет D блоков, ожидание и соседние разности на всей матрице.

    Случайные локальные скачки учитываются в диагностике. Условие успешности —
    согласие с ожидаемыми значениями в пределах шести стандартных ошибок.
    """
    results = {}
    diagnostics = []
    for case in cases:
        if len(case.clean_samples) != blocks * REPLAYS:
            raise AssertionError('Для анализа нужны blocks независимых блоков по 20 повторений')
        for scenario in case.noise_results:
            for method, (part, result) in enumerate(zip(case.partitions, scenario.methods), 1):
                counts = result.counts.reshape(blocks, REPLAYS, 3).sum(axis=1)
                values = relative_error(counts / (case.N * REPLAYS), part.probabilities)
                expected = result.bias_squared + result.variance_coefficient / (case.N * REPLAYS)
                key = (case.k_values, case.N, scenario.alpha, method)
                results[key] = (values, expected)
                se = float(values.std(ddof=1) / np.sqrt(blocks))
                diagnostics.append(_check(
                    float(values.mean()), expected, se, check='pooled_D_mean',
                    group=case.k_values, method=method, N_from=case.N, N_to=case.N,
                    alpha_from=scenario.alpha, alpha_to=scenario.alpha, blocks=blocks, seed=seed,
                ))

    expected_keys = {
        (group, N, alpha, method)
        for group in GROUPS for N in SIZES for alpha in ALPHAS for method in (1, 2, 3)
    }
    if set(results) != expected_keys:
        raise AssertionError('Статистическое исследование должно охватывать всю матрицу параметров')

    for group in GROUPS:
        for method in (1, 2, 3):
            for alpha in ALPHAS:
                for N_from, N_to in pairwise(SIZES):
                    left, expected_left = results[group, N_from, alpha, method]
                    right, expected_right = results[group, N_to, alpha, method]
                    expected = expected_right - expected_left
                    if expected >= 0:
                        raise AssertionError(f'E[D] не убывает по N: k={group}, метод {method}')
                    se = float(np.sqrt((left.var(ddof=1) + right.var(ddof=1)) / blocks))
                    diagnostics.append(_check(
                        float(right.mean() - left.mean()), expected, se, check='adjacent_N',
                        group=group, method=method, N_from=N_from, N_to=N_to,
                        alpha_from=alpha, alpha_to=alpha, blocks=blocks, seed=seed,
                        wrong_blocks=int(np.count_nonzero(right >= left)),
                        wrong_mean=bool(right.mean() >= left.mean()),
                    ))
            for N in SIZES:
                for alpha_from, alpha_to in pairwise(ALPHAS):
                    left, expected_left = results[group, N, alpha_from, method]
                    right, expected_right = results[group, N, alpha_to, method]
                    expected = expected_right - expected_left
                    if expected <= 0:
                        raise AssertionError(
                            f'E[D] не возрастает по заданной сетке α: k={group}, метод {method}'
                        )
                    difference = right - left
                    se = float(difference.std(ddof=1) / np.sqrt(blocks))
                    diagnostics.append(_check(
                        float(difference.mean()), expected, se, check='adjacent_alpha',
                        group=group, method=method, N_from=N, N_to=N,
                        alpha_from=alpha_from, alpha_to=alpha_to, blocks=blocks, seed=seed,
                        wrong_blocks=int(np.count_nonzero(difference <= 0)),
                        wrong_mean=bool(difference.mean() <= 0),
                    ))
    return diagnostics


def _notes(diagnostics):
    lines = [
        '# Проверка коэффициента D в блоках по 20 повторений',
        f'Обычный эксперимент использует replays={REPLAYS}, seed={SEED}. '
        f'θ=1, koef=0.7, границы фиксированы при N_ref={REFERENCE_SIZE}. Группы k — 1, [1, 2, 6], '
        '[1, 8, 15] и [1, 4]. N — 20, 100, 400, 500, 1000. α — 0, 0.2, 0.5, 1, 2.',
        f'Статистическая проверка использует {BLOCKS} независимых блоков, каждый содержит '
        f'{REPLAYS} повторений. Seed статистической проверки — {STATISTICAL_SEED}. '
        'Внутри блока сначала объединяются счётчики 20 повторов, затем вычисляется D. '
        'Эталон для блока равен A + B/(N × 20).',
        'Проверка согласия использует порог 6 SE + 1e-12. Для разных N стандартная ошибка '
        'разности вычисляется по независимым блокам, для разных α — по парным разностям. '
        'Порог задаёт допуск регрессионного теста.',
        'Ожидаемая объединённая D строго убывает во всех 240 соседних сравнениях N '
        'и строго возрастает во всех 240 сравнениях по заданной сетке α. '
        'Фактические D могут колебаться. В подсчёт нарушений направления ниже '
        'включаются также равные значения.',
    ]
    for check, label, axis in (
        ('pooled_D_mean', 'Средние D блоков', None),
        ('adjacent_N', 'Соседние размеры N', 'N'),
        ('adjacent_alpha', 'Соседние уровни α', 'α'),
    ):
        rows = [row for row in diagnostics if row['check'] == check]
        maximum = max(row['deviation_in_SE'] for row in rows)
        lines.append(f'{label} — {len(rows)} проверок, максимальное отклонение от ожидания '
                     f'{maximum:.2f} SE.')
        if check != 'pooled_D_mean':
            wrong_means = sum(row['mean_wrong_direction'] for row in rows)
            wrong_blocks = sum(row['wrong_direction_blocks'] for row in rows)
            lines.append(
                f'Нарушения направления по {axis} — {wrong_means} сравнений средних блоков '
                f'из {len(rows)} и {wrong_blocks} сравнений отдельных блоков '
                f'из {len(rows) * BLOCKS}.'
            )
    return '\n\n'.join(lines) + '\n'


def run_study(results_root):
    baseline = defaultdict(list)
    for case in _experiments(REPLAYS, SEED):
        baseline[case.k_values].extend(summarize(case))
    diagnostics = analyze_blocks(_experiments(BLOCKS * REPLAYS, STATISTICAL_SEED))
    report = Report(results_root, isolated=True)
    for group, rows in baseline.items():
        report.save_summary(group, 1, rows)
    report.save_all_groups(1, baseline)
    report.save_validation(
        DIAGNOSTIC_COLUMNS,
        ([row[column] for column in DIAGNOSTIC_COLUMNS] for row in diagnostics),
        _notes(diagnostics),
    )
    return report.run_dir


if __name__ == '__main__':
    print(run_study(RESULTS_DIR / 'validation'))
