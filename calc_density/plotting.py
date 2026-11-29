"""Графики из готовых результатов эксперимента."""

from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
import numpy as np


COLORS = ('#d98b31', '#438bd0', '#42966d')
AREA_NAMES = ('Оранжевая', 'Синяя', 'Зелёная')


def _caption(experiment, alpha=None, *, method=None):
    k = ', '.join(f'{value:g}' for value in experiment.k_values)
    parameters = f'k={k}, θ={experiment.theta:g}, N={experiment.N}'
    noise = 'чистая модель' if alpha is None else f'α={alpha:g}'
    reference = (f'Метод 1 использует N_ref={experiment.N_ref}' if method in (None, 1)
                 else f'N_ref=N={experiment.N}')
    return f'{parameters}, {noise}\n{reference} · {experiment.noise_mode}'


def _axes(title, xlabel, ylabel):
    figure = Figure(figsize=(10, 5.8), layout='constrained')
    ax = figure.subplots()
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis='y', alpha=0.24)
    ax.set_axisbelow(True)
    return figure, ax


def _mark_boundaries(ax, boundaries, *, names=('', ''), linestyle='--'):
    text_y = 0.89 if linestyle == ':' else 0.98
    for boundary, name in zip(boundaries, names):
        ax.axvline(boundary, color='#444444', linestyle=linestyle, linewidth=1)
        ax.annotate(f'{name}{boundary:.5g}', xy=(boundary, text_y),
                    xycoords=('data', 'axes fraction'), xytext=(4, 0),
                    textcoords='offset points', va='top', fontsize=9,
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.85, 'pad': 1})


def _mark_partition(ax, part):
    if part.x_min is None:
        _mark_boundaries(ax, part.boundaries)
    else:
        _mark_boundaries(ax, part.boundaries, names=('a = ', 'b = '))
        _mark_boundaries(ax, (part.x_min, part.x_max), names=('L = ', 'R = '), linestyle=':')


def plot_densities(experiment, method):
    part = experiment.partitions[method - 1]
    curves = experiment.curves
    title = {
        1: f'Метод 1 · площади хвостов = {experiment.koef:.0%}',
        3: 'Метод 3 · три равных отрезка между границами L и R',
    }[method]
    figure, ax = _axes(f'{title}\n{_caption(experiment, method=method)}', 'x', 'Плотность')
    x = curves.x
    if method == 1:
        ax.plot(x, curves.maximum_density, label=r'$f_{\max}(x)$ — максимум')
        ax.plot(x, curves.minimum_density, label=r'$f_{\min}(x)$ — минимум')
    ax.plot(x, curves.density, label=r'$f(x)$ — исходное распределение')
    a, b = part.boundaries
    masks = (x <= a, (x >= a) & (x <= b), x >= b)
    layers = (curves.minimum_density, curves.density, curves.maximum_density)
    if method == 3:
        layers = (curves.density,) * 3
    for mask, density, color in zip(masks, layers, COLORS):
        ax.fill_between(x, 0, density, where=mask, color=color, alpha=0.24)
    _mark_partition(ax, part)
    ax.set(xlim=(0, x[-1]), ylim=(0, None))
    ax.legend(loc='center right')
    return figure


def plot_cdf(experiment, method):
    part = experiment.partitions[method - 1]
    curves = experiment.curves
    caption = _caption(experiment, method=method)
    figure, ax = _axes(f'Метод {method} · границы на CDF\n{caption}', 'x', 'F(x)')
    ax.plot(np.r_[0, curves.x], np.r_[0, curves.cdf])
    for boundary, level in zip(part.boundaries, part.cdf_levels):
        ax.plot([0, boundary, boundary], [level, level, 0], '--', color='#888888', linewidth=1)
        ax.scatter(boundary, level, color='#333333', zorder=3)
    _mark_partition(ax, part)
    ax.set(xlim=(0, curves.x[-1]), ylim=(0, 1.08))
    return figure


def plot_probabilities(experiment, method, scenario=None):
    part = experiment.partitions[method - 1]
    caption = _caption(experiment, None if scenario is None else scenario.alpha, method=method)
    figure, ax = _axes(f'Метод {method} · доли наблюдений\n{caption}', 'Область', 'Доля')
    positions = np.arange(3)
    if scenario is None:
        ax.bar(positions, part.probabilities, color=COLORS, label='Чистая теория')
    else:
        result = scenario.methods[method - 1]
        shares = [area.p_hat for area in result.areas]
        ax.bar(positions - 0.18, part.probabilities, 0.36, color='#a0a9b4', label='Чистая теория')
        ax.bar(positions + 0.18, shares, 0.36, color=COLORS, label='Фактические доли')
    ax.set_xticks(positions, AREA_NAMES)
    ax.set_ylim(0, 1.06)
    ax.legend()
    return figure


def plot_replay_histogram(experiment, scenario):
    """Средние фактические доли трёх областей первого метода."""
    values = [area.p_hat for area in scenario.methods[0].areas]
    figure, ax = _axes(
        f'Среднее распределение точек по областям\n{_caption(experiment, scenario.alpha)}, '
        f'повторений={len(experiment.clean_samples)}',
        'Область', 'Средняя доля точек n / N',
    )
    bars = ax.bar(('Область 1', 'Область 2', 'Область 3'), values, color=COLORS, width=0.6)
    ax.bar_label(bars, fmt='%.4f', padding=3)
    ax.set_ylim(0, 1.08)
    return figure


def plot_replays(experiment, scenario, method):
    part = experiment.partitions[method - 1]
    result = scenario.methods[method - 1]
    counts = result.counts
    caption = _caption(experiment, scenario.alpha, method=method)
    area_names = AREA_NAMES
    if method == 3:
        a, b = part.boundaries
        caption = f'{caption}\nОпоры L={part.x_min:.5g}, R={part.x_max:.5g}'
        area_names = (
            f'{AREA_NAMES[0]} · x ≤ {a:.5g}',
            f'{AREA_NAMES[1]} · {a:.5g} < x < {b:.5g}',
            f'{AREA_NAMES[2]} · x ≥ {b:.5g}',
        )
    figure, ax = _axes(f'Метод {method} · повторения\n{caption}',
                       'Номер повторения', 'Доля')
    positions = np.arange(1, len(counts) + 1)
    for offset, color, name, group, fractions in zip(
        (-0.24, 0, 0.24), COLORS, area_names, counts.T, result.fractions.T
    ):
        if len(counts) > 20:
            # Все столбцы одной области рисуем одной коллекцией.
            centers = positions + offset
            x = centers[:, None] + np.array([-0.12, -0.12, 0.12, 0.12])
            y = fractions[:, None] * np.array([0, 1, 1, 0])
            ax.add_collection(PolyCollection(np.stack((x, y), axis=-1),
                                             facecolors=color, label=name))
            continue
        bars = ax.bar(positions + offset, fractions, 0.24, color=color, label=name)
        if len(counts) <= 10:
            ax.bar_label(bars, labels=[str(count) for count in group], fontsize=8, padding=2)
    tick_step = max(1, (len(counts) + 19) // 20)
    ax.set_xticks(positions[::tick_step])
    ax.set_xlim(0.5, len(counts) + 0.5)
    ax.set_ylim(0, 1.08)
    ax.legend()
    return figure


def plot_replay_errors(experiment, scenario):
    """Фактические D отдельных повторов для всех трёх методов."""
    figure, ax = _axes(
        f'Фактическая D по повторениям\n{_caption(experiment, scenario.alpha)}',
        'Номер повторения', 'D одного повторения',
    )
    indices = np.arange(1, len(experiment.clean_samples) + 1)
    for method, result in enumerate(scenario.methods, 1):
        ax.plot(indices, result.errors, alpha=0.8, linewidth=1.25,
                marker='o' if len(indices) <= 30 else None, markersize=3,
                label=f'Метод {method}, средняя D={result.mean_error:.4g}')
    ax.set_xlim(1, max(2, len(indices)))
    ax.set_ylim(bottom=0)
    ax.legend()
    return figure


def plot_comparison_three_methods(rows, *, k_values, theta, alpha):
    """Средняя фактическая D по N; диапазоны отображают разброс средних."""
    k = ', '.join(f'{value:g}' for value in k_values)
    figure, ax = _axes(
        f'Средняя фактическая D по повторениям\nk={k}, θ={theta:g}, α={alpha:g}\n'
        f'Границы метода 1 при N_ref={rows[0].N_ref}, повторений={rows[0].replays}',
        'Размер выборки N', 'Средняя фактическая D',
    )
    for method, marker in enumerate(('o', 's', '^'), 1):
        data = sorted((row for row in rows if row.method == method), key=lambda row: row.N)
        x = [row.N for row in data]
        y = [row.mean_error for row in data]
        if all(row.mean_standard_error is not None for row in data):
            ax.errorbar(x, y, yerr=[1.96 * row.mean_standard_error for row in data],
                        marker=marker, linestyle='-', capsize=3, label=f'Метод {method}')
        else:
            ax.plot(x, y, marker=marker, label=f'Метод {method}')
    ax.set_xticks(sorted({row.N for row in rows}))
    ax.set_ylim(bottom=0)
    ax.legend()
    return figure


def plot_comparison(rows, *, x_axis, fixed_value, k_values, theta):
    figure = Figure(figsize=(13, 5), layout='constrained')
    axes = figure.subplots(1, 3, sharey=False)
    k = ', '.join(f'{value:g}' for value in k_values)
    fixed_label = 'α' if x_axis == 'N' else 'N'
    xlabel = 'Размер выборки N' if x_axis == 'N' else 'Уровень шума α'
    theoretical_label = ('теоретическое E[D] — справочно' if rows[0].noise_mode == 'gaussian'
                         else 'adversarial-отбор по фактической D')
    figure.suptitle(f'Средняя фактическая D ({theoretical_label})\n'
                    f'k={k}, θ={theta:g}, {fixed_label}={fixed_value:g} · '
                    f'Метод 1: N_ref={rows[0].N_ref}, повторений={rows[0].replays}')
    for method, ax in enumerate(axes, 1):
        data = [row for row in rows if row.method == method]
        x = [getattr(row, x_axis) for row in data]
        if rows[0].noise_mode == 'gaussian':
            ax.plot(x, [row.expected_error for row in data], '--', color='#555555',
                    label='E[D одного повтора]')
        means = [row.mean_error for row in data]
        if all(row.mean_standard_error is not None for row in data):
            ax.errorbar(x, means, yerr=[1.96 * row.mean_standard_error for row in data],
                        fmt='o', capsize=3, label='Среднее D и 95% интервал')
        else:
            ax.plot(x, means, 'o', label='Среднее D')
        ax.legend()
        ax.set(title=f'Метод {method}', xlabel=xlabel, ylabel='D', ylim=(0, None))
        ax.set_xticks(x)
        ax.grid(axis='y', alpha=0.24)
    return figure


def plot_noise_comparison(rows, *, k_values, theta):
    """Средняя фактическая D в зависимости от α для всех размеров N."""
    figure = Figure(figsize=(13, 5), layout='constrained')
    axes = figure.subplots(1, 3)
    k = ', '.join(f'{value:g}' for value in k_values)
    figure.suptitle(f'Влияние шума на среднюю фактическую D\nk={k}, θ={theta:g} · '
                    f'Метод 1: N_ref={rows[0].N_ref}, повторений={rows[0].replays}')
    sizes = sorted({row.N for row in rows})
    for method, ax in enumerate(axes, 1):
        for N in sizes:
            series = sorted((row for row in rows if row.method == method and row.N == N),
                            key=lambda row: row.alpha)
            ax.plot([row.alpha for row in series], [row.mean_error for row in series],
                    'o-', label=f'N={N}')
        ax.set(title=f'Метод {method}', xlabel='Уровень шума α', ylabel='Средняя фактическая D', ylim=(0, None))
        ax.set_xticks(sorted({row.alpha for row in rows}))
        ax.grid(axis='y', alpha=0.24)
    axes[0].legend()
    return figure


def plot_group_comparison(groups, *, theta, x_axis, fixed_value):
    """Сравнивает среднюю фактическую D для групп k."""
    figure = Figure(figsize=(13, 5), layout='constrained')
    axes = figure.subplots(1, 3)
    fixed_label = 'N' if x_axis == 'alpha' else 'α'
    xlabel = 'Уровень шума α' if x_axis == 'alpha' else 'Размер выборки N'
    replays = ', '.join(str(value) for value in sorted({
        row.replays for rows in groups.values() for row in rows
    }))
    figure.suptitle(f'Средняя фактическая D по повторениям\n'
                    f'θ={theta:g}, {fixed_label}={fixed_value:g}, повторений={replays}')
    for method, ax in enumerate(axes, 1):
        ticks = set()
        for group, rows in groups.items():
            series = sorted((row for row in rows if row.method == method),
                            key=lambda row: getattr(row, x_axis))
            x = [getattr(row, x_axis) for row in series]
            ticks.update(x)
            label = ', '.join(f'{value:g}' for value in group)
            ax.plot(x, [row.mean_error for row in series], 'o-', label=f'k={label}')
        ax.set(title=f'Метод {method}', xlabel=xlabel, ylabel='Средняя фактическая D', ylim=(0, None))
        ax.set_xticks(sorted(ticks))
        ax.grid(axis='y', alpha=0.24)
    axes[0].legend()
    return figure
