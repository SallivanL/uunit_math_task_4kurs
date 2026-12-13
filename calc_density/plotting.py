"""Границы, гистограммы и сравнение расхождения по параметрам."""

from itertools import groupby

from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
import numpy as np
from scipy.stats import gamma

from calc import GammaModel, MAXIMUM_LEVEL, MINIMUM_LEVEL


COLORS = ('#d98b31', '#438bd0', '#42966d')
BOUNDARY_NAMES = ('Γ₁', 'Γ₂')
INTERVAL_LABELS = ('x ≤ Γ₁', 'Γ₁ < x < Γ₂', 'x ≥ Γ₂')


def _caption(experiment, scenario=None, *, replay=None):
    k = ', '.join(f'{value:g}' for value in experiment.k_values)
    parameters = f'k={k}, θ={experiment.theta:g}, N={experiment.N}'
    if scenario is None:
        return f'{parameters} · чистая смесь'

    noise = f'α={scenario.alpha:g}'
    if replay is not None:
        effective_alpha = scenario.effective_alphas[replay]
        if effective_alpha != scenario.alpha:
            noise += f' (применённое α={effective_alpha:g})'
        noise += f' · повтор {replay + 1}'
    return f'{parameters}, {noise}'


def _axes(title, xlabel, ylabel):
    figure = Figure(figsize=(10, 5.8), layout='constrained')
    ax = figure.subplots()
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis='y', alpha=0.24)
    ax.set_axisbelow(True)
    return figure, ax


def plot_d_comparison(rows, *, k_values, theta):
    """Среднее интегральное D по размерам выборки и уровням шума."""
    k = ', '.join(f'{value:g}' for value in k_values)
    ordered = sorted(rows, key=lambda row: (row.alpha, row.N))
    figure, ax = _axes(
        f'Среднее D по повторам\nk={k}, θ={theta:g}',
        'Размер выборки N', 'Среднее D',
    )
    for alpha, series in groupby(ordered, key=lambda row: row.alpha):
        points = list(series)
        ax.plot([row.N for row in points], [row.mean_integral_error for row in points],
                'o-', label=f'α={alpha:g}')
    ax.set_xticks(sorted({row.N for row in ordered}))
    ax.set_ylim(bottom=0)
    ax.legend(title='Уровень шума')
    return figure


def _mark_boundaries(ax, boundaries):
    labels = zip(boundaries, BOUNDARY_NAMES, (4, -4), ('left', 'right'), (0.97, 0.88))
    for boundary, name, offset, align, height in labels:
        ax.axvline(boundary, color='#444444', linestyle='--', linewidth=1.1)
        ax.annotate(f'{name} = {boundary:.6g}', xy=(boundary, height),
                    xycoords=('data', 'axes fraction'), xytext=(offset, 0),
                    textcoords='offset points', ha=align, va='top', fontsize=9,
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.9, 'pad': 2})


def plot_boundaries(experiment, scenario=None, *, replay=0):
    """Плотности минимума и максимума из трёх и площади до границ."""
    if scenario is None:
        distribution = GammaModel(experiment.k_values, experiment.theta, experiment.N,
                                  quotas=experiment.quotas)
        components = gamma(a=np.asarray(experiment.k_values)[:, None], scale=experiment.theta)
        logarithmic = min(experiment.k_values) < 1
        boundaries = experiment.theory.boundaries
        caption = _caption(experiment)
    else:
        shape, scale = scenario.shapes[replay], scenario.scales[replay]
        distribution = components = gamma(a=shape, scale=scale)
        logarithmic = shape < 1
        boundaries = scenario.boundaries[replay]
        caption = _caption(experiment, scenario, replay=replay)

    levels = np.linspace(0.0001, 0.9999, 2001)
    if not logarithmic:
        levels = np.r_[np.geomspace(1e-10, 0.0001, 120, endpoint=False), levels]
    quantiles = components.ppf(levels)
    positive = quantiles[(quantiles > 0) & np.isfinite(quantiles)]
    x = np.unique(np.r_[positive, boundaries])
    if not logarithmic and x[0] < 0.04 * x[-1]:
        x = np.r_[0, x]
    log_density = distribution.logpdf(x)
    # При дробной форме плотность расходится у нуля. Плотность по log₁₀ x
    # позволяет показать левый хвост и сохраняет вероятности заштрихованных областей.
    if logarithmic:
        log_density = log_density + np.log(x) + np.log(np.log(10))
        xlabel, ylabel = 'Значение x (логарифмическая шкала)', 'Плотность по log₁₀ x'
    else:
        xlabel, ylabel = 'Значение x', 'Плотность'
    density = np.exp(log_density)

    figure, ax = _axes(f'Как определяются границы\n{caption}', xlabel, ylabel)
    if logarithmic:
        ax.set_xscale('log')
    curves = (
        (3 * np.square(distribution.sf(x)) * density, boundaries[0], MINIMUM_LEVEL,
         COLORS[0], 'Минимум из трёх'),
        (3 * np.square(distribution.cdf(x)) * density, boundaries[1], MAXIMUM_LEVEL,
         COLORS[2], 'Максимум из трёх'),
    )
    for values, cutoff, level, color, name in curves:
        area = f'{level:.2f}'.replace('.', ',')
        ax.plot(x, values, color=color, linewidth=1.7, label=f'{name} · площадь {area}')
        ax.fill_between(x, 0, values, where=x <= cutoff, color=color, alpha=0.27)
    _mark_boundaries(ax, boundaries)
    ax.set(xlim=(x[0], x[-1]), ylim=(0, None))
    ax.legend(loc='best')
    return figure


def plot_sample_histogram(experiment, scenario, *, replay=0):
    """Гистограмма с границами и сравнение числа точек по интервалам."""
    values = scenario.samples[replay]
    boundaries = scenario.boundaries[replay]
    lower = min(float(values.min()), boundaries[0])
    upper = max(float(values.max()), boundaries[1])
    padding = 0.04 * (upper - lower)
    lower = max(0, lower - padding)
    upper += padding
    edges = (lower, *boundaries, upper)
    bins = max(10, min(60, int(np.ceil(np.sqrt(values.size)))))
    caption = _caption(experiment, scenario, replay=replay)
    figure = Figure(figsize=(10, 7.5), layout='constrained')
    histogram_ax, counts_ax = figure.subplots(2, 1)
    for ax in (histogram_ax, counts_ax):
        ax.grid(axis='y', alpha=0.24)
        ax.set_axisbelow(True)

    for left, right, color in zip(edges[:-1], edges[1:], COLORS):
        histogram_ax.axvspan(left, right, color=color, alpha=0.16)
    histogram_ax.hist(values, bins=bins, range=(lower, upper), color='#485969',
                      edgecolor='white', linewidth=0.55, alpha=0.86)
    _mark_boundaries(histogram_ax, boundaries)
    histogram_ax.set(title=f'Гистограмма выборки\n{caption}', xlabel='Значение x',
                     ylabel='Число наблюдений', xlim=(lower, upper), ylim=(0, None))

    positions = np.arange(len(INTERVAL_LABELS))
    expected = experiment.N * scenario.probabilities[replay]
    observed = scenario.counts[replay]
    expected_bars = counts_ax.bar(positions - 0.19, expected, 0.38, color='#a0a9b4',
                                  label='Теоретически')
    observed_bars = counts_ax.bar(positions + 0.19, observed, 0.38, color='#485969',
                                  label='Практически')
    counts_ax.bar_label(expected_bars,
                        labels=[f'{count:.2f}'.replace('.', ',') for count in expected],
                        padding=3)
    counts_ax.bar_label(observed_bars, fmt='%d', padding=3)
    counts_ax.set_xticks(positions, INTERVAL_LABELS)
    counts_ax.set(ylabel='Число точек', ylim=(0, 1.15 * max(expected.max(), observed.max())))
    counts_ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)
    return figure


def plot_replay_histogram(experiment, scenario):
    """Средние фактические и эталонные доли трёх интервалов."""
    observed = scenario.fractions.mean(axis=0)
    reference = scenario.probabilities.mean(axis=0)
    caption = _caption(experiment, scenario)
    figure, ax = _axes(
        f'Доли по интервалам\n{caption} · повторов {len(scenario.samples)}',
        'Интервал', 'Средняя доля',
    )
    positions = np.arange(len(INTERVAL_LABELS))
    observed_bars = ax.bar(positions - 0.19, observed, 0.38, color=COLORS,
                           label='Фактические доли')
    reference_bars = ax.bar(positions + 0.19, reference, 0.38, color='#a0a9b4',
                            label='Эталонные вероятности')
    for bars in (observed_bars, reference_bars):
        ax.bar_label(bars, fmt='%.4f', padding=3)
    ax.set_xticks(positions, INTERVAL_LABELS)
    ax.set_ylim(0, 1.08)
    ax.legend(loc='best')
    return figure


def plot_replays(experiment, scenario):
    """Фактические доли интервалов в каждом повторе."""
    caption = _caption(experiment, scenario)
    figure, ax = _axes(f'Доли по повторам\n{caption}', 'Номер повтора', 'Доля')
    replay_count = len(scenario.samples)
    positions = np.arange(1, replay_count + 1)
    for offset, color, name, counts, fractions in zip(
        (-0.24, 0, 0.24), COLORS, INTERVAL_LABELS, scenario.counts.T, scenario.fractions.T
    ):
        centers = positions + offset
        if replay_count > 20:
            # Все столбцы одного интервала рисуем одной коллекцией.
            x = centers[:, None] + np.array([-0.12, -0.12, 0.12, 0.12])
            y = fractions[:, None] * np.array([0, 1, 1, 0])
            coordinates = np.stack((x, y), axis=-1)
            ax.add_collection(PolyCollection(coordinates, facecolors=color, label=name))
        else:
            bars = ax.bar(centers, fractions, 0.24, color=color, label=name)
            if replay_count <= 10:
                ax.bar_label(bars, labels=[str(count) for count in counts], fontsize=8,
                             padding=2)
    tick_step = max(1, (replay_count + 19) // 20)
    ax.set_xticks(positions[::tick_step])
    ax.set(xlim=(0.5, replay_count + 0.5), ylim=(0, 1.08))
    ax.legend(loc='best')
    return figure
