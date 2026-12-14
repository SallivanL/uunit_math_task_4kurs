"""Границы, гистограммы и сравнение расхождения по параметрам."""

from itertools import groupby

from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np
from scipy.stats import gamma

from calc import GammaModel, MAXIMUM_LEVEL, MINIMUM_LEVEL


COLORS = ('#d98b31', '#438bd0', '#42966d')
NOISE_LABELS = {'adversarial': '', 'gaussian': 'без отбора шума'}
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
    """Показывает оба показателя по повторам на отдельных осях."""
    k = ', '.join(f'{value:g}' for value in k_values)
    ordered = sorted(rows, key=lambda row: (row.alpha, row.N))
    figure = Figure(figsize=(12, 5), layout='constrained')
    axes = figure.subplots(1, 2)
    mode = NOISE_LABELS[ordered[0].noise_mode]
    figure.suptitle(f'{ordered[0].reference_label}    ·    k = {k}    ·    θ = {theta:g}'
                    + (f'    ·    {mode}' if mode else ''), weight='bold')
    for ax, metric, title in zip(axes, ('mean_error', 'std_error'),
                                 ('Среднее M[Δ]', 'Стандартное отклонение σ[Δ]')):
        for alpha, series in groupby(ordered, key=lambda row: row.alpha):
            points = list(series)
            ax.plot([row.N for row in points], [getattr(row, metric) for row in points],
                    'o-', label=f'α={alpha:g}')
        ax.set_xticks(sorted({row.N for row in ordered}))
        vals = [getattr(row, metric) for row in ordered]
        if min(vals) > 0 and max(vals) > 30 * min(vals):
            ax.set_yscale('log')
            title += ' · лог. шкала'
        else:
            ax.set_ylim(bottom=0, top=max(vals) * 1.1 or 1)
        ax.set(title=title, xlabel='Размер выборки N')
        ax.grid(axis='y', which='both', alpha=0.24)
        ax.legend()
    return figure


def plot_delta_statistics(k_values, theta, alphas, table, replays, noise_mode, reference_label):
    """Двухуровневая шапка объединяет M[Δ] и σ[Δ] для каждого уровня шума."""
    width, height = 1 + 2 * len(alphas), 2 + len(table)
    figure = Figure(figsize=(max(6, width * 1.32), height * 0.43 + 1.15))
    ax = figure.subplots()
    figure.subplots_adjust(left=0.035, right=0.965, top=1 - 0.66 / figure.get_figheight(),
                           bottom=0.49 / figure.get_figheight())
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    k = ', '.join(f'{value:g}' for value in k_values)
    ax.set_title(f'{reference_label}   ·   k = {k}   ·   θ = {theta:g}   ·   повторов {replays}',
                 loc='left', pad=12, fontsize=12, weight='bold', color='#203953')

    def cell(x, y, label, *, w=1, h=1):
        header = y < 2 or x == 0
        fill = '#203953' if y == 0 else '#e1ecf5' if header else ('#f5f8fb' if y % 2 else 'white')
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor='#b7c8d6', lw=0.8))
        ax.text(x + w / 2, y + h / 2, label, ha='center', va='center', fontsize=11,
                weight='bold' if header else 'normal', color='white' if y == 0 else '#203953')

    cell(0, 0, 'N', h=2)
    for i, alpha in enumerate(alphas):
        x = 1 + 2 * i
        cell(x, 0, f'α = {alpha:g}'.replace('.', ','), w=2)
        cell(x, 1, 'M[Δ]')
        cell(x + 1, 1, 'σ[Δ]')
    for y, (size, *values) in enumerate(table, 2):
        cell(0, y, str(size))
        for x, value in enumerate(values, 1):
            cell(x, y, f'{value:.6g}'.replace('.', ','))
    mode = NOISE_LABELS[noise_mode]
    figure.text(0.035, 0.18 / figure.get_figheight(),
                'M[Δ] — среднее     σ[Δ] — среднеквадратическое отклонение'
                + (f'     ·     {mode}' if mode else ''),
                fontsize=10, color='#415b73')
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
                                  label='Эталонная гамма')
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
                            label='Эталонная гамма')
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


def _decimal(value):
    return f'{value:.6g}'.replace('.', ',')


def _table_figure(title, subtitle, headers, rows, widths, *, total=False):
    """Таблица с полосами для строк и отдельной строкой итога."""
    margin = 0.25 if total else 0.44
    height = 0.95 + margin + 0.41 * (len(rows) + 1)
    figure = Figure(figsize=(11, height))
    ax = figure.add_axes((0.035, margin / height, 0.93, 1 - (0.95 + margin) / height))
    ax.set_axis_off()
    figure.text(0.035, 1 - 0.34 / height, title, size=15, weight='bold', color='#203953')
    figure.text(0.035, 1 - 0.68 / height, subtitle, size=11, color='#415b73')
    table = ax.table(cellText=rows, colLabels=headers, colWidths=widths, cellLoc='center',
                     bbox=(0, 0, 1, 1))
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (i, _), cell in table.get_celld().items():
        cell.set_edgecolor('#bfd0dc')
        cell.set_linewidth(0.6)
        cell.set_text_props(color='#203953')
        cell.set_facecolor('#f4f8fc' if i % 2 == 0 else 'white')
        if i == 0:
            cell.set_facecolor('#203953')
            cell.set_text_props(color='white', weight='bold')
        elif total and i == len(rows):
            cell.set_facecolor('#dceee9')
            cell.set_text_props(weight='bold')
    return figure, table


def plot_intervals(experiment, scenario=None):
    """Три слагаемых DΣ для теории или Δ для первого повтора."""
    if scenario is None:
        theory = experiment.theory
        a, b = theory.boundaries
        observed, reference = theory.mixture_probabilities, theory.probabilities
        contributions, error = theory.contributions, theory.error
        title = 'Теоретическое расхождение DΣ'
        k = ', '.join(f'{value:g}' for value in experiment.k_values)
        caption = f'k={k}, θ={experiment.theta:g}'
        columns = ('Интервал', 'Смесь', 'Эталон', 'Вклад в DΣ')
        widths = (0.28, 0.24, 0.24, 0.24)
    else:
        a, b = scenario.boundaries[0]
        observed, reference = scenario.fractions[0], scenario.delta_reference[0]
        contributions, error = scenario.contributions[0], scenario.errors[0]
        title = f'Расчёт Δ   ·   ориентир {_decimal(reference[0])}'
        caption = _caption(experiment, scenario, replay=0)
        columns = ('Интервал', 'Число точек', 'Частота', 'Ориентир', 'Вклад в Δ')
        widths = (0.24, 0.18, 0.19, 0.19, 0.20)
    subtitle = f'{caption}    ·    Γ₁ = {_decimal(a)}    ·    Γ₂ = {_decimal(b)}'
    rows = [[label, _decimal(q), _decimal(p), _decimal(c)]
            for label, q, p, c in zip(INTERVAL_LABELS, observed, reference, contributions,
                                      strict=True)]
    rows.append(['Итого', _decimal(observed.sum()), _decimal(reference.sum()), _decimal(error)])
    if scenario is not None:
        for row, count in zip(rows, (*scenario.counts[0], experiment.N), strict=True):
            row.insert(1, str(count))
    return _table_figure(title, subtitle, columns, rows, widths, total=True)[0]


def plot_monotonicity(k_values, theta, checks, noise_mode):
    """Два показателя на строку. Сравнение выполнено до округления."""
    k = ', '.join(f'{value:g}' for value in k_values)
    passed = sum(c.status == 'pass' for c in checks)
    failed = sum(c.status == 'fail' for c in checks)
    title = f'Монотонность   ·   {checks[0].first.reference_label}   ·   k = {k}   ·   θ = {theta:g}'
    if NOISE_LABELS[noise_mode]:
        title += '   ·   ' + NOISE_LABELS[noise_mode]
    subtitle = (f'Пройдено {passed} из {len(checks)}    ·    Нарушений {failed}'
                f'    ·    Недостаточно данных {len(checks) - passed - failed}')
    labels = {'pass': 'Да', 'fail': 'Нет', 'insufficient': 'Нет данных'}
    colors = {'pass': '#176958', 'fail': '#b1252e', 'insufficient': '#805411'}
    rows = []
    for (axis, first, second), pair in groupby(checks, key=lambda c: (c.axis, c.first, c.second)):
        if axis == 'alpha':
            change = f'α ↑   {_decimal(first.alpha)} → {_decimal(second.alpha) if second else "—"}'
            fixed = f'N = {first.N}'
        else:
            change = f'N ↑   {first.N} → {second.N if second else "—"}'
            fixed = f'α = {_decimal(first.alpha)}'
        row = [fixed, change]
        for check in pair:
            values = '—'
            if second is not None:
                values = (f'{_decimal(getattr(first, check.metric))} → '
                          f'{_decimal(getattr(second, check.metric))}')
            row.extend((values, labels[check.status]))
        rows.append(row)
    figure, table = _table_figure(
        title, subtitle, ('Фиксировано', 'Переход', 'M[Δ]', 'Норма', 'σ[Δ]', 'Норма'),
        rows, (0.135, 0.165, 0.245, 0.105, 0.245, 0.105),
    )
    for index, check in enumerate(checks):
        cell = table[index // 2 + 1, 3 + 2 * (index % 2)]
        cell.set_text_props(weight='bold', color=colors[check.status])
        if check.status == 'fail':
            cell.set_facecolor('#ffe7e6')
    figure.text(0.035, 0.15 / figure.get_figheight(),
                'Условие для обоих показателей — рост при увеличении α, снижение при увеличении N. Сравнение до округления.',
                size=9, color='#415b73')
    return figure
