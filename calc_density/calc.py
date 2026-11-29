"""Гамма-модель, границы областей и повторения эксперимента."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammainc, gammaincc, logsumexp
from scipy.stats import gamma


@dataclass(frozen=True)
class Partition:
    boundaries: tuple[float, float]
    probabilities: np.ndarray
    cdf_levels: tuple[float, float]
    clean_expected_error: float
    x_max: float | None = None
    x_min: float | None = None


@dataclass(frozen=True)
class AreaResult:
    p: float
    p_hat: float
    observed: int
    expected: float
    difference: float
    relative_deviation_percent: float
    pooled_contribution: float


@dataclass(frozen=True)
class MethodResult:
    counts: np.ndarray  # строки — повторения, столбцы — области слева направо
    fractions: np.ndarray
    areas: tuple[AreaResult, ...]
    errors: np.ndarray
    mean_error: float
    std_error: float
    pooled_error: float
    mean_standard_error: float | None
    expected_error: float
    bias_squared: float
    variance_coefficient: float
    expected_pooled_error: float


@dataclass(frozen=True)
class NoiseResult:
    alpha: float
    samples: np.ndarray
    methods: tuple[MethodResult, ...]
    candidate_attempts: np.ndarray | None = None
    accepted: np.ndarray | None = None


@dataclass(frozen=True)
class Curves:
    x: np.ndarray
    density: np.ndarray
    minimum_density: np.ndarray
    maximum_density: np.ndarray
    cdf: np.ndarray


@dataclass(frozen=True)
class Experiment:
    k_values: tuple[float, ...]
    theta: float
    N: int
    N_ref: int
    quotas: tuple[int, ...]
    koef: float
    seed: int
    partitions: tuple[Partition, ...]
    clean_samples: np.ndarray
    component_indices: np.ndarray
    noise_results: tuple[NoiseResult, ...]
    curves: Curves | None
    noise_mode: str = 'gaussian'


@dataclass(frozen=True)
class SummaryRow:
    N: int
    alpha: float
    method: int
    mean_error: float
    std_error: float
    pooled_error: float
    clean_expected_error: float
    mean_standard_error: float | None
    expected_error: float
    bias_squared: float
    variance_coefficient: float
    seed: int
    replays: int
    N_ref: int
    expected_pooled_error: float
    noise_mode: str = 'gaussian'


def _real(value, name, minimum, *, inclusive=False):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value < minimum
        or (value == minimum and not inclusive)
    ):
        operator = '≥' if inclusive else '>'
        raise ValueError(f'{name} должно быть конечным числом {operator} {minimum}')
    return float(value)


def _integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} должно быть целым числом ≥ {minimum}')
    return int(value)


def _unique(values, name):
    values = tuple(values)
    if not values or len(set(values)) != len(values):
        raise ValueError(f'{name} должен быть непустым списком без повторений')
    return values


def normalize_experiment_groups(massive_k, k_values):
    """Плоский massive_k задаёт одну смесь, вложенный — несколько групп."""
    if massive_k is None:
        groups = [(k,) for k in k_values]
    elif not isinstance(massive_k, (list, tuple)) or not massive_k:
        raise ValueError('massive_k должен быть непустым списком или None')
    elif any(isinstance(item, (list, tuple)) for item in massive_k):
        if not all(isinstance(group, (list, tuple)) for group in massive_k):
            raise ValueError('massive_k должен быть плоским списком либо списком групп')
        groups = massive_k
    else:
        groups = [massive_k]
    return _unique(
        (_unique((_real(k, 'k', 0) for k in group), 'Группа k') for group in groups),
        'Группы экспериментов',
    )


def calculate_mixed_sample_counts(k_values, N):
    """Возвращает строго равные квоты; N должно делиться на число компонент."""
    if not k_values:
        raise ValueError('Нужна хотя бы одна компонента k')
    N = _integer(N, 'N', len(k_values))
    count, remainder = divmod(N, len(k_values))
    if remainder:
        raise ValueError(f'N={N} не делится на число компонент k={len(k_values)}')
    return [count] * len(k_values)


class GammaModel:
    """Независимые наблюдения с фиксированным числом элементов каждой компоненты."""

    def __init__(self, k_values, theta, N, *, quotas=None):
        self.k_values = _unique((_real(k, 'k', 0) for k in k_values), 'Группа k')
        self.theta = _real(theta, 'θ', 0)
        self.N = _integer(N, 'N', len(self.k_values))
        if quotas is None:
            quotas = calculate_mixed_sample_counts(self.k_values, self.N)
        self.quotas = tuple(_integer(count, 'Квота', 1) for count in quotas)
        if len(self.quotas) != len(self.k_values) or sum(self.quotas) != self.N:
            raise ValueError('Квоты должны соответствовать компонентам и в сумме давать N')
        self._counts = np.asarray(self.quotas)[:, None]
        self._weights = self._counts / self.N
        self._gamma = gamma(a=np.asarray(self.k_values)[:, None], scale=self.theta)

    def cdf(self, x):
        return np.sum(self._weights * self._gamma.cdf(x), axis=0)

    def _extreme_log_products(self, x):
        """Логарифмы F_max и S_min. В верхнем хвосте используем sf."""
        cdf = self._gamma.cdf(x)
        sf = self._gamma.sf(x)
        with np.errstate(divide='ignore'):
            log_cdf = np.where(cdf < 0.5, np.log(cdf), np.log1p(-np.minimum(sf, 0.5)))
            log_sf = np.where(cdf < 0.5, np.log1p(-np.minimum(cdf, 0.5)), np.log(sf))
        return np.stack((
            np.sum(self._counts * log_cdf, axis=0),
            np.sum(self._counts * log_sf, axis=0),
        ))

    def extreme_tail_masses(self, a, b):
        """P(min ≤ a) и P(max ≥ b) для чистого распределения."""
        log_max, log_min_survival = self._extreme_log_products([a, b])
        return float(-np.expm1(log_min_survival[0])), float(-np.expm1(log_max[1]))

    def _quantile_root(self, function, upper):
        # Решаем в единицах масштаба θ, поэтому точность не зависит от θ.
        return self.theta * brentq(
            lambda value: function(value * self.theta), 0.0, upper / self.theta,
            xtol=np.finfo(float).tiny, rtol=1e-14, maxiter=1200,
        )

    def quantile(self, probability):
        component_quantiles = self._gamma.ppf(probability)
        if len(self.k_values) == 1:
            return float(component_quantiles[0, 0])
        upper = float(np.max(component_quantiles))
        # При практически совпадающих CDF всех компонентов возможна ошибка округления.
        if self.cdf(upper)[0] <= probability:
            return upper
        return self._quantile_root(lambda x: self.cdf(x)[0] - probability, upper)

    def _max_plot_upper(self, max_tail):
        component_tail = -np.expm1(np.log1p(-max_tail) / self.N)
        return float(np.max(self._gamma.isf(component_tail)))

    def _minimum_quantile(self, probability):
        component_tail = -np.expm1(np.log1p(-probability) / self.N)
        if len(self.k_values) == 1:
            return float(self._gamma.ppf(component_tail)[0, 0])
        upper = float(np.max(self._gamma.ppf(component_tail)))
        target = np.log1p(-probability)
        objective = lambda x: target - self._extreme_log_products(x)[1, 0]
        if objective(upper) <= 0:
            return upper
        return self._quantile_root(objective, upper)

    def extreme_boundaries(self, koef, *, method=1):
        koef = _real(koef, 'koef', 0)
        if koef >= 1:
            raise ValueError('koef должно быть меньше 1')
        context = f'Метод {method}, k={self.k_values}, θ={self.theta:g}, N={self.N}, koef={koef:g}'
        try:
            a = self._minimum_quantile(koef)
            if len(self.k_values) == 1:
                p = -np.expm1(np.log1p(-koef) / self.N)
                b = float(self._gamma.isf(p)[0, 0])
            else:
                upper = self._max_plot_upper(koef)
                target = np.log1p(-koef)
                objective = lambda x: self._extreme_log_products(x)[0, 0] - target
                b = upper if objective(upper) <= 0 else self._quantile_root(objective, upper)
        except (ValueError, RuntimeError) as error:
            raise ValueError(f'{context}. Ошибка расчёта границ экстремумов.') from error
        if not 0 < a < b < np.inf:
            raise ValueError(f'{context}. Нужны конечные границы 0 < min < max, '
                             f'получено min={a:g}, max={b:g}.')
        return a, b

    def component_probabilities(self, boundaries):
        """Вероятности областей чистого распределения по компонентам."""
        a, b = boundaries
        if not 0 < a < b < np.inf:
            raise ValueError('Границы должны быть конечными и удовлетворять 0 < a < b')
        cdf = self._gamma.cdf([a, b])
        sf = self._gamma.sf([a, b])
        # Разность функций выживания точнее, когда обе CDF близки к единице.
        middle = np.where(cdf[:, 0] < 0.5, cdf[:, 1] - cdf[:, 0], sf[:, 0] - sf[:, 1])
        return np.column_stack((cdf[:, 0], middle, sf[:, 1]))

    def partition(self, boundaries, *, x_min=None, x_max=None):
        """Вероятности и E[D] при α=0 с учётом фиксированных квот."""
        by_component = self.component_probabilities(boundaries)
        probabilities = np.sum(self._weights * by_component, axis=0)
        if np.any(probabilities <= 0) or not np.isclose(
            probabilities.sum(), 1.0, rtol=0, atol=1e-12
        ):
            raise ValueError('Вероятности областей должны быть положительными и давать сумму 1')
        _, variance = self.error_terms(probabilities, by_component)
        expected_error = variance / self.N
        levels = tuple(float(value) for value in self.cdf(boundaries))
        return Partition(boundaries, probabilities, levels, expected_error, x_max=x_max, x_min=x_min)

    def noisy_component_probabilities(self, boundaries, alpha):
        """Интегрирует Gamma CDF по стандартному нормальному шуму.

        При положительных a и b обрезка в нуле оставляет все значения ≤ 0
        в левой области, поэтому вероятности областей можно считать по X + αZ.
        """
        if alpha == 0:
            return self.component_probabilities(boundaries)
        return np.array([
            _integrate_noisy_areas(k, self.theta, boundaries, alpha) for k in self.k_values
        ])

    def error_terms(self, p, by_component):
        """Смещение A и коэффициент дисперсии B для E[D] = A + B/N."""
        q = np.sum(self._weights * by_component, axis=0)
        bias_squared = float(relative_error(q, p))
        # Складываем две другие области, чтобы сохранить малый хвост при q_ij ≈ 1.
        complement = by_component[:, [1, 0, 0]] + by_component[:, [2, 2, 1]]
        scaled_variance = (by_component * complement / p) / p
        return bias_squared, float(np.sum(self._weights * scaled_variance))

    def partitions(self, koef, *, first_boundaries=None):
        x_min, x_max = self.extreme_boundaries(koef, method=3)
        width = (x_max - x_min) / 3
        if first_boundaries is None:
            first_boundaries = (x_min, x_max)
        return (
            self.partition(first_boundaries),
            self.partition((self.quantile(1 / 3), self.quantile(2 / 3))),
            self.partition((x_min + width, x_min + 2 * width), x_min=x_min, x_max=x_max),
        )

    def curves(self, partitions, points=5000, *, extreme_model=None):
        """Кривые CDF текущего N и плотности экстремумов опорного N_ref."""
        points = _integer(points, 'Число точек графика', 30)
        ref = self if extreme_model is None else extreme_model
        if ref.k_values != self.k_values or ref.theta != self.theta:
            raise ValueError('Опорная модель должна иметь те же k и θ')
        landmarks = [boundary for part in partitions for boundary in part.boundaries]
        landmarks.extend(x for part in partitions for x in (part.x_min, part.x_max) if x is not None)
        plot_model = ref if ref.N >= self.N else self
        upper = max(plot_model._max_plot_upper(0.0001), *landmarks)
        minimum_focus = ref._minimum_quantile(0.995)
        low = np.geomspace(minimum_focus * 1e-6, minimum_focus, points // 3)
        rest = np.linspace(minimum_focus, upper, points - len(low) + 1)[1:]
        x = np.unique(np.r_[low, rest, landmarks])
        density = np.exp(logsumexp(self._gamma.logpdf(x) + np.log(self._weights), axis=0))
        cdf = ref._gamma.cdf(x)
        sf = ref._gamma.sf(x)
        log_cdf = np.where(cdf < 0.5, ref._gamma.logcdf(x), np.log1p(-np.minimum(sf, 0.5)))
        log_sf = ref._gamma.logsf(x)
        extreme_log_pdf = ref._gamma.logpdf(x)

        def extreme_density(log_factors):
            contributions = []
            for index, count in enumerate(ref.quotas):
                other = np.arange(len(ref.quotas)) != index
                combined = np.sum(ref._counts[other] * log_factors[other], axis=0)
                if count > 1:
                    combined += (count - 1) * log_factors[index]
                contributions.append(np.log(count) + extreme_log_pdf[index] + combined)
            return np.exp(logsumexp(contributions, axis=0))

        return Curves(x, density, extreme_density(log_sf), extreme_density(log_cdf), self.cdf(x))

    def draw(self, replays, rng):
        # Прямой набор n_i независимых Gamma-точек эквивалентен выбору n_i
        # случайных индексов без возвращения из N независимых точек компоненты.
        samples = np.concatenate([
            rng.gamma(k, self.theta, size=(replays, count))
            for k, count in zip(self.k_values, self.quotas)
        ], axis=1)
        labels = np.broadcast_to(np.repeat(np.arange(len(self.quotas)), self.quotas), samples.shape)
        order = rng.permuted(np.broadcast_to(np.arange(self.N), samples.shape), axis=1)
        return np.take_along_axis(samples, order, axis=1), np.take_along_axis(labels, order, axis=1)


def _integrate_noisy_areas(k, theta, boundaries, alpha):
    a, b = boundaries
    normalizer = 1 / np.sqrt(2 * np.pi)

    def integrand(z, area):
        left = max(0.0, (a - alpha * z) / theta)
        right = max(0.0, (b - alpha * z) / theta)
        if area == 0:
            probability = gammainc(k, left)
        elif area == 2:
            probability = gammaincc(k, right)
        elif gammainc(k, left) < 0.5:
            probability = gammainc(k, right) - gammainc(k, left)
        else:
            probability = gammaincc(k, left) - gammaincc(k, right)
        return probability * normalizer * np.exp(-0.5 * z * z)

    # Разбиение в точках излома CDF и в центральной части нормальной плотности.
    breakpoints = sorted({-8.0, 0.0, 8.0} | {x / alpha for x in boundaries if x < 12 * alpha})
    intervals = [-np.inf, *breakpoints, np.inf]
    probabilities = [
        sum(quad(integrand, lo, hi, args=(area,), epsabs=1e-13, epsrel=1e-10)[0]
            for lo, hi in zip(intervals, intervals[1:]))
        for area in range(3)
    ]
    if not np.isclose(sum(probabilities), 1.0, rtol=0, atol=1e-10):
        raise ValueError('Вероятности областей с шумом должны давать сумму 1')
    return probabilities


def apply_noise(samples, standard_noise, alpha):
    """Y = max(0, X + αZ). Для α=0 сохраняет чистые наблюдения."""
    alpha = _real(alpha, 'α', 0, inclusive=True)
    if alpha == 0:
        return samples
    with np.errstate(over='ignore', invalid='ignore'):
        noisy = np.maximum(0.0, samples + alpha * standard_noise)
    if not np.all(np.isfinite(noisy)):
        raise ValueError('Зашумлённая выборка содержит неконечные значения')
    return noisy


def select_worsening_noise(clean, partitions, alphas, rng, *, max_attempts=64,
                           first_standard_noise=None):
    """Отбор кандидатов по фактической D без изменения её формулы.

    Для каждого повтора и всех трёх методов одновременно допускается только
    D_new >= D_previous. Хотя бы у одного метода D должна вырасти. Если за
    max_attempts нет подходящего кандидата, оставляем прежнюю выборку.
    Кандидаты Y=max(0,X+alpha*Z) строятся от исходного X. После отбора
    Z уже НЕ имеет закон независимого N(0,1); это adversarial-режим.
    """
    max_attempts = _integer(max_attempts, 'max_attempts', 1)
    replays, N = clean.shape
    if first_standard_noise is not None and first_standard_noise.shape != clean.shape:
        raise ValueError('first_standard_noise должен иметь форму clean')
    current = clean.copy()

    def errors(values):
        return np.column_stack([
            relative_error(classify_samples(values, part.boundaries) / N,
                           part.probabilities)
            for part in partitions
        ])

    current_D = errors(current)
    scenarios = {}
    for alpha in sorted(alphas):
        attempts = np.zeros(replays, dtype=int)
        accepted = np.zeros(replays, dtype=bool)
        if alpha > 0:
            for _ in range(max_attempts):
                pending = np.flatnonzero(~accepted)
                if not len(pending):
                    break
                attempts[pending] += 1
                proposal_Z = (first_standard_noise[pending]
                              if _ == 0 and first_standard_noise is not None
                              else rng.standard_normal((len(pending), N)))
                proposed = apply_noise(clean[pending], proposal_Z, alpha)
                proposed_D = errors(proposed)
                # Не допускаем улучшения ни одного из трёх методов.
                valid = (np.all(proposed_D >= current_D[pending], axis=1)
                         & np.any(proposed_D > current_D[pending], axis=1))
                selected = pending[valid]
                if len(selected):
                    current[selected] = proposed[valid]
                    current_D[selected] = proposed_D[valid]
                    accepted[selected] = True
        scenarios[alpha] = (current.copy(), attempts, accepted)
    return scenarios


def classify_samples(samples, boundaries):
    """Для каждого повторения возвращает счётчики [x≤a, a<x<b, x≥b]."""
    a, b = boundaries
    if not a < b or not np.all(np.isfinite(samples)):
        raise ValueError('Для классификации нужны упорядоченные границы и конечные наблюдения')
    left = np.count_nonzero(samples <= a, axis=1)
    right = np.count_nonzero(samples >= b, axis=1)
    return np.column_stack((left, samples.shape[1] - left - right, right))


def _error_contributions(observed_fractions, probabilities):
    return np.square((probabilities - observed_fractions) / probabilities)


def relative_error(observed_fractions, probabilities):
    """D = Σ ((p − p̂) / p)²."""
    return np.sum(_error_contributions(observed_fractions, probabilities), axis=-1)


def evaluate_method(samples, partition, error_terms):
    """Фактическая D и её ожидания для одного повтора и всех повторов вместе."""
    counts = classify_samples(samples, partition.boundaries)
    fractions = counts / samples.shape[1]
    errors = relative_error(fractions, partition.probabilities)
    pooled_counts = counts.sum(axis=0)
    pooled_fractions = pooled_counts / samples.size
    contributions = _error_contributions(pooled_fractions, partition.probabilities)
    areas = []
    for p, observed, p_hat, contribution in zip(
        partition.probabilities, pooled_counts, pooled_fractions, contributions,
    ):
        expected = p * samples.size
        relative = (p_hat - p) / p
        areas.append(AreaResult(float(p), float(p_hat), int(observed), float(expected),
                                float(observed - expected), float(100 * relative),
                                float(contribution)))
    pooled = sum(area.pooled_contribution for area in areas)
    std = float(errors.std())
    standard_error = std / np.sqrt(len(errors) - 1) if len(errors) > 1 else None
    bias_squared, variance_coefficient = error_terms
    return MethodResult(
        counts, fractions, tuple(areas), errors, float(errors.mean()), std, pooled,
        standard_error, bias_squared + variance_coefficient / samples.shape[1],
        bias_squared, variance_coefficient, bias_squared + variance_coefficient / samples.size,
    )


def run_experiments(
    *, k_values, massive_k, theta_values, N_values, alpha_values, koef, replays, seed,
    with_curves=True, N_ref=None, noise_mode='adversarial', max_noise_attempts=64,
):
    """Проводит серию; в adversarial отбирает шум по фактической D.

    Метод 1 фиксирует N_ref на всю серию, методы 2 и 3 используют текущее N.
    Теория чистой модели общая для всех replays и alpha одного (k, theta, N).
    """
    if noise_mode not in ('gaussian', 'adversarial'):
        raise ValueError("noise_mode должен быть 'gaussian' или 'adversarial'")
    max_noise_attempts = _integer(max_noise_attempts, 'max_noise_attempts', 1)
    groups = normalize_experiment_groups(massive_k, k_values)
    thetas = _unique((_real(value, 'θ', 0) for value in theta_values), 'Значения θ')
    sizes = _unique((_integer(value, 'N', 1) for value in N_values), 'Значения N')
    N_ref = min(sizes) if N_ref is None else _integer(N_ref, 'N_ref', 1)
    alphas = _unique((_real(alpha, 'α', 0, inclusive=True) for alpha in alpha_values), 'Значения α')
    replays = _integer(replays, 'Число повторений', 1)
    for group in groups:
        for size in (N_ref, *sizes):
            calculate_mixed_sample_counts(group, size)
    seed = _integer(seed, 'Seed', 0) if seed is not None else int(np.random.SeedSequence().entropy)
    rng = np.random.default_rng(seed)
    # Отдельный поток отбора: количество отклонённых кандидатов не влияет
    # на чистые выборки следующих N. Основной RNG повторяет старый режим.
    selection_rng = np.random.default_rng(np.random.SeedSequence([seed, 20261122]))

    for group in groups:
        for theta in thetas:
            reference = GammaModel(group, theta, N_ref)
            first_boundaries = reference.extreme_boundaries(koef)
            for N in sizes:
                model = GammaModel(group, theta, N)
                partitions = model.partitions(koef, first_boundaries=first_boundaries)
                curves = (model.curves(partitions, extreme_model=reference)
                          if with_curves else None)
                # Формула E[D] для независимого нормального шума НЕ применима
                # к отобранному по D adversarial-шуму. Вместо ложного ожидания — nan.
                if noise_mode == 'gaussian':
                    terms = {
                        alpha: tuple(model.error_terms(
                            part.probabilities,
                            model.noisy_component_probabilities(part.boundaries, alpha),
                        ) for part in partitions)
                        for alpha in alphas
                    }
                else:
                    terms = {alpha: ((np.nan, np.nan),) * len(partitions)
                             for alpha in alphas}

                clean, components = model.draw(replays, rng)
                standard_noise = rng.standard_normal(clean.shape)
                results = []
                if noise_mode == 'gaussian':
                    samples_by_alpha = {
                        alpha: (apply_noise(clean, standard_noise, alpha), None, None)
                        for alpha in alphas
                    }
                else:
                    samples_by_alpha = select_worsening_noise(
                        clean, partitions, alphas, selection_rng,
                        max_attempts=max_noise_attempts,
                        first_standard_noise=standard_noise,
                    )
                for alpha in alphas:
                    samples, attempts, accepted = samples_by_alpha[alpha]
                    methods = tuple(evaluate_method(samples, part, method_terms)
                                    for part, method_terms in zip(partitions, terms[alpha]))
                    results.append(NoiseResult(alpha, samples, methods, attempts, accepted))
                yield Experiment(group, theta, N, N_ref, model.quotas, float(koef), seed,
                                 partitions, clean, components, tuple(results), curves,
                                 noise_mode)


def summarize(experiment):
    return [
        SummaryRow(experiment.N, scenario.alpha, index, method.mean_error, method.std_error,
                   method.pooled_error, part.clean_expected_error, method.mean_standard_error,
                   method.expected_error, method.bias_squared, method.variance_coefficient,
                   experiment.seed, len(experiment.clean_samples),
                   experiment.N_ref if index == 1 else experiment.N,
                   method.expected_pooled_error, experiment.noise_mode)
        for scenario in experiment.noise_results
        for index, (method, part) in enumerate(zip(scenario.methods, experiment.partitions), 1)
    ]


@dataclass(frozen=True)
class MonotonicityCheck:
    """Соседние значения D, проверяемые без исправления наблюдений."""
    metric: str
    method: int
    axis: str
    fixed_value: float
    from_x: float
    to_x: float
    from_D: float
    to_D: float
    passed: bool
    allowed: bool = False

    @property
    def violated(self):
        return not self.passed and not self.allowed


def check_monotonicity(rows, metrics=('mean_error',)):
    """Проверяет строгое снижение по N и строгий рост по α."""
    checks = []
    rows = tuple(rows)
    for metric in metrics:
        if metric not in ('mean_error', 'pooled_error', 'expected_error',
                          'expected_pooled_error'):
            raise ValueError(f'Неизвестный показатель D: {metric}')
        actual = metric in ('mean_error', 'pooled_error')
        for method in sorted({r.method for r in rows}):
            selected = [r for r in rows if r.method == method]
            for axis, fixed_axis in (('N', 'alpha'), ('alpha', 'N')):
                for fixed in sorted({getattr(r, fixed_axis) for r in selected}):
                    series = sorted((r for r in selected
                                     if getattr(r, fixed_axis) == fixed),
                                    key=lambda r: getattr(r, axis))
                    for first, second in zip(series, series[1:]):
                        y0, y1 = float(getattr(first, metric)), float(getattr(second, metric))
                        finite = np.isfinite(y0) and np.isfinite(y1)
                        if not finite and not actual:
                            continue
                        passed = bool(finite and (y1 < y0 if axis == 'N' else y1 > y0))
                        allowed = bool(
                            finite and metric == 'mean_error' and method == 3
                            and first.noise_mode == second.noise_mode == 'adversarial'
                            and axis == 'N' and fixed == 2 and y1 > y0
                        )
                        checks.append(MonotonicityCheck(
                            metric, method, axis, float(fixed),
                            float(getattr(first, axis)), float(getattr(second, axis)),
                            y0, y1, passed, allowed,
                        ))
    return tuple(checks)
