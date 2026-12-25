"""Три способа разбиения гамма-смеси и расхождение долей."""

from dataclasses import dataclass, replace
from itertools import groupby, pairwise
from numbers import Integral, Real
from operator import attrgetter

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammainc, gammaincc, gammaincinv, gammainccinv, logsumexp
from scipy.stats import gamma


MINIMUM_LEVEL = 0.33
MAXIMUM_LEVEL = 0.66
EXTREME_LEVEL = 0.7
# F_min = 1 − (1 − F)³, F_max = F³. Решаем оба условия относительно F(Γ).
_BOUNDARY_LEVELS = (
    -np.expm1(np.log1p(-MINIMUM_LEVEL) / 3),
    np.cbrt(MAXIMUM_LEVEL),
)


@dataclass(frozen=True)
class TheoryResult:
    shape: float
    scale: float
    boundaries: tuple[float, float]
    mixture_probabilities: np.ndarray
    probabilities: np.ndarray
    error: float
    extremes: tuple[float, float] | None = None

    @property
    def contributions(self):
        return relative_contributions(self.mixture_probabilities, self.probabilities)


@dataclass(frozen=True)
class NoiseResult:
    alpha: float
    samples: np.ndarray
    shapes: np.ndarray
    scales: np.ndarray
    boundaries: np.ndarray
    counts: np.ndarray  # строки — повторения, столбцы — области слева направо
    fractions: np.ndarray
    probabilities: np.ndarray  # вероятности эталона в границах каждого повтора
    errors: np.ndarray
    mean_error: float
    std_error: float
    contributions: np.ndarray
    effective_alphas: np.ndarray
    candidate_attempts: np.ndarray | None = None
    accepted: np.ndarray | None = None
    selected_attempt: np.ndarray | None = None


@dataclass(frozen=True)
class Experiment:
    k_values: tuple[float, ...]
    theta: float
    N: int
    quotas: tuple[int, ...]
    seed: int
    theory: TheoryResult
    clean_samples: np.ndarray
    component_indices: np.ndarray
    noise_results: tuple[NoiseResult, ...]
    noise_mode: str
    method: int = 1
    max_noise_attempts: int = 64


@dataclass(frozen=True)
class SummaryRow:
    N: int
    alpha: float
    theoretical_error: float
    mean_error: float
    std_error: float
    seed: int
    replays: int
    noise_mode: str
    fallback_count: int = 0
    method: int = 1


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
    """Возвращает строго равные квоты. N должно делиться на число компонент."""
    if not k_values:
        raise ValueError('Нужна хотя бы одна компонента k')
    N = _integer(N, 'N', len(k_values))
    count, remainder = divmod(N, len(k_values))
    if remainder:
        raise ValueError(f'N={N} не делится на число компонент k={len(k_values)}')
    return [count] * len(k_values)


def _gamma_boundaries(shapes, scales):
    """Границы для гамма-распределений, оценённых по выборкам."""
    return scales[..., None] * gammaincinv(shapes[..., None], _BOUNDARY_LEVELS)


def _ordered_boundaries(boundaries):
    left, right = np.moveaxis(boundaries, -1, 0)
    return (0 < left) & (left < right) & np.isfinite(right)


def _gamma_probabilities(shape, scale, boundaries):
    left, right = np.moveaxis(np.asarray(boundaries), -1, 0) / scale
    cdf_left = gammainc(shape, left)
    sf_right = gammaincc(shape, right)
    # Вычитание функций выживания точнее в правом хвосте.
    middle = np.where(
        cdf_left < 0.5,
        gammainc(shape, right) - cdf_left,
        gammaincc(shape, left) - sf_right,
    )
    return np.stack((cdf_left, middle, sf_right), axis=-1)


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
        self._shapes = np.asarray(self.k_values)
        self._weights = np.asarray(self.quotas) / self.N

    def cdf(self, x):
        x = np.maximum(0, np.atleast_1d(x)) / self.theta
        return self._weights @ gammainc(self._shapes[:, None], x)

    def sf(self, x):
        x = np.maximum(0, np.atleast_1d(x)) / self.theta
        return self._weights @ gammaincc(self._shapes[:, None], x)

    def logpdf(self, x):
        component_logpdf = gamma.logpdf(np.atleast_1d(x), self._shapes[:, None], scale=self.theta)
        return logsumexp(component_logpdf + np.log(self._weights[:, None]), axis=0)

    def _quantile(self, probability):
        """Находит квантиль смеси между квантилями её компонент."""
        # Решаем при θ=1, чтобы точность поиска не зависела от масштаба.
        component_quantiles = gammaincinv(self._shapes, probability)
        lower = float(component_quantiles.min())
        upper = float(component_quantiles.max())
        if lower == upper or not np.isfinite(upper):
            return self.theta * upper

        def residual(x):
            return self._weights @ gammainc(self._shapes, x) - probability

        # Корень может совпасть с краем интервала с точностью до округления.
        if residual(lower) >= 0:
            return self.theta * lower
        if residual(upper) <= 0:
            return self.theta * upper
        return self.theta * brentq(
            residual, lower, upper, xtol=np.nextafter(0., 1.), rtol=1e-14, maxiter=1200,
        )

    def component_probabilities(self, boundaries):
        """Вероятности трёх областей по каждой компоненте чистой смеси."""
        boundaries = np.asarray(boundaries)
        if boundaries.shape != (2,) or not _ordered_boundaries(boundaries):
            raise ValueError('Границы должны удовлетворять 0 < Γ₁ < Γ₂ < ∞')
        return _gamma_probabilities(self._shapes, self.theta, boundaries)

    def extreme_boundaries(self, koef=EXTREME_LEVEL):
        """Для текущих квот находит P(min ≤ x_min) = P(max ≥ x_max) = koef."""
        koef = _real(koef, 'koef', 0)
        if koef >= 1:
            raise ValueError('koef должно быть меньше 1')
        target = np.log1p(-koef)
        tail = -np.expm1(target / self.N)

        def find_extreme(probability, inverse):
            # Решаем при θ=1. Логарифмы заменяют произведение по всем N точкам.
            def residual(x):
                with np.errstate(divide='ignore'):
                    return np.dot(self.quotas, np.log1p(-probability(self._shapes, x))) - target

            bounds = inverse(self._shapes, tail)
            lower, upper = float(bounds.min()), float(bounds.max())
            if lower == upper:
                return lower * self.theta
            # При округлении корень может совпасть с крайней квантилью.
            left, right = residual(lower), residual(upper)
            if np.signbit(left) == np.signbit(right):
                return self.theta * (lower if abs(left) <= abs(right) else upper)
            return self.theta * brentq(
                residual, lower, upper, xtol=np.nextafter(0., 1.), rtol=1e-14, maxiter=1200,
            )

        x_min = find_extreme(gammainc, gammaincinv)
        x_max = find_extreme(gammaincc, gammainccinv)
        if not 0 < x_min < x_max < np.inf:
            raise ValueError(f'Метод 3, k={self.k_values}, θ={self.theta:g}, N={self.N}, '
                             f'koef={koef:g}. Нужны 0 < x_min < x_max < ∞. '
                             'Увеличьте N или уменьшите koef.')
        return x_min, x_max

    def theory(self, method=1, *, koef=EXTREME_LEVEL):
        """Границы по чистой смеси и DΣ относительно эталонной гаммы."""
        extremes = None
        if method == 1:
            boundaries = tuple(self._quantile(level) for level in _BOUNDARY_LEVELS)
        elif method == 2:
            boundaries = (self._quantile(1 / 3), self._quantile(2 / 3))
        elif method == 3:
            extremes = self.extreme_boundaries(koef)
            x_min, x_max = extremes
            width = (x_max - x_min) / 3
            boundaries = (x_min + width, x_min + 2 * width)
        else:
            raise ValueError('Номер метода должен быть 1, 2 или 3')

        # Var(X) = θ² * (E[k] + Var(k)). Считаем Var(k) / E[k],
        # чтобы подобрать масштаб без промежуточного возведения θ в квадрат.
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            mean_shape = self._weights @ self._shapes
            dispersion = mean_shape * (self._weights @ np.square(self._shapes / mean_shape - 1))
            shape = mean_shape / (1 + dispersion)
            scale = self.theta * (1 + dispersion)

        if not _ordered_boundaries(boundaries):
            raise ValueError(f'Чистая смесь k={self.k_values}, θ={self.theta:g}: '
                             'границы смеси должны удовлетворять 0 < Γ₁ < Γ₂ < ∞')

        # Интегралы плотностей на трёх интервалах считаем через их функции распределения.
        probabilities = _gamma_probabilities(shape, scale, boundaries)
        mixture_probabilities = self._weights @ self.component_probabilities(boundaries)
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            discrepancy = float(relative_error(mixture_probabilities, probabilities))
        if not np.all(probabilities > 0) or not np.isfinite(discrepancy):
            raise ValueError(f'Чистая смесь k={self.k_values}, θ={self.theta:g}: '
                             'для DΣ нужны положительные вероятности эталона и конечное расхождение')
        return TheoryResult(
            shape=float(shape),
            scale=float(scale),
            boundaries=(float(boundaries[0]), float(boundaries[1])),
            mixture_probabilities=mixture_probabilities,
            probabilities=probabilities,
            error=discrepancy,
            extremes=extremes,
        )

    def draw(self, replays, rng):
        """Перемешиваем квоты и применяем обратную функцию каждой компоненты."""
        components = np.repeat(np.arange(len(self.quotas)), self.quotas)
        labels = rng.permuted(np.broadcast_to(components, (replays, self.N)), axis=1)
        uniform = rng.random(labels.shape)
        # random выдаёт [0, 1). Для обратного преобразования исключаем ноль.
        uniform[uniform == 0] = np.nextafter(0., 1.)
        samples = self.theta * gammaincinv(self._shapes[labels], uniform)
        return samples, labels


def _add_noise(samples, standard_noise, alpha):
    with np.errstate(over='ignore', invalid='ignore'):
        return np.maximum(0.0, samples + alpha * standard_noise)


def apply_noise(samples, standard_noise, alpha):
    """Y = max(0, X + αZ). Для α=0 сохраняет чистые наблюдения."""
    alpha = _real(alpha, 'α', 0, inclusive=True)
    if alpha == 0:
        return samples
    noisy = _add_noise(samples, standard_noise, alpha)
    if not np.all(np.isfinite(noisy)):
        raise ValueError('Зашумлённая выборка содержит неконечные значения')
    return noisy


def _count_areas(samples, boundaries):
    left, right = np.moveaxis(boundaries, -1, 0)
    n_left = np.count_nonzero(samples <= left[..., None], axis=1)
    n_right = np.count_nonzero(samples >= right[..., None], axis=1)
    return np.column_stack((n_left, samples.shape[1] - n_left - n_right, n_right))


def classify_samples(samples, boundaries):
    """Для каждого повторения возвращает счётчики [x≤Γ₁, Γ₁<x<Γ₂, x≥Γ₂]."""
    samples = np.asarray(samples)
    boundaries = np.asarray(boundaries)
    if samples.ndim != 2 or boundaries.shape not in ((2,), (len(samples), 2)):
        raise ValueError('Нужна матрица наблюдений и одна пара границ или пара на каждый повтор')
    if not np.all(_ordered_boundaries(boundaries)) or not np.all(np.isfinite(samples)):
        raise ValueError('Для классификации нужны границы 0 < Γ₁ < Γ₂ < ∞ и конечные наблюдения')
    return _count_areas(samples, boundaries)


def relative_contributions(observed_fractions, probabilities):
    """Вклады трёх интервалов в Δ или DΣ."""
    p = np.asarray(probabilities)
    return np.abs(observed_fractions - p) / p


def relative_error(observed_fractions, probabilities):
    return relative_contributions(observed_fractions, probabilities).sum(axis=-1)


@dataclass(frozen=True)
class _ReplayEvaluation:
    shapes: np.ndarray
    scales: np.ndarray
    boundaries: np.ndarray
    counts: np.ndarray
    fractions: np.ndarray
    probabilities: np.ndarray
    contributions: np.ndarray
    errors: np.ndarray


def _evaluate_replays(samples, theory, *, fixed=False):
    # Нормировка перед оценкой моментов позволяет работать с малым и большим θ.
    # Неопределённые подгонки получают NaN и отсеиваются при отборе шума.
    # Одинаковый порядок суммирования нужен для чистых выборок и кандидатов.
    samples = np.ascontiguousarray(samples)
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        magnitude = samples.max(axis=1)
        normalized = samples / magnitude[:, None]
        mean = normalized.mean(axis=1)
        variance = normalized.var(axis=1)
        shapes = mean**2 / variance
        scales = magnitude * (variance / mean)
        if fixed:
            # Параметры подгонки остаются в CSV для справки и не влияют на разбиение.
            boundaries = np.broadcast_to(theory.boundaries, (len(samples), 2))
            probabilities = np.broadcast_to(theory.mixture_probabilities, (len(samples), 3))
        else:
            boundaries = _gamma_boundaries(shapes, scales)
            probabilities = _gamma_probabilities(theory.shape, theory.scale, boundaries)
        counts = _count_areas(samples, boundaries)
        fractions = counts / samples.shape[1]
        contributions = relative_contributions(fractions, probabilities)
        errors = contributions.sum(axis=1)

    valid = (
        (variance > 0) & _ordered_boundaries(boundaries)
        & np.all(probabilities > 0, axis=1) & np.isfinite(errors)
    )
    return _ReplayEvaluation(
        shapes, scales, boundaries, counts, fractions, probabilities, contributions,
        np.where(valid, errors, np.nan),
    )


def _scenario(samples, alpha, theory, effective_alphas, *, context, attempts=None, accepted=None,
              fixed=False, selected_attempt=None):
    evaluated = _evaluate_replays(samples, theory, fixed=fixed)
    undefined = np.flatnonzero(~np.isfinite(evaluated.errors))
    if undefined.size:
        j = undefined[0]
        if not np.all(np.isfinite(samples[j])):
            reason = 'выборка содержит неконечные значения'
        elif np.ptp(samples[j]) == 0:
            reason = 'нулевая дисперсия выборки'
        elif not _ordered_boundaries(evaluated.boundaries[j]):
            reason = 'некорректные границы гамма-распределения'
        else:
            reason = f'недопустимые вероятности эталона или Δ, p={evaluated.probabilities[j]}'
        raise ValueError(f'{context}, α={alpha:g}, повтор {j + 1}: {reason}')

    error_scale = max(1.0, evaluated.errors.max())
    scaled_errors = evaluated.errors / error_scale
    return NoiseResult(
        alpha=alpha,
        samples=samples,
        shapes=evaluated.shapes,
        scales=evaluated.scales,
        boundaries=evaluated.boundaries,
        counts=evaluated.counts,
        fractions=evaluated.fractions,
        probabilities=evaluated.probabilities,
        errors=evaluated.errors,
        mean_error=float(error_scale * scaled_errors.mean()),
        std_error=float(error_scale * scaled_errors.std()),
        contributions=evaluated.contributions,
        effective_alphas=effective_alphas,
        candidate_attempts=attempts,
        accepted=accepted,
        selected_attempt=selected_attempt,
    )


def select_worsening_noise(clean, theory, alphas, rng, *, max_attempts=64,
                           first_standard_noise=None, context='Эксперимент'):
    """Отбирает кандидатов со строгим ростом Δ и сохраняет последний принятый."""
    max_attempts = _integer(max_attempts, 'max_attempts', 1)
    replays, N = clean.shape
    if first_standard_noise is not None and first_standard_noise.shape != clean.shape:
        raise ValueError('first_standard_noise должен иметь форму clean')

    effective_alphas = np.zeros(replays)
    current = clean.copy()
    current_errors = _scenario(clean, 0.0, theory, effective_alphas, context=context).errors.copy()
    scenarios = {}
    for alpha in sorted(alphas):
        attempts = np.zeros(replays, dtype=int)
        accepted = np.zeros(replays, dtype=bool)
        if alpha > 0:
            for attempt in range(max_attempts):
                pending = np.flatnonzero(~accepted)
                if not pending.size:
                    break
                attempts[pending] += 1
                standard_noise = (
                    first_standard_noise[pending]
                    if attempt == 0 and first_standard_noise is not None
                    else rng.standard_normal((len(pending), N))
                )
                proposals = _add_noise(clean[pending], standard_noise, alpha)
                proposal_errors = _evaluate_replays(proposals, theory).errors
                changed = np.any(proposals != current[pending], axis=1)
                improved = changed & (proposal_errors > current_errors[pending])
                selected = pending[improved]
                current[selected] = proposals[improved]
                current_errors[selected] = proposal_errors[improved]
                effective_alphas[selected] = alpha
                accepted[selected] = True
        scenarios[alpha] = _scenario(
            current.copy(), alpha, theory, effective_alphas.copy(),
            context=context, attempts=attempts, accepted=accepted,
        )
    return scenarios


def run_experiments(
    *, k_values, massive_k, theta_values, N_values, alpha_values, replays, seed,
    noise_mode='adversarial', max_noise_attempts=64,
):
    """Подбирает гамму и вычисляет границы отдельно для каждого повтора."""
    if noise_mode not in ('gaussian', 'adversarial'):
        raise ValueError("noise_mode должен быть 'gaussian' или 'adversarial'")
    max_noise_attempts = _integer(max_noise_attempts, 'max_noise_attempts', 1)
    groups = normalize_experiment_groups(massive_k, k_values)
    thetas = _unique((_real(value, 'θ', 0) for value in theta_values), 'Значения θ')
    sizes = _unique((_integer(value, 'N', 2) for value in N_values), 'Значения N')
    alphas = _unique((_real(alpha, 'α', 0, inclusive=True) for alpha in alpha_values), 'Значения α')
    replays = _integer(replays, 'Число повторений', 1)
    for group in groups:
        for size in sizes:
            calculate_mixed_sample_counts(group, size)
    seed = _integer(seed, 'Seed', 0) if seed is not None else int(np.random.SeedSequence().entropy)
    rng = np.random.default_rng(seed)
    # Число отклонённых кандидатов не влияет на чистые выборки следующих N.
    selection_rng = np.random.default_rng(np.random.SeedSequence([seed, 20261122]))

    for group in groups:
        for theta in thetas:
            for N in sizes:
                model = GammaModel(group, theta, N)
                theory = model.theory()
                context = f'k={group}, θ={theta:g}, N={N}'
                clean, components = model.draw(replays, rng)
                standard_noise = rng.standard_normal(clean.shape)
                if noise_mode == 'gaussian':
                    scenarios = {
                        alpha: _scenario(_add_noise(clean, standard_noise, alpha), alpha, theory,
                                         np.full(replays, alpha), context=context)
                        for alpha in alphas
                    }
                else:
                    scenarios = select_worsening_noise(
                        clean, theory, alphas, selection_rng, max_attempts=max_noise_attempts,
                        first_standard_noise=standard_noise, context=context,
                    )
                yield Experiment(
                    group, theta, N, model.quotas, seed, theory, clean, components,
                    tuple(scenarios[alpha] for alpha in alphas), noise_mode,
                    max_noise_attempts=max_noise_attempts,
                )


def _paired_errors(samples, theories):
    """Два столбца Δ для одних и тех же кандидатов шума."""
    n = samples.shape[1]
    second, third = theories
    counts2 = _count_areas(samples, np.asarray(second.boundaries))
    counts3 = _count_areas(samples, np.asarray(third.boundaries))
    # При p = 1/3 сравниваем целые числители, чтобы округление квантилей
    # не превращало равные Δ в ложный рост или снижение.
    error2 = np.abs(3 * counts2 - n).sum(axis=1) / n
    error3 = relative_error(counts3 / n, third.mixture_probabilities)
    return np.column_stack((error2, error3))


def _select_pair(experiment, theories, larger):
    """Общий отбор для методов 2 и 3. Все кандидаты строятся от исходной X."""
    clean = experiment.clean_samples
    limit = experiment.max_noise_attempts
    # Отдельный поток для каждого случая. Число попыток не влияет на метод 1.
    params = np.array([experiment.theta, *experiment.k_values], dtype=np.float64)
    rng = np.random.default_rng(np.random.SeedSequence(
        [experiment.seed, 2, 3, experiment.N, *params.view(np.uint64).tolist()]
    ))
    current = clean.copy()
    errors = _paired_errors(clean, theories)
    effective = np.zeros(len(clean))
    scenarios = {}
    for alpha in sorted(s.alpha for s in experiment.noise_results):
        attempts = np.zeros(len(clean), dtype=int)
        chosen = np.zeros(len(clean), dtype=int)
        target_mean, target_std = errors.mean(axis=0), errors.std(axis=0)
        if larger is not None:
            # Идём от большего N к меньшему. Уже рассчитанная точка остаётся неизменной.
            bigger = larger[alpha]
            target_mean = np.maximum(target_mean, [s.mean_error for s in bigger])
            target_std = np.maximum(target_std, [s.std_error for s in bigger])

        def try_candidates(indices, required):
            attempts[indices] += 1
            x = clean[indices]
            y = _add_noise(x, rng.standard_normal(x.shape), alpha)
            proposed = _paired_errors(y, theories)
            valid = np.isfinite(y).all(axis=1) & (np.ptp(y, axis=1) > 0)
            gain = proposed - errors[indices]
            ok = valid & (gain >= 0).all(axis=1) & (gain[:, required] > 0).any(axis=1)
            selected = indices[ok]
            current[selected] = y[ok]
            errors[selected] = proposed[ok]
            effective[selected] = alpha
            chosen[selected] = attempts[selected]
            return indices[~ok]

        if alpha > 0:
            pending = np.arange(len(clean))
            for _ in range(limit):
                if not pending.size:
                    break
                pending = try_candidates(pending, slice(None))

            # Рост отдельных Δ ещё не гарантирует рост СКО. При нарушении
            # пробуем усилить расхождение в повторах выше обоих средних.
            # Каждая дополнительная попытка входит в тот же лимит.
            while True:
                means = errors.mean(axis=0)
                required = means <= target_mean
                if len(clean) > 1:
                    required |= errors.std(axis=0) <= target_std
                if not required.any():
                    break
                eligible = (attempts < limit) & (errors >= means).all(axis=1)
                if not eligible.any():
                    break
                try_candidates(np.flatnonzero(eligible), required)
        scenarios[alpha] = (current.copy(), effective.copy(), attempts, chosen)
    return scenarios


def compare_methods(experiment, *, koef=EXTREME_LEVEL, larger=None):
    """Сохраняет метод 1 и оценивает два фиксированных разбиения на общей паре X,Y."""
    if experiment.method != 1:
        raise ValueError('Для сравнения нужен исходный эксперимент метода 1')
    model = GammaModel(experiment.k_values, experiment.theta, experiment.N, quotas=experiment.quotas)
    theories = (model.theory(2), model.theory(3, koef=koef))
    if experiment.noise_mode == 'adversarial':
        data = _select_pair(experiment, theories, larger)
    else:
        data = {s.alpha: (s.samples, s.effective_alphas, None, None)
                for s in experiment.noise_results}
    cases = [experiment]
    for method, theory in enumerate(theories, 2):
        context = f'Метод {method}, k={model.k_values}, θ={model.theta:g}, N={model.N}'
        results = []
        for source in experiment.noise_results:
            samples, effective, attempts, chosen = data[source.alpha]
            results.append(_scenario(
                samples, source.alpha, theory, effective, context=context, fixed=True,
                attempts=attempts, accepted=None if chosen is None else chosen > 0,
                selected_attempt=chosen,
            ))
        cases.append(replace(experiment, method=method, theory=theory, noise_results=tuple(results)))
    return tuple(cases)


def compare_group(experiments, *, koef=EXTREME_LEVEL):
    """Для одной пары k, θ проверяем соседние N и сохраняем исходный порядок вывода."""
    cases = list(experiments)
    results = {}
    larger = None
    for original in sorted(cases, key=attrgetter('N'), reverse=True):
        triple = compare_methods(original, koef=koef, larger=larger)
        results[original.N] = triple
        larger = {a.alpha: (a, b) for a, b in zip(
            triple[1].noise_results, triple[2].noise_results, strict=True,
        )}
    for original in cases:
        yield results.pop(original.N)


def summarize(experiment):
    return [
        SummaryRow(
            experiment.N, scenario.alpha, experiment.theory.error, scenario.mean_error,
            scenario.std_error, experiment.seed, len(experiment.clean_samples), experiment.noise_mode,
            int(np.count_nonzero(scenario.effective_alphas != scenario.alpha)),
            experiment.method,
        )
        for scenario in experiment.noise_results
    ]


@dataclass(frozen=True)
class TrendCheck:
    axis: str
    first: SummaryRow
    second: SummaryRow | None
    metric: str

    @property
    def status(self):
        if self.second is None:
            return 'insufficient'
        if self.metric == 'std_error' and min(self.first.replays, self.second.replays) < 2:
            return 'insufficient'
        a = getattr(self.first, self.metric)
        b = getattr(self.second, self.metric)
        passed = b > a if self.axis == 'alpha' else b < a
        return 'pass' if passed else 'fail'


def check_monotonicity(rows):
    """Строгие сравнения соседних точек одной группы k, θ до округления."""
    checks = []
    for axis, fixed in (('alpha', 'N'), ('N', 'alpha')):
        ordered = sorted(rows, key=attrgetter(fixed, axis))
        for _, series in groupby(ordered, key=attrgetter(fixed)):
            points = list(series)
            pairs = pairwise(points) if len(points) > 1 else [(points[0], None)]
            for first, second in pairs:
                for metric in ('mean_error', 'std_error'):
                    checks.append(TrendCheck(axis, first, second, metric))
    return checks
