"""European and discrete Asian options under risk-neutral GBM."""

from math import isfinite
from numbers import Integral, Real
from time import perf_counter

import numpy as np
from scipy.stats import norm


def _positive(**values):
    for name, x in values.items():
        if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x) or x <= 0:
            raise ValueError(f"{name} must be finite and positive.")


def _count(name, value, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")


def black_scholes(S, K, T, r, sigma, option_type="call"):
    _positive(S=S, K=K, T=T, sigma=sigma)
    return _black_scholes(S, K, T, r, sigma, option_type)


def _black_scholes(S, K, T, r, sigma, option_type="call"):
    d1 = (
        np.log(S / K) + (r + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

    elif option_type == "put":
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    else:
        raise ValueError("option_type must be 'call' or 'put'.")


def simulate_terminal_price(S, T, r, sigma, Z):
    _positive(S=S, T=T, sigma=sigma)
    return _simulate_terminal_price(S, T, r, sigma, Z)


def _simulate_terminal_price(S, T, r, sigma, Z):
    return S * np.exp(
        (r - 0.5 * sigma**2) * T
        + sigma * np.sqrt(T) * Z
    )


def option_payoff(ST, K, option_type="call"):
    _positive(K=K)
    return _option_payoff(ST, K, option_type)


def _option_payoff(ST, K, option_type="call"):
    if option_type == "call":
        return np.maximum(ST - K, 0)

    elif option_type == "put":
        return np.maximum(K - ST, 0)

    else:
        raise ValueError("Invalid option type.")


def monte_carlo_price(
    S, K, T, r, sigma, N,
    option_type="call", seed=42
):
    _positive(S=S, K=K, T=T, sigma=sigma)
    _count("N", N, 2)
    start = perf_counter()

    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(N)

    ST = _simulate_terminal_price(S, T, r, sigma, Z)

    discounted_payoffs = (
        np.exp(-r * T)
        * _option_payoff(ST, K, option_type)
    )

    price = np.mean(discounted_payoffs)

    variance = np.var(discounted_payoffs, ddof=1)
    se = np.sqrt(variance / N)

    critical_value = norm.ppf(0.975)

    ci_lower = price - critical_value * se
    ci_upper = price + critical_value * se

    runtime = perf_counter() - start

    return {
        "Price": price,
        "Variance": variance,
        "Standard Error": se,
        "CI Lower": ci_lower,
        "CI Upper": ci_upper,
        "Runtime (s)": runtime,
        "Payoff Evaluations": N
    }


def antithetic_mc_price(
    S, K, T, r, sigma, N,
    option_type="call", seed=42
):
    _positive(S=S, K=K, T=T, sigma=sigma)
    _count("N", N, 4)
    if N % 2 != 0:
        raise ValueError("N must be even and at least 4.")

    start = perf_counter()

    M = N // 2

    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(M)

    ST_positive = _simulate_terminal_price(
        S, T, r, sigma, Z
    )

    ST_negative = _simulate_terminal_price(
        S, T, r, sigma, -Z
    )

    discount = np.exp(-r * T)

    payoff_positive = discount * _option_payoff(
        ST_positive, K, option_type
    )

    payoff_negative = discount * _option_payoff(
        ST_negative, K, option_type
    )

    paired_payoffs = (
        payoff_positive + payoff_negative
    ) / 2

    price = np.mean(paired_payoffs)

    variance = np.var(paired_payoffs, ddof=1)
    se = np.sqrt(variance / M)

    critical_value = norm.ppf(0.975)

    ci_lower = price - critical_value * se
    ci_upper = price + critical_value * se
    runtime = perf_counter() - start

    correlation = np.corrcoef(
        payoff_positive, payoff_negative
    )[0, 1]

    return {
        "Price": price,
        "Variance": variance,
        "Standard Error": se,
        "CI Lower": ci_lower,
        "CI Upper": ci_upper,
        "Runtime (s)": runtime,
        "Payoff Evaluations": N,
        "Independent Draws": M,
        "Payoff Correlation": correlation
    }


def control_variate_mc_price(
    S, K, T, r, sigma, N,
    option_type="call", seed=42,
    pilot_fraction=0.05
):
    _positive(S=S, K=K, T=T, sigma=sigma)
    _count("N", N, 2)
    if not 0 < pilot_fraction < 1:
        raise ValueError("Invalid pilot fraction.")

    N_pilot = int(N * pilot_fraction)
    N_main = N - N_pilot

    if N_pilot < 2 or N_main < 2:
        raise ValueError("Insufficient sample size.")

    start = perf_counter()

    seed_sequence = np.random.SeedSequence(seed)
    pilot_seed, main_seed = seed_sequence.spawn(2)

    rng_pilot = np.random.default_rng(pilot_seed)
    rng_main = np.random.default_rng(main_seed)

    discount = np.exp(-r * T)

    # Independent pilot sample
    Z_pilot = rng_pilot.standard_normal(N_pilot)

    ST_pilot = _simulate_terminal_price(
        S, T, r, sigma, Z_pilot
    )

    X_pilot = discount * _option_payoff(
        ST_pilot, K, option_type
    )

    Y_pilot = discount * ST_pilot

    covariance = np.cov(
        X_pilot, Y_pilot, ddof=1
    )[0, 1]

    control_variance = np.var(Y_pilot, ddof=1)

    if control_variance <= 0:
        raise ValueError("Control variance must be positive.")

    beta = covariance / control_variance

    # Independent main sample
    Z_main = rng_main.standard_normal(N_main)

    ST_main = _simulate_terminal_price(
        S, T, r, sigma, Z_main
    )

    X_main = discount * _option_payoff(
        ST_main, K, option_type
    )

    Y_main = discount * ST_main

    adjusted_payoffs = X_main - beta * (Y_main - S)

    price = np.mean(adjusted_payoffs)

    variance = np.var(adjusted_payoffs, ddof=1)

    se = np.sqrt(variance / N_main)

    critical_value = norm.ppf(0.975)

    ci_lower = price - critical_value * se
    ci_upper = price + critical_value * se
    runtime = perf_counter() - start

    correlation = np.corrcoef(
        X_main, Y_main
    )[0, 1]

    return {
        "Price": price,
        "Variance": variance,
        "Standard Error": se,
        "CI Lower": ci_lower,
        "CI Upper": ci_upper,
        "Runtime (s)": runtime,
        "Payoff Evaluations": N,
        "Independent Draws": N,
        "Pilot Sample": N_pilot,
        "Main Sample": N_main,
        "Beta": beta,
        "Control Correlation": correlation
    }


def black_scholes_greeks(
    S, K, T, r, sigma, option_type="call"
):
    _positive(S=S, K=K, T=T, sigma=sigma)
    d1 = (
        np.log(S / K)
        + (r + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    if option_type == "call":
        delta = norm.cdf(d1)

    elif option_type == "put":
        delta = norm.cdf(d1) - 1

    else:
        raise ValueError("Invalid option type.")

    gamma = (
        norm.pdf(d1)
        / (S * sigma * np.sqrt(T))
    )

    return {
        "Delta": delta,
        "Gamma": gamma
    }


def monte_carlo_greeks(
    S, K, T, r, sigma, N,
    h=1.0,
    option_type="call",
    use_crn=True,
    seed=42
):
    _positive(S=S, K=K, T=T, sigma=sigma)
    _count("N", N, 2)
    if not 0 < h < S:
        raise ValueError("h must be between 0 and S.")
    start = perf_counter()

    rng = np.random.default_rng(seed)

    if use_crn:

        Z = rng.standard_normal(N)

        Z_up = Z
        Z_mid = Z
        Z_down = Z

    else:

        Z_up = rng.standard_normal(N)
        Z_mid = rng.standard_normal(N)
        Z_down = rng.standard_normal(N)

    discount = np.exp(-r * T)

    ST_up = _simulate_terminal_price(
        S + h, T, r, sigma, Z_up
    )

    ST_mid = _simulate_terminal_price(
        S, T, r, sigma, Z_mid
    )

    ST_down = _simulate_terminal_price(
        S - h, T, r, sigma, Z_down
    )

    X_up = discount * _option_payoff(
        ST_up, K, option_type
    )

    X_mid = discount * _option_payoff(
        ST_mid, K, option_type
    )

    X_down = discount * _option_payoff(
        ST_down, K, option_type
    )

    delta_samples = (
        X_up - X_down
    ) / (2 * h)

    gamma_samples = (
        X_up - 2 * X_mid + X_down
    ) / h**2

    delta = np.mean(delta_samples)
    gamma = np.mean(gamma_samples)

    delta_se = (
        np.std(delta_samples, ddof=1)
        / np.sqrt(N)
    )

    gamma_se = (
        np.std(gamma_samples, ddof=1)
        / np.sqrt(N)
    )

    runtime = perf_counter() - start

    return {
        "Delta": delta,
        "Gamma": gamma,
        "Delta SE": delta_se,
        "Gamma SE": gamma_se,
        "Runtime (s)": runtime,
        "Payoff Evaluations": 3 * N,
        "Independent Draws": N if use_crn else 3 * N
    }


def analytical_finite_difference(
    S, K, T, r, sigma, h,
    option_type="call"
):
    if not 0 < h < S:
        raise ValueError("h must be between 0 and S.")
    _positive(S=S, K=K, T=T, sigma=sigma)
    V_up = _black_scholes(
        S + h, K, T, r, sigma, option_type
    )

    V_mid = _black_scholes(
        S, K, T, r, sigma, option_type
    )

    V_down = _black_scholes(
        S - h, K, T, r, sigma, option_type
    )

    delta_fd = (V_up - V_down) / (2 * h)

    gamma_fd = (
        V_up - 2 * V_mid + V_down
    ) / h**2

    return {
        "Delta": delta_fd,
        "Gamma": gamma_fd
    }


def simulate_stock_paths(
    S, T, r, sigma, N, m, rng
):
    _positive(S=S, T=T, sigma=sigma)
    _count("N", N)
    _count("m", m)
    return _simulate_stock_paths(S, T, r, sigma, N, m, rng)


def _simulate_stock_paths(
    S, T, r, sigma, N, m, rng
):
    dt = T / m

    Z = rng.standard_normal((N, m))

    log_increments = (
        (r - 0.5 * sigma**2) * dt
        + sigma * np.sqrt(dt) * Z
    )

    log_paths = np.cumsum(
        log_increments, axis=1
    )

    paths = S * np.exp(log_paths)

    return paths


def geometric_asian_call(
    S, K, T, r, sigma, m
):
    _positive(S=S, K=K, T=T, sigma=sigma)
    _count("m", m)
    return _geometric_asian_call(S, K, T, r, sigma, m)


def _geometric_asian_call(
    S, K, T, r, sigma, m
):
    mean_log = (
        np.log(S)
        + (r - 0.5 * sigma**2)
        * T * (m + 1) / (2 * m)
    )

    var_log = (
        sigma**2 * T
        * (m + 1) * (2 * m + 1)
        / (6 * m**2)
    )

    std_log = np.sqrt(var_log)

    d1 = (
        mean_log - np.log(K) + var_log
    ) / std_log

    d2 = d1 - std_log

    price = np.exp(-r * T) * (
        np.exp(mean_log + 0.5 * var_log)
        * norm.cdf(d1)
        - K * norm.cdf(d2)
    )

    return price


def asian_mc_price(
    S, K, T, r, sigma, N, m,
    use_control=False,
    seed=42,
    pilot_fraction=0.05
):
    _positive(S=S, K=K, T=T, sigma=sigma)
    _count("N", N, 2)
    _count("m", m)
    start = perf_counter()

    discount = np.exp(-r * T)

    def calculate_payoffs(paths):

        arithmetic_mean = np.mean(
            paths, axis=1
        )

        geometric_mean = np.exp(
            np.mean(np.log(paths), axis=1)
        )

        X = discount * np.maximum(
            arithmetic_mean - K, 0
        )

        Y = discount * np.maximum(
            geometric_mean - K, 0
        )

        return X, Y

    if use_control:

        N_pilot = int(N * pilot_fraction)
        N_main = N - N_pilot

        if N_pilot < 2 or N_main < 2:
            raise ValueError("Insufficient samples.")

        pilot_seed, main_seed = (
            np.random.SeedSequence(seed).spawn(2)
        )

        rng_pilot = np.random.default_rng(
            pilot_seed
        )

        rng_main = np.random.default_rng(
            main_seed
        )

        pilot_paths = _simulate_stock_paths(
            S, T, r, sigma,
            N_pilot, m, rng_pilot
        )

        X_pilot, Y_pilot = calculate_payoffs(
            pilot_paths
        )

        control_variance = np.var(Y_pilot, ddof=1)
        beta = np.cov(X_pilot, Y_pilot, ddof=1)[0, 1] / control_variance if control_variance > 0 else 0.0

        main_paths = _simulate_stock_paths(
            S, T, r, sigma,
            N_main, m, rng_main
        )

        X, Y = calculate_payoffs(main_paths)

        expected_Y = _geometric_asian_call(
            S, K, T, r, sigma, m
        )

        samples = X - beta * (Y - expected_Y)


        payoff_evaluations = 2 * N

    else:

        N_pilot = 0
        N_main = N

        rng = np.random.default_rng(seed)

        paths = _simulate_stock_paths(
            S, T, r, sigma, N, m, rng
        )

        arithmetic_mean = np.mean(
            paths, axis=1
        )

        samples = discount * np.maximum(
            arithmetic_mean - K, 0
        )

        beta = np.nan
        correlation = np.nan

        payoff_evaluations = N

    price = np.mean(samples)

    variance = np.var(samples, ddof=1)

    se = np.sqrt(variance / N_main)

    critical_value = norm.ppf(0.975)
    ci_lower = price - critical_value * se
    ci_upper = price + critical_value * se
    runtime = perf_counter() - start
    if use_control:
        correlation = np.corrcoef(X, Y)[0, 1] if np.std(X) > 0 and np.std(Y) > 0 else np.nan

    return {
        "Price": price,
        "Variance": variance,
        "Standard Error": se,
        "CI Lower": ci_lower,
        "CI Upper": ci_upper,
        "Runtime (s)": runtime,
        "Paths": N,
        "Payoff Evaluations": payoff_evaluations,
        "Pilot Sample": N_pilot,
        "Main Sample": N_main,
        "Beta": beta,
        "Correlation": correlation
    }
