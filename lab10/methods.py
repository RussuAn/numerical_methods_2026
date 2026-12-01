import numpy as np

def f(x, y):
    return x + y

def exact_solution(x):
    return 2 * np.exp(x) - x - 1

def rk4_step(x, y, h):

    k1 = f(x, y)
    k2 = f(x + h / 2, y + h * k1 / 2)
    k3 = f(x + h / 2, y + h * k2 / 2)
    k4 = f(x + h, y + h * k3)

    return y + h / 6 * (
        k1 + 2 * k2 + 2 * k3 + k4
    )

def rk4_step_with_error(x, y, h):

    full = rk4_step(x, y, h)

    half = rk4_step(x, y, h / 2)
    half = rk4_step(x + h / 2, half, h / 2)

    error = abs(16 / 15 * (half - full))

    return full, error

def adams_method(a, b, y0, h):

    n = max(1, int(round((b - a) / h)))

    x = np.linspace(a, b, n + 1)

    y = np.zeros(n + 1)
    predictor = np.zeros(n + 1)

    error_estimate = np.full(n + 1, np.nan)

    y[0] = y0

    y[1], error_estimate[1] = rk4_step_with_error(
        x[0], y[0], x[1] - x[0]
    )

    for i in range(1, n):

        step = x[i + 1] - x[i]

        predictor[i + 1] = y[i] + step / 2 * (
            3 * f(x[i], y[i]) -
            f(x[i - 1], y[i - 1])
        )

        corrected = predictor[i + 1]

        for _ in range(2):

            corrected = y[i] + step / 2 * (
                f(x[i], y[i]) +
                f(x[i + 1], corrected)
            )

        y[i + 1] = corrected

        error_estimate[i + 1] = abs(
            (y[i + 1] - predictor[i + 1]) / 6
        )

    error_exact = y - exact_solution(x)

    return x, y, error_exact, error_estimate

def adams_auto(a, b, y0, h0, eps):

    x_values = [a]
    y_values = [y0]

    steps = []
    errors = []

    h = min(h0, b - a)

    while True:

        y_next, error = rk4_step_with_error(
            a, y0, h
        )

        if error <= eps:
            break

        h /= 2

        if h < 1e-8:
            raise RuntimeError(
                "Не вдалося підібрати початковий крок."
            )

    x = a + h

    x_values.append(x)
    y_values.append(y_next)

    steps.append(h)
    errors.append(error)

    previous_y = y0
    previous_h = h

    y = y_next

    while x < b - 1e-12:

        h_trial = min(h, b - x)

        while True:

            if not np.isclose(h_trial, previous_h):

                y_prev = rk4_step(
                    x, y, -h_trial
                )

            else:
                y_prev = previous_y

            predicted = y + h_trial / 2 * (
                3 * f(x, y) -
                f(x - h_trial, y_prev)
            )

            corrected = predicted

            for _ in range(2):

                corrected = y + h_trial / 2 * (
                    f(x, y) +
                    f(x + h_trial, corrected)
                )

            error = abs(
                (corrected - predicted) / 6
            )

            if error <= eps:
                break

            h_trial /= 2

            if h_trial < 1e-8:
                raise RuntimeError(
                    "Не вдалося підібрати крок."
                )

        previous_y = y
        previous_h = h_trial

        x += h_trial
        y = corrected

        x_values.append(x)
        y_values.append(y)

        steps.append(h_trial)
        errors.append(error)

        if error < eps / 8:
            h = h_trial * 2
        else:
            h = h_trial

    x_values = np.array(x_values)
    y_values = np.array(y_values)

    error_exact = np.abs(
        y_values - exact_solution(x_values)
    )

    return (
        x_values,
        y_values,
        error_exact,
        np.array(steps),
        np.array(errors)
    )

def runge_kutta(a, b, y0, h):

    n = max(1, int(round((b - a) / h)))

    x = np.linspace(a, b, n + 1)

    y = np.zeros(n + 1)

    error_estimate = np.full(n + 1, np.nan)

    y[0] = y0

    for i in range(n):

        step = x[i + 1] - x[i]

        y[i + 1], error_estimate[i + 1] = (
            rk4_step_with_error(
                x[i], y[i], step
            )
        )

    error_exact = y - exact_solution(x)

    return x, y, error_exact, error_estimate

def runge_auto(a, b, y0, h0, eps):

    x_values = [a]
    y_values = [y0]

    steps = []
    errors = []

    x = a
    y = y0
    h = h0

    while x < b - 1e-12:

        h_trial = min(h, b - x)

        while True:

            full = rk4_step(
                x, y, h_trial
            )

            half = rk4_step(
                x, y, h_trial / 2
            )

            half = rk4_step(
                x + h_trial / 2,
                half,
                h_trial / 2
            )

            error = abs(
                16 / 15 * (half - full)
            )

            if error <= eps:
                break

            h_trial /= 2

            if h_trial < 1e-8:
                raise RuntimeError(
                    "Не вдалося підібрати крок."
                )

        x += h_trial
        y = full

        x_values.append(x)
        y_values.append(y)

        steps.append(h_trial)
        errors.append(error)

        if error < eps / 32:
            h = h_trial * 2
        else:
            h = h_trial

    x_values = np.array(x_values)
    y_values = np.array(y_values)

    error_exact = np.abs(
        y_values - exact_solution(x_values)
    )

    return (
        x_values,
        y_values,
        error_exact,
        np.array(steps),
        np.array(errors)
    )