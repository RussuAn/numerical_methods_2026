import numpy as np

def hooke_jeeves(
    func,
    x0,
    step=0.5,
    q=2.0,
    p=2.0,
    eps1=1e-6,
    eps2=1e-12,
    max_iter=100000
):

    x_base = np.asarray(x0, dtype=float).copy()

    if np.isscalar(step):
        delta = np.full(x_base.size, float(step))
    else:
        delta = np.asarray(step, dtype=float).copy()

    if delta.shape != x_base.shape or np.any(delta <= 0):
        raise ValueError("Некоректна початкова величина кроку.")

    if q <= 1 or p <= 0 or eps1 <= 0 or eps2 <= 0:
        raise ValueError("Некоректні параметри методу.")

    def exploratory_search(start, current_step, reduce_step):

        point = start.copy()
        value = float(func(point))
        step_values = current_step.copy()

        for i in range(point.size):

            trial = point.copy()
            trial[i] += step_values[i]
            trial_value = float(func(trial))

            if trial_value < value:
                point, value = trial, trial_value
                continue

            trial = point.copy()
            trial[i] -= step_values[i]
            trial_value = float(func(trial))

            if trial_value < value:
                point, value = trial, trial_value
                continue

            if reduce_step:

                while step_values[i] >= eps1:

                    step_values[i] /= q

                    if step_values[i] < eps1:
                        break

                    trial = point.copy()
                    trial[i] += step_values[i]
                    trial_value = float(func(trial))

                    if trial_value < value:
                        point, value = trial, trial_value
                        break

                    trial = point.copy()
                    trial[i] -= step_values[i]
                    trial_value = float(func(trial))

                    if trial_value < value:
                        point, value = trial, trial_value
                        break

        return point, value, step_values

    current = x_base.copy()
    f_base = float(func(x_base))
    f_current = f_base

    trajectory = [x_base.copy()]
    need_exploratory = True

    for iteration in range(1, max_iter + 1):

        if need_exploratory:

            current, f_current, delta = exploratory_search(
                x_base, delta, reduce_step=True
            )

            if np.array_equal(current, x_base):
                break

            if not np.array_equal(current, trajectory[-1]):
                trajectory.append(current.copy())

            if (
                np.linalg.norm(current - x_base) < eps1
                and abs(f_current - f_base) < eps2
            ):
                break

        pattern_start = current + p * (current - x_base)

        pattern_point, f_pattern, _ = exploratory_search(
            pattern_start, delta, reduce_step=False
        )

        if f_pattern < f_current:

            x_base = current.copy()
            f_base = f_current

            current = pattern_point
            f_current = f_pattern

            if not np.array_equal(current, trajectory[-1]):
                trajectory.append(current.copy())

            need_exploratory = False

            if (
                np.linalg.norm(current - x_base) < eps1
                and abs(f_current - f_base) < eps2
            ):
                break

        else:

            x_base = current.copy()
            f_base = f_current

            need_exploratory = True

    else:
        raise RuntimeError(
            "Перевищено максимальну кількість ітерацій."
        )

    return (
        current,
        f_current,
        iteration,
        np.asarray(trajectory),
        delta
    )

def rosenbrock(x):
    x1, x2 = x

    return (
        100 * (x1**2 - x2)**2
        + (x1 - 1)**2
    )

def system_objective(x):
    x1, x2 = x

    f1 = x1**2 + x2**2 - 4
    f2 = x1 - x2

    return f1**2 + f2**2