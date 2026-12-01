from pathlib import Path
import numpy as np

from methods import (
    f,
    exact_solution,
    adams_method,
    adams_auto,
    runge_kutta,
    runge_auto
)

from plots import (
    plot_solution,
    plot_errors,
    plot_steps,
    plot_step_error
)

A = 0.0
B = 1.0
Y0 = 1.0

H_ADAMS = 0.1
H_RK = 0.01

EPS = 1e-9

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

def show_results(name, x, y, error_exact, error_estimate):

    print("\n" + name)
    print("-" * 55)

    print("Кількість вузлів:", len(x))
    print("Останнє значення x:", x[-1])

    print("Чисельний розв'язок:", y[-1])
    print("Точний розв'язок:", exact_solution(B))

    print(
        "Максимальна фактична похибка:",
        np.max(np.abs(error_exact))
    )

    print(
        "Максимальна оцінка локальної похибки:",
        np.nanmax(np.abs(error_estimate))
    )

print("=" * 55)
print("ЧАСТИНА 1. МЕТОД АДАМСА")
print("=" * 55)

x_a, y_a, err_a, est_a = adams_method(
    A, B, Y0, H_ADAMS
)

show_results(
    "Адамс із заданим кроком",
    x_a, y_a, err_a, est_a
)

plot_solution(
    x_a, y_a, exact_solution,
    "Метод Адамса: чисельний та точний розв'язки",
    "adams_solution.png"
)

plot_errors(
    x_a, err_a, est_a,
    "Похибка розв'язку та оцінка похибки методу Адамса",
    "adams_errors.png"
)

x_aa, y_aa, err_aa, steps_a, est_aa = adams_auto(
    A, B, Y0, H_ADAMS, EPS
)

show_results(
    "Адамс з автоматичним вибором кроку",
    x_aa, y_aa, err_aa, est_aa
)

plot_steps(
    x_aa, steps_a,
    "Залежність кроку від x: метод Адамса",
    "adams_steps.png"
)

plot_errors(
    x_aa, err_aa, est_aa,
    "Похибка розв'язку та оцінка похибки методу Адамса",
    "adams_auto_errors.png"
)

print("\n" + "=" * 55)
print("ЧАСТИНА 2. МЕТОД РУНГЕ-КУТТА")
print("=" * 55)

x_r, y_r, err_r, est_r = runge_kutta(
    A, B, Y0, H_RK
)

show_results(
    "Рунге-Кутта із заданим кроком",
    x_r, y_r, err_r, est_r
)

plot_solution(
    x_r, y_r, exact_solution,
    "Метод Рунге-Кутта: чисельний та точний розв'язки",
    "rk4_solution.png"
)

plot_errors(
    x_r, err_r, est_r,
    "Похибка розв'язку та оцінка похибки методу Рунге-Кутта",
    "rk4_errors.png"
)

test_steps = [0.1, 0.05, 0.02, 0.01]

step_errors = []

print("\nЗалежність похибки від величини кроку:")
print("-" * 55)

for h in test_steps:

    x_test, y_test, error_test, _ = runge_kutta(
        A, B, Y0, h
    )

    max_error = np.max(np.abs(error_test))

    step_errors.append(max_error)

    print(
        f"h = {h:.3f}; "
        f"максимальна похибка = {max_error:.6e}"
    )

plot_step_error(
    test_steps,
    step_errors,
    "Залежність похибки від величини кроку",
    "rk4_step_error.png"
)

x_ra, y_ra, err_ra, steps_r, est_ra = runge_auto(
    A, B, Y0, H_RK, EPS
)

show_results(
    "Рунге-Кутта з автоматичним вибором кроку",
    x_ra, y_ra, err_ra, est_ra
)

plot_steps(
    x_ra, steps_r,
    "Залежність кроку від x: метод Рунге-Кутта",
    "rk4_steps.png"
)

plot_errors(
    x_ra, err_ra, est_ra,
    "Похибка розв'язку та оцінка похибки методу Рунге-Кутта",
    "rk4_auto_errors.png"
)

np.savetxt(
    DATA_DIR / "adams_fixed.txt",
    np.column_stack((
        x_a, y_a, err_a, est_a
    )),
    header="x y error_exact error_estimate",
    comments=""
)

np.savetxt(
    DATA_DIR / "adams_auto.txt",
    np.column_stack((
        x_aa,
        y_aa,
        err_aa,
        np.r_[np.nan, steps_a],
        np.r_[np.nan, est_aa]
    )),
    header="x y error_exact step error_estimate",
    comments=""
)

np.savetxt(
    DATA_DIR / "rk4_fixed.txt",
    np.column_stack((
        x_r, y_r, err_r, est_r
    )),
    header="x y error_exact error_estimate",
    comments=""
)

np.savetxt(
    DATA_DIR / "rk4_auto.txt",
    np.column_stack((
        x_ra,
        y_ra,
        err_ra,
        np.r_[np.nan, steps_r],
        np.r_[np.nan, est_ra]
    )),
    header="x y error_exact step error_estimate",
    comments=""
)

np.savetxt(
    DATA_DIR / "rk4_step_dependence.txt",
    np.column_stack((
        test_steps, step_errors
    )),
    header="step max_error",
    comments=""
)

print("\n" + "=" * 55)
print("УСІ ОБЧИСЛЕННЯ ЗАВЕРШЕНО")
print("=" * 55)

print("Результати збережено в папці data.")
print("Графіки збережено в папці plots.")

print("=" * 55)