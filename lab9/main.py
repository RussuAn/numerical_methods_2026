from pathlib import Path
import numpy as np

from methods import hooke_jeeves, rosenbrock, system_objective
from plots import plot_system, plot_trajectory

STEP = 0.5
Q = 2.0
P = 2.0
EPS1 = 1e-6
EPS2 = 1e-12

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

print("=" * 55)
print("ТЕСТУВАННЯ МЕТОДУ ХУКА-ДЖИВСА")
print("Функція Розенброка")
print("=" * 55)

x0_test = np.array([-1.2, 0.0])

x_test, f_test, iterations_test, trajectory_test, delta_test = (
    hooke_jeeves(
        rosenbrock,
        x0_test,
        STEP, Q, P, EPS1, EPS2
    )
)

print("Початкова точка:", x0_test)
print("Знайдена точка:", x_test)
print("Значення функції:", f_test)
print("Кількість циклів:", iterations_test)
print("Кількість кроків траєкторії:", len(trajectory_test) - 1)
print("Відомий мінімум: (1; 1)")

print("\n" + "=" * 55)
print("РОЗВ'ЯЗУВАННЯ СИСТЕМИ НЕЛІНІЙНИХ РІВНЯНЬ")
print("=" * 55)

x0 = np.array([1.0, 1.0])

x, f_min, iterations, trajectory, delta = hooke_jeeves(
    system_objective,
    x0,
    STEP, Q, P, EPS1, EPS2
)

f1 = x[0]**2 + x[1]**2 - 4
f2 = x[0] - x[1]

print("Початкове наближення:", x0)
print("Знайдений розв'язок:", x)
print("Значення цільової функції:", f_min)
print("Перша нев'язка:", f1)
print("Друга нев'язка:", f2)
print("Кількість циклів:", iterations)
print("Кількість кроків траєкторії:", len(trajectory) - 1)

print("\nПеревірка розв'язку:")
print("x1² + x2² - 4 =", f1)
print("x1 - x2 =", f2)

trajectory_file = DATA_DIR / "trajectory.txt"

np.savetxt(
    trajectory_file,
    trajectory,
    fmt="%.12f",
    header="x1 x2",
    comments=""
)

print("\nТраєкторію записано у файл:", trajectory_file)

plot_system()

plot_trajectory(
    rosenbrock,
    trajectory_test,
    "rosenbrock_trajectory.png",
    "Траєкторія пошуку мінімуму функції Розенброка"
)

plot_trajectory(
    system_objective,
    trajectory,
    "system_trajectory.png",
    "Траєкторія пошуку розв'язку системи"
)

print("\nГрафіки збережено у папці plots.")
print("Обчислення завершено.")