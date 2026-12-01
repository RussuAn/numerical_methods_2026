from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

PLOTS_DIR = Path(__file__).resolve().parent / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

def plot_solution(x, y, exact_solution, title, filename):

    x_exact = np.linspace(x[0], x[-1], 400)

    plt.figure(figsize=(8, 5))

    plt.plot(
        x_exact,
        exact_solution(x_exact),
        label="Точний розв'язок"
    )

    plt.plot(
        x, y, "o--",
        label="Чисельний розв'язок"
    )

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(PLOTS_DIR / filename, dpi=200)
    plt.close()

def plot_errors(x, error_exact, error_estimate, title, filename):

    plt.figure(figsize=(8, 5))

    plt.semilogy(
        x,
        np.maximum(np.abs(error_exact), 1e-18),
        label="Похибка за точним розв'язком"
    )

    if len(error_estimate) == len(x) - 1:
        x_estimate = x[1:]
    else:
        x_estimate = x

    plt.semilogy(
        x_estimate,
        np.maximum(np.abs(error_estimate), 1e-18),
        "o--",
        label="Оцінка похибки"
    )

    plt.xlabel("x")
    plt.ylabel("Похибка")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(PLOTS_DIR / filename, dpi=200)
    plt.close()

def plot_steps(x, steps, title, filename):

    plt.figure(figsize=(8, 5))

    plt.step(
        x[1:],
        steps,
        where="post",
        label="Величина кроку"
    )

    plt.xlabel("x")
    plt.ylabel("Крок h")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(PLOTS_DIR / filename, dpi=200)
    plt.close()

def plot_step_error(steps, errors, title, filename):

    plt.figure(figsize=(8, 5))

    plt.loglog(steps, errors, "o-")

    plt.xlabel("Крок h")
    plt.ylabel("Максимальна похибка")
    plt.title(title)
    plt.grid(True, which="both")
    plt.tight_layout()

    plt.savefig(PLOTS_DIR / filename, dpi=200)
    plt.close()
