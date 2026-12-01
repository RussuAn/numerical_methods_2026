from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

PLOTS_DIR = Path(__file__).resolve().parent / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

def plot_system():
    x1 = np.linspace(-2.5, 2.5, 400)
    x2 = np.linspace(-2.5, 2.5, 400)

    X1, X2 = np.meshgrid(x1, x2)

    F1 = X1**2 + X2**2 - 4
    F2 = X1 - X2

    plt.figure(figsize=(7, 6))

    plt.contour(X1, X2, F1, levels=[0], colors="blue")
    plt.contour(X1, X2, F2, levels=[0], colors="red")

    plt.scatter([1], [1], color="green", label="Початкове наближення")
    plt.scatter(
        [np.sqrt(2), -np.sqrt(2)],
        [np.sqrt(2), -np.sqrt(2)],
        color="black",
        label="Розв'язки системи"
    )

    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title("Графіки системи нелінійних рівнянь")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "system.png", dpi=200)
    plt.close()

def plot_trajectory(func, trajectory, name, title):
    trajectory = np.asarray(trajectory)

    x1_min = trajectory[:, 0].min() - 0.5
    x1_max = trajectory[:, 0].max() + 0.5
    x2_min = trajectory[:, 1].min() - 0.5
    x2_max = trajectory[:, 1].max() + 0.5

    x1 = np.linspace(x1_min, x1_max, 300)
    x2 = np.linspace(x2_min, x2_max, 300)

    X1, X2 = np.meshgrid(x1, x2)

    Z = np.zeros_like(X1)

    for i in range(X1.shape[0]):
        for j in range(X1.shape[1]):
            Z[i, j] = func(np.array([X1[i, j], X2[i, j]]))

    plt.figure(figsize=(8, 6))

    plt.contour(
        X1, X2, Z,
        levels=np.logspace(-4, 3, 20)
    )

    plt.plot(
        trajectory[:, 0],
        trajectory[:, 1],
        "o-",
        color="red",
        label="Траєкторія спуску"
    )

    plt.scatter(
        trajectory[0, 0],
        trajectory[0, 1],
        color="green",
        label="Початкова точка"
    )

    plt.scatter(
        trajectory[-1, 0],
        trajectory[-1, 1],
        color="black",
        label="Знайдений мінімум"
    )

    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / name, dpi=200)
    plt.close()