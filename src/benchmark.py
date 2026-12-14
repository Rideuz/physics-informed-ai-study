"""Run a controlled Burgers benchmark with three neural models and finite differences."""

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.io import loadmat
import torch
from torch import nn


NU = 0.01 / np.pi
SEEDS = (17, 23, 31)
MODELS = ("MLP", "Soft PINN", "Hard PINN")
COLORS = ("#a34a29", "#386db5", "#008475", "#5a5571")


class Solution(nn.Module):
    def __init__(self, hard):
        super().__init__()
        self.hard = hard
        self.network = nn.Sequential(
            nn.Linear(2, 40), nn.Tanh(), nn.Linear(40, 40), nn.Tanh(),
            nn.Linear(40, 40), nn.Tanh(), nn.Linear(40, 1),
        )
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, points):
        x, t = points.split(1, dim=1)
        value = self.network(torch.cat((x, 2 * t - 1), dim=1))
        if self.hard:
            return -(1 - t) * torch.sin(torch.pi * x) + t * (1 - x.square()) * value
        return value


def residual(model, points):
    points = points.detach().requires_grad_(True)
    u = model(points)
    first, = torch.autograd.grad(u.sum(), points, create_graph=True)
    ux, ut = first.split(1, dim=1)
    uxx, = torch.autograd.grad(ux.sum(), points, create_graph=True)
    return ut + u * ux - NU * uxx[:, :1]


def make_split(x, t, seed):
    rng = np.random.default_rng(seed)
    shape = (t.size, x.size)
    boundary = (np.arange(x.size),)
    known = np.zeros(shape, dtype=bool)
    known[0, boundary[0][::4]] = True
    known[0, -1] = True
    known[::4, [0, -1]] = True
    known[-1, [0, -1]] = True
    interior = np.zeros(shape, dtype=bool)
    interior[(t > 0) & (t <= .20), 1:-1] = True
    indices = rng.choice(np.flatnonzero(interior), size=160, replace=False)
    observed = np.zeros(shape, dtype=bool)
    observed.flat[indices] = True
    late = (t[:, None] >= .60) & np.broadcast_to((np.abs(x) < 1)[None, :], shape)
    return known, observed, late


def fit(method, seed, train_points, targets, known, observations, steps):
    torch.manual_seed(seed)
    model = Solution(hard=method == "Hard PINN")
    rng = torch.Generator().manual_seed(seed + 1000)
    adam = torch.optim.Adam(model.parameters(), lr=0.002)
    start = time.perf_counter()
    for _ in range(steps):
        adam.zero_grad()
        prediction = model(train_points)
        errors = (prediction - targets).square().squeeze(1)
        loss = errors[observations].mean()
        if method != "Hard PINN":
            loss = loss + errors[known].mean()
        if method != "MLP":
            points = torch.rand((384, 2), generator=rng)
            points[:, 0] = 2 * points[:, 0] - 1
            loss = loss + residual(model, points).square().mean()
        loss.backward()
        adam.step()
    return model, time.perf_counter() - start


def finite_difference(x, t, refinement):
    """Conservative spatial flux with centered differences and adaptive RK45."""
    grid = np.linspace(x[0], x[-1], (len(x) - 1) * refinement + 1)
    dx = grid[1] - grid[0]

    def rhs(_, inner):
        u = np.pad(inner, 1)
        flux = 0.5 * u**2
        return (-(flux[2:] - flux[:-2]) / (2 * dx)
                + NU * (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2)

    start = time.perf_counter()
    solution = solve_ivp(rhs, (t[0], t[-1]), -np.sin(np.pi * grid[1:-1]),
                         t_eval=t, rtol=1e-7, atol=1e-9)
    if not solution.success:
        raise RuntimeError(solution.message)
    values = np.pad(solution.y.T, ((0, 0), (1, 1)))[:, ::refinement]
    return values, time.perf_counter() - start


def evaluate(name, seed, predicted, reference, late, x, t, seconds):
    error = predicted - reference
    dx = x[1] - x[0]
    dt = t[1] - t[0]
    # Identical finite-difference diagnostic, including for neural models.
    flux = .5 * predicted**2
    r = ((predicted[2:, 1:-1] - predicted[:-2, 1:-1]) / (2 * dt)
         + (flux[1:-1, 2:] - flux[1:-1, :-2]) / (2 * dx)
         - NU * (predicted[1:-1, 2:] - 2 * predicted[1:-1, 1:-1]
                 + predicted[1:-1, :-2]) / dx**2)
    late_r = r[late[1:-1, 1:-1]]
    return {
        "method": name, "seed": seed, "late_relative_l2_pct":
            100 * np.linalg.norm(error[late]) / np.linalg.norm(reference[late]),
        "late_rmse": np.sqrt(np.mean(error[late]**2)),
        "late_pde_rmse_fd": np.sqrt(np.mean(late_r**2)),
        "boundary_max_abs": np.max(np.abs(predicted[:, [0, -1]])),
        "initial_rmse": np.sqrt(np.mean(error[0]**2)),
        "fit_or_solve_s": seconds,
    }


def write_figures(folder, x, t, truth, maps, rows, last_observations):
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    extent = (x[0], x[-1], t[0], t[-1])
    fig, ax = plt.subplots(figsize=(7.8, 4.1), layout="constrained")
    im = ax.imshow(truth, extent=extent, origin="lower", cmap="RdBu_r", vmin=-1,
                   vmax=1, aspect="auto")
    ti, xi = np.where(last_observations)
    ax.scatter(x[xi], t[ti], s=5, color="#101c32", alpha=.75, label="160 обучающих меток")
    ax.axhline(.6, color="#101c32", linestyle="--", label="Начало теста")
    ax.set(xlabel="Координата x", ylabel="Время t")
    ax.legend(loc="upper left", framealpha=.95)
    fig.colorbar(im, ax=ax, label="Скорость u")
    fig.savefig(folder / "burgers-dataset.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 4.1), layout="constrained")
    frame = int(np.argmin(abs(t - .8)))
    for ix, (name, values) in enumerate(maps.items()):
        ax.plot(x, values[frame], label=name, lw=1.6, color=COLORS[ix])
    ax.plot(x, truth[frame], color="#15243b", lw=1.6, ls="--", label="Эталон Kaggle")
    ax.set(xlabel="Координата x", ylabel="Скорость u", title=f"Срез поля при t = {t[frame]:.2f}")
    ax.grid(alpha=.19)
    ax.legend(ncol=2, fontsize=9)
    fig.savefig(folder / "burgers-profile.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 3.6), layout="constrained")
    for ix, name in enumerate(maps):
        values = [r["late_relative_l2_pct"] for r in rows if r["method"] == name]
        ax.barh(ix, np.mean(values), color=COLORS[ix], height=.56)
        ax.scatter(values, np.full(len(values), ix), color="#17273c", s=15, zorder=3)
    ax.set_yticks(np.arange(len(maps)), list(maps))
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Относительная ошибка L2, % (логарифмическая шкала)")
    ax.grid(axis="x", alpha=.2)
    fig.savefig(folder / "burgers-errors.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/burgers_shock.mat"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("docs/figures"))
    parser.add_argument("--steps", type=int, default=3500)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    a = loadmat(args.data)
    x, t = a["x"].ravel(), a["t"].ravel()
    reference = a["usol"].real.T
    if (reference.shape != (100, 256) or len(x) != 256 or len(t) != 100
            or not np.allclose(x, np.linspace(-1, 1, 256))
            or not np.allclose(t, np.arange(100) / 100)
            or not np.isfinite(reference).all()):
        raise ValueError("Expected the 256 x 100 Burgers benchmark on its original grid")
    points = np.stack(np.meshgrid(x, t), axis=-1)
    tensor = torch.tensor(points.reshape(-1, 2), dtype=torch.float32)
    maps, rows = {}, []
    for seed in SEEDS:
        known, observations, late = make_split(x, t, seed)
        train = (known | observations).ravel()
        targets = torch.tensor(reference.ravel()[train, None], dtype=torch.float32)
        assert not np.any(late & (known | observations))
        for method in MODELS:
            model, seconds = fit(method, seed, tensor[train], targets,
                                 known.ravel()[train], observations.ravel()[train], args.steps)
            with torch.no_grad():
                predicted = model(tensor).numpy().reshape(reference.shape)
            rows.append(evaluate(method, seed, predicted, reference, late, x, t, seconds))
            print(rows[-1], flush=True)
            if seed == SEEDS[0]:
                maps[method] = predicted
    for refinement in (2, 1, 4):
        predicted, seconds = finite_difference(x, t, refinement)
        name = f"FD {255 * refinement + 1}"
        rows.append(evaluate(name, "", predicted, reference, late, x, t, seconds))
        print(rows[-1], flush=True)
        if refinement == 2:
            maps[name] = predicted
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "metrics.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    info = {"data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
            "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
            "python": platform.python_version(), "cpu": os.getenv("PROCESSOR_IDENTIFIER", platform.machine()),
            "threads": 1, "steps": args.steps, "seeds": SEEDS, "pde_points_per_step": 384,
            "boundary_initial_points": int(known.sum()), "early_observations": int(observations.sum()),
            "late_points": int(late.sum()), "late_residual_points": int(late[1:-1, 1:-1].sum())}
    (args.output / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    _, first_observations, _ = make_split(x, t, SEEDS[0])
    write_figures(args.figures, x, t, reference, maps, rows, first_observations)


if __name__ == "__main__":
    main()
