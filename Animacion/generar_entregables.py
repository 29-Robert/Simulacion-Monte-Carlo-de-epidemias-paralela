#!/usr/bin/env python3
"""Genera la animacion comparativa a partir de los fotogramas .bin."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
ANIMATION_DIR = ROOT / "Animacion"
ROWS = 1000
COLS = 1000
DAYS = [1] + list(range(5, 366, 5))

# 0: susceptible, 1: infectado, 2: recuperado, 3: fallecido.
COLOR_MAP = ListedColormap(["#e8f4f8", "#e63946", "#457b9d", "#2b2d42"])


def load_frame(prefix: str, day: int) -> np.ndarray:
    path = ANIMATION_DIR / f"{prefix}_day_{day}.bin"
    if not path.is_file():
        raise FileNotFoundError(
            f"No existe {path.name}. Genera primero los fotogramas usando --frames."
        )

    data = np.fromfile(path, dtype=np.uint8)
    expected_size = ROWS * COLS
    if data.size != expected_size:
        raise ValueError(
            f"El fotograma {path.name} tiene {data.size} bytes; "
            f"se esperaban {expected_size}."
        )
    return data.reshape((ROWS, COLS))


def main() -> None:
    fig, (ax_seq, ax_par) = plt.subplots(1, 2, figsize=(11, 5.2))

    seq_initial = load_frame("seq", DAYS[0])
    par_initial = load_frame("par", DAYS[0])

    image_seq = ax_seq.imshow(seq_initial, cmap=COLOR_MAP, vmin=0, vmax=3)
    ax_seq.set_title("Simulacion secuencial")
    ax_seq.axis("off")

    image_par = ax_par.imshow(par_initial, cmap=COLOR_MAP, vmin=0, vmax=3)
    ax_par.set_title("Simulacion paralela (OpenMP)")
    ax_par.axis("off")

    title = fig.suptitle(
        "Simulacion epidemiologica SIRD 2D - Dia 1 | Diferencias: 0 celdas",
        fontsize=12,
        fontweight="bold",
    )

    def update(frame_index: int):
        day = DAYS[frame_index]
        seq_grid = load_frame("seq", day)
        par_grid = load_frame("par", day)
        differences = int(np.count_nonzero(seq_grid != par_grid))

        image_seq.set_data(seq_grid)
        image_par.set_data(par_grid)
        title.set_text(
            f"Simulacion epidemiologica SIRD 2D - Dia {day} "
            f"| Diferencias: {differences} celdas"
        )
        return image_seq, image_par, title

    movie = FuncAnimation(
        fig,
        update,
        frames=len(DAYS),
        interval=120,
        blit=False,
    )

    output = ANIMATION_DIR / "comparacion_sird.gif"
    movie.save(output, writer=PillowWriter(fps=10))
    plt.close(fig)
    print(f"Animacion generada: {output}")


if __name__ == "__main__":
    main()
