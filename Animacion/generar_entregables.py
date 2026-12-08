"""Genera la animacion comparativa a partir de los fotogramas .bin.

Cada panel (secuencial y paralelo) muestra debajo la cantidad de personas
en cada estado (S, I, R, D), calculada sobre la grilla de cada fotograma.
Debajo de ambos paneles se dibuja la evolucion de S, I, R y D en escala
logaritmica, leida de Resultados/secuencial.csv, con un marcador en el dia
que se esta mostrando.
"""

import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
ANIMATION_DIR = ROOT / "Animacion"
SERIES_CSV = ROOT / "Resultados" / "secuencial.csv"
ROWS = 1000
COLS = 1000
DAYS = [1] + list(range(5, 366, 5))

# 0: susceptible, 1: infectado, 2: recuperado, 3: fallecido.
STATE_COLORS = ["#e8f4f8", "#e63946", "#457b9d", "#2b2d42"]
COLOR_MAP = ListedColormap(STATE_COLORS)

STATE_LABELS = ["Susceptibles", "Infectados", "Recuperados", "Fallecidos"]
# Texto sobre cada "chip" (el susceptible es casi blanco: texto oscuro).
LABEL_TEXT_COLORS = ["#2b2d42", "white", "white", "white"]
# Colores de las curvas (el susceptible lleva un azul mas oscuro que la celda
# para que se vea sobre fondo blanco).
LINE_COLORS = ["#6fb1cc", "#e63946", "#457b9d", "#2b2d42"]
CSV_COLUMNS = ["susceptible", "infected", "recovered", "dead"]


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


def load_series() -> np.ndarray:
    """Lee las series diarias del CSV. Devuelve un arreglo (366, 4) con S, I, R, D."""
    if not SERIES_CSV.is_file():
        raise FileNotFoundError(
            f"No existe {SERIES_CSV.name}. Ejecuta primero la version secuencial."
        )
    with SERIES_CSV.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return np.array(
        [[int(row[column]) for column in CSV_COLUMNS] for row in rows],
        dtype=np.int64,
    )


def count_states(grid: np.ndarray) -> list[int]:
    """Devuelve [S, I, R, D] contando las celdas de la grilla."""
    return np.bincount(grid.ravel(), minlength=4)[:4].tolist()


def format_count(value: int) -> str:
    """Formato con punto como separador de miles: 803859 -> 803.859."""
    return f"{value:,}".replace(",", ".")


def create_count_panel(ax) -> list:
    """Crea bajo el eje una fila de 4 conteos y devuelve los textos de los numeros."""
    number_texts = []
    for i, (label, text_color) in enumerate(zip(STATE_LABELS, LABEL_TEXT_COLORS)):
        x = 0.125 + 0.25 * i
        ax.text(
            x, -0.04, label,
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.5, color=text_color,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=STATE_COLORS[i],
                      edgecolor="#9aa5b1", linewidth=0.6),
        )
        number_texts.append(
            ax.text(
                x, -0.12, "0",
                transform=ax.transAxes, ha="center", va="top",
                fontsize=12, fontweight="bold", color="#1d3557",
            )
        )
    return number_texts


def update_count_panel(number_texts: list, grid: np.ndarray) -> None:
    for text, value in zip(number_texts, count_states(grid)):
        text.set_text(format_count(value))


def main() -> None:
    series = load_series()
    # En escala logaritmica el 0 no existe: esos puntos se omiten de la curva.
    log_series = np.where(series > 0, series, np.nan).astype(float)
    all_days = np.arange(series.shape[0])

    fig = plt.figure(figsize=(11, 9))
    grid_spec = fig.add_gridspec(
        2, 2, height_ratios=[3.2, 1.5], hspace=0.42, wspace=0.08,
        left=0.07, right=0.97, top=0.92, bottom=0.07,
    )
    ax_seq = fig.add_subplot(grid_spec[0, 0])
    ax_par = fig.add_subplot(grid_spec[0, 1])
    ax_chart = fig.add_subplot(grid_spec[1, :])

    seq_initial = load_frame("seq", DAYS[0])
    par_initial = load_frame("par", DAYS[0])

    image_seq = ax_seq.imshow(seq_initial, cmap=COLOR_MAP, vmin=0, vmax=3)
    ax_seq.set_title("Simulacion secuencial")
    ax_seq.axis("off")

    image_par = ax_par.imshow(par_initial, cmap=COLOR_MAP, vmin=0, vmax=3)
    ax_par.set_title("Simulacion paralela (OpenMP)")
    ax_par.axis("off")

    counts_seq = create_count_panel(ax_seq)
    counts_par = create_count_panel(ax_par)
    update_count_panel(counts_seq, seq_initial)
    update_count_panel(counts_par, par_initial)

    # Grafica de evolucion (escala logaritmica).
    lines = []
    dots = []
    for label, color in zip(STATE_LABELS, LINE_COLORS):
        (line,) = ax_chart.plot([], [], color=color, linewidth=2, label=label)
        (dot,) = ax_chart.plot([], [], "o", color=color, markersize=5)
        lines.append(line)
        dots.append(dot)
    cursor = ax_chart.axvline(0, color="gray", linestyle="--", linewidth=1)

    ax_chart.set_yscale("log")
    ax_chart.set_xlim(0, series.shape[0] - 1)
    ax_chart.set_ylim(1, 1.5e6)
    ax_chart.set_xlabel("Dia de simulacion")
    ax_chart.set_ylabel("Individuos (escala logaritmica)")
    ax_chart.grid(True, which="major", linestyle=":", alpha=0.6)
    ax_chart.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4,
                    frameon=False)

    def update_chart(day: int) -> None:
        for column, (line, dot) in enumerate(zip(lines, dots)):
            line.set_data(all_days[: day + 1], log_series[: day + 1, column])
            value = log_series[day, column]
            dot.set_data([day] if not np.isnan(value) else [],
                         [value] if not np.isnan(value) else [])
        cursor.set_xdata([day, day])

    update_chart(DAYS[0])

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
        update_count_panel(counts_seq, seq_grid)
        update_count_panel(counts_par, par_grid)
        update_chart(day)
        title.set_text(
            f"Simulacion epidemiologica SIRD 2D - Dia {day} "
            f"| Diferencias: {differences} celdas"
        )
        return (image_seq, image_par, title, *counts_seq, *counts_par,
                *lines, *dots, cursor)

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