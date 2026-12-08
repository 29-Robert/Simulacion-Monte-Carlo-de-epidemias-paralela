#!/usr/bin/env python3
"""Ejecuta y registra pruebas repetidas de strong scaling para el modelo SIRD."""

from __future__ import annotations

import argparse
import csv
import os
import platform
import re
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "Resultados"
SEQUENTIAL_EXE = ROOT / "Secuencial" / "simulacion.exe"
PARALLEL_EXE = ROOT / "Paralelo" / "simulacion_par.exe"
TIME_PATTERN = re.compile(
    r"Tiempo de simulacion:\s*([0-9]+(?:[.,][0-9]+)?)\s*ms",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mide las versiones secuencial y OpenMP y genera tiempos.csv y speedup.png."
    )
    parser.add_argument("--repeats", type=int, default=5,
                        help="Ejecuciones medidas por configuracion (default: 5).")
    parser.add_argument("--warmups", type=int, default=1,
                        help="Ejecuciones de calentamiento no contabilizadas (default: 1).")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8],
                        help="Hilos OpenMP que se probaran (default: 1 2 4 8).")
    return parser.parse_args()


def run_and_measure(command: list[str], label: str, env: dict[str, str]) -> float:
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            f"La ejecucion {label} termino con codigo {completed.returncode}.\n"
            f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )

    match = TIME_PATTERN.search(completed.stdout)
    if not match:
        raise RuntimeError(
            f"No se encontro el tiempo de ejecucion en la salida de {label}.\n"
            f"Salida recibida:\n{completed.stdout}"
        )

    return float(match.group(1).replace(",", "."))


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def generate_speedup_chart(rows: list[dict[str, float | int]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Falta Matplotlib. Instalala con: python -m pip install matplotlib"
        ) from exc

    thread_counts = [int(row["threads"]) for row in rows]
    speedups = [float(row["strong_scaling_speedup"]) for row in rows]

    plt.figure(figsize=(8, 5))
    plt.plot(thread_counts, thread_counts, "--", color="gray", label="Escalado ideal")
    plt.plot(
        thread_counts,
        speedups,
        "o-",
        color="#1d3557",
        linewidth=2.2,
        markersize=7,
        label="Speed-up medido (OpenMP)",
    )

    for threads, speedup in zip(thread_counts, speedups):
        plt.annotate(
            f"{speedup:.2f}x",
            (threads, speedup),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9,
        )

    plt.title("Strong scaling: simulacion SIRD 2D (1000 x 1000, 365 dias)")
    plt.xlabel("Hilos OpenMP")
    plt.ylabel("Speed-up (T_paralelo,1 / T_paralelo,p)")
    plt.xticks(thread_counts)
    plt.ylim(bottom=0)
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "speedup.png", dpi=300)
    plt.close()


def main() -> int:
    args = parse_args()

    if args.repeats < 1 or args.warmups < 0:
        print("Error: --repeats debe ser >= 1 y --warmups debe ser >= 0.", file=sys.stderr)
        return 2
    if not args.threads or any(value < 1 for value in args.threads):
        print("Error: todos los valores de --threads deben ser positivos.", file=sys.stderr)
        return 2
    if len(set(args.threads)) != len(args.threads):
        print("Error: no repitas cantidades de hilos en --threads.", file=sys.stderr)
        return 2
    if 1 not in args.threads:
        print("Error: incluye --threads 1 para usarlo como referencia de strong scaling.", file=sys.stderr)
        return 2

    missing = [path for path in (SEQUENTIAL_EXE, PARALLEL_EXE) if not path.is_file()]
    if missing:
        print("No se encontraron los ejecutables:", file=sys.stderr)
        for path in missing:
            print(f"  - {path}", file=sys.stderr)
        print("Compila primero ambas versiones siguiendo el README.md.", file=sys.stderr)
        return 2

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OMP_DYNAMIC"] = "FALSE"

    print("Benchmark SIRD: 1000 x 1000 celdas, 365 dias")
    print(f"Repeticiones medidas: {args.repeats}; calentamientos: {args.warmups}")
    print(f"Hilos OpenMP: {', '.join(map(str, args.threads))}")
    logical_cpus = os.cpu_count() or 1
    if max(args.threads) > logical_cpus:
        print(
            f"AVISO: solicitas {max(args.threads)} hilos, pero el sistema informa "
            f"{logical_cpus} procesadores logicos. La ejecucion puede sobresuscribirse."
        )

    sequential_command = [str(SEQUENTIAL_EXE)]
    parallel_command = lambda count: [str(PARALLEL_EXE), str(count)]

    # Calentamiento: estas ejecuciones no se incluyen en las estadisticas.
    for warmup in range(args.warmups):
        print(f"Calentamiento secuencial {warmup + 1}/{args.warmups}...")
        run_and_measure(sequential_command, "secuencial (calentamiento)", env)

    for count in args.threads:
        for warmup in range(args.warmups):
            print(f"Calentamiento OpenMP {count} hilos {warmup + 1}/{args.warmups}...")
            run_and_measure(parallel_command(count), f"OpenMP {count} (calentamiento)", env)

    raw_rows: list[list[object]] = []
    sequential_times: list[float] = []
    parallel_times: dict[int, list[float]] = {count: [] for count in args.threads}

    for repeat in range(1, args.repeats + 1):
        elapsed = run_and_measure(sequential_command, f"secuencial repeticion {repeat}", env)
        sequential_times.append(elapsed)
        raw_rows.append(["secuencial", 1, repeat, f"{elapsed:.6f}"])
        print(f"Secuencial {repeat}/{args.repeats}: {elapsed:.3f} ms")

        # Alternar el orden de los hilos entre repeticiones reduce el sesgo
        # por calentamiento o carga creciente durante una misma tanda.
        thread_order = args.threads if repeat % 2 else list(reversed(args.threads))
        for count in thread_order:
            elapsed = run_and_measure(
                parallel_command(count),
                f"OpenMP {count} hilos repeticion {repeat}",
                env,
            )
            parallel_times[count].append(elapsed)
            raw_rows.append(["OpenMP", count, repeat, f"{elapsed:.6f}"])
            print(f"OpenMP {count} hilos {repeat}/{args.repeats}: {elapsed:.3f} ms")

    serial_median = statistics.median(sequential_times)
    parallel_medians = {
        count: statistics.median(values) for count, values in parallel_times.items()
    }

    # Validar las series diarias y comparar los CSV byte por byte.
    serial_csv = RESULTS_DIR / "secuencial.csv"
    if not serial_csv.is_file():
        raise RuntimeError("No se genero Resultados/secuencial.csv.")
    serial_bytes = serial_csv.read_bytes()

    def validate_daily_csv(path: Path) -> bool:
        if not path.is_file():
            return False
        with path.open("r", newline="", encoding="utf-8") as csv_file:
            daily_rows = list(csv.DictReader(csv_file))
        if len(daily_rows) != 366:
            return False
        try:
            for expected_day, row in enumerate(daily_rows):
                if int(row["day"]) != expected_day:
                    return False
                total = sum(int(row[key]) for key in
                            ("susceptible", "infected", "recovered", "dead"))
                if total != 1_000_000:
                    return False
        except (KeyError, TypeError, ValueError):
            return False
        return True

    serial_history_valid = validate_daily_csv(serial_csv)
    matches: dict[int, bool] = {}
    for count in args.threads:
        parallel_csv = RESULTS_DIR / f"paralelo_{count}cores.csv"
        matches[count] = (
            serial_history_valid
            and validate_daily_csv(parallel_csv)
            and parallel_csv.read_bytes() == serial_bytes
        )

    baseline_parallel = parallel_medians.get(1)
    if baseline_parallel is None:
        raise RuntimeError(
            "Para calcular strong scaling se requiere incluir el caso de 1 hilo. "
            "Ejecuta con --threads 1 2 4 8."
        )

    summary_rows: list[dict[str, float | int]] = []
    csv_rows: list[list[object]] = []
    for count in args.threads:
        values = parallel_times[count]
        parallel_median = parallel_medians[count]
        speedup_vs_serial = serial_median / parallel_median
        strong_speedup = baseline_parallel / parallel_median
        efficiency = (strong_speedup / count) * 100.0
        result_match = matches[count]

        summary_rows.append({
            "threads": count,
            "serial_median_ms": serial_median,
            "parallel_median_ms": parallel_median,
            "speedup_vs_serial": speedup_vs_serial,
            "strong_scaling_speedup": strong_speedup,
            "efficiency_pct": efficiency,
        })
        csv_rows.append([
            count,
            f"{serial_median:.3f}",
            f"{parallel_median:.3f}",
            f"{speedup_vs_serial:.3f}",
            f"{strong_speedup:.3f}",
            f"{efficiency:.2f}",
            f"{min(values):.3f}",
            f"{max(values):.3f}",
            args.repeats,
            "SI" if result_match else "NO",
        ])

    write_csv(
        RESULTS_DIR / "tiempos_raw.csv",
        ["version", "hilos", "repeticion", "tiempo_ms"],
        raw_rows,
    )
    write_csv(
        RESULTS_DIR / "tiempos.csv",
        [
            "hilos",
            "tiempo_secuencial_mediana_ms",
            "tiempo_paralelo_mediana_ms",
            "speedup_vs_secuencial",
            "speedup_strong_scaling",
            "eficiencia_pct",
            "min_paralelo_ms",
            "max_paralelo_ms",
            "repeticiones",
            "resultados_identicos",
        ],
        csv_rows,
    )
    generate_speedup_chart(summary_rows)

    print("\nResumen (medianas):")
    print("Hilos | Secuencial ms | Paralelo ms | Speed-up strong | Eficiencia | CSV iguales")
    for row in csv_rows:
        print(
            f"{str(row[0]):>5} | {str(row[1]):>13} | {str(row[2]):>11} | "
            f"{str(row[4]):>15} | {str(row[5]):>10}% | {row[9]}"
        )

    info_path = RESULTS_DIR / "benchmark_info.txt"
    info_path.write_text(
        "Fecha de medicion: " + datetime.now().astimezone().isoformat(timespec="seconds") + "\n"
        + "Sistema: " + platform.platform() + "\n"
        + "Procesador: " + (platform.processor() or "No disponible") + "\n"
        + "Procesadores logicos detectados: " + str(os.cpu_count() or "No disponible") + "\n"
        + "Python: " + sys.version.split()[0] + "\n"
        + "Repeticiones medidas por configuracion: " + str(args.repeats) + "\n"
        + "Calentamientos por configuracion: " + str(args.warmups) + "\n",
        encoding="utf-8",
    )

    print("\nArchivos generados:")
    print("  Resultados/tiempos.csv")
    print("  Resultados/tiempos_raw.csv")
    print("  Resultados/benchmark_info.txt")
    print("  Resultados/speedup.png")

    if not all(matches.values()):
        print(
            "\nERROR: al menos un CSV paralelo no coincide exactamente con el secuencial. "
            "No uses estos resultados en el informe hasta corregir la diferencia.",
            file=sys.stderr,
        )
        return 1

    print("\nValidacion: todos los CSV paralelos coinciden exactamente con el secuencial.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1)
