#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

enum class State : std::uint8_t {
    Susceptible = 0,
    Infected = 1,
    Recovered = 2,
    Dead = 3
};

struct Config {
    int rows;
    int cols;
    int days;
    double beta;
    double gamma;
    double delta;
    std::uint64_t seed;
    std::size_t initialInfected;
};

struct DailyStats {
    int day = 0;
    std::size_t susceptible = 0;
    std::size_t infected = 0;
    std::size_t recovered = 0;
    std::size_t dead = 0;
    std::size_t newInfections = 0;
    std::size_t cumulativeInfected = 0;
    double rEffProxy = 0.0;
};

std::uint64_t mix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

double random01(
    std::uint64_t seed,
    int day,
    std::size_t cell,
    std::uint64_t event
) {
    std::uint64_t value =
        mix64(seed ^ mix64(static_cast<std::uint64_t>(day) + 1));
    value = mix64(
        value ^ mix64(static_cast<std::uint64_t>(cell) + 0x123456789ABCDEF0ULL)
    );
    value = mix64(value ^ mix64(event + 0x0FEDCBA987654321ULL));
    return static_cast<double>(value >> 11) * (1.0 / 9007199254740992.0);
}

std::vector<State> createInitialGrid(const Config& config) {
    const std::size_t total =
        static_cast<std::size_t>(config.rows) * config.cols;

    if (config.rows <= 0 || config.cols <= 0 || config.initialInfected > total) {
        throw std::invalid_argument("Configuracion inicial de grilla no valida.");
    }

    std::vector<State> grid(total, State::Susceptible);
    std::vector<std::size_t> positions(total);
    std::iota(positions.begin(), positions.end(), 0);
    std::mt19937_64 generator(config.seed);

    for (std::size_t i = 0; i < config.initialInfected; ++i) {
        std::uniform_int_distribution<std::size_t> distribution(i, total - 1);
        const std::size_t selected = distribution(generator);
        std::swap(positions[i], positions[selected]);
        grid[positions[i]] = State::Infected;
    }

    return grid;
}

// Actualizacion paralela por bloques 2D: cada bloque construye su halo local.
// Las reducciones combinan las estadisticas de todos los bloques.
DailyStats updateAndCountParallel(
    const std::vector<State>& current,
    std::vector<State>& next,
    const Config& config,
    int day,
    std::size_t prevInfected,
    std::size_t prevCumulative
) {
    std::array<double, 9> infectionProbability{};
    for (int k = 0; k <= 8; ++k) {
        infectionProbability[k] = 1.0 - std::pow(1.0 - config.beta, k);
    }

    constexpr int BLOCK_SIZE = 64;
    const int numBlocksR = (config.rows + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int numBlocksC = (config.cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int totalBlocks = numBlocksR * numBlocksC;

    std::size_t totalNewInfections = 0;
    std::size_t totalS = 0;
    std::size_t totalI = 0;
    std::size_t totalR = 0;
    std::size_t totalD = 0;

    #pragma omp parallel for schedule(static) \
        reduction(+:totalNewInfections, totalS, totalI, totalR, totalD)
    for (int block = 0; block < totalBlocks; ++block) {
        const int blockRow = block / numBlocksC;
        const int blockCol = block % numBlocksC;

        const int rowStart = blockRow * BLOCK_SIZE;
        const int rowEnd = std::min(rowStart + BLOCK_SIZE, config.rows);
        const int colStart = blockCol * BLOCK_SIZE;
        const int colEnd = std::min(colStart + BLOCK_SIZE, config.cols);

        const int localRows = rowEnd - rowStart;
        const int localCols = colEnd - colStart;
        const int haloStride = localCols + 2;

        // Interior + una capa de ghost cells por cada lado.
        std::vector<State> localTile(
            static_cast<std::size_t>(localRows + 2) * haloStride,
            State::Susceptible
        );

        // Copiar el interior y los vecinos desde la grilla del dia anterior.
        for (int localRow = 0; localRow < localRows + 2; ++localRow) {
            const int globalRow = rowStart + localRow - 1;
            if (globalRow < 0 || globalRow >= config.rows) {
                continue;
            }

            for (int localCol = 0; localCol < localCols + 2; ++localCol) {
                const int globalCol = colStart + localCol - 1;
                if (globalCol < 0 || globalCol >= config.cols) {
                    continue;
                }

                localTile[static_cast<std::size_t>(localRow) * haloStride + localCol] =
                    current[static_cast<std::size_t>(globalRow) * config.cols + globalCol];
            }
        }

        // Actualizar solo el interior del bloque leyendo el halo local.
        for (int localRow = 1; localRow <= localRows; ++localRow) {
            const int globalRow = rowStart + localRow - 1;

            for (int localCol = 1; localCol <= localCols; ++localCol) {
                const int globalCol = colStart + localCol - 1;
                const std::size_t globalIndex =
                    static_cast<std::size_t>(globalRow) * config.cols + globalCol;

                const State state =
                    localTile[static_cast<std::size_t>(localRow) * haloStride + localCol];
                State nextState = state;

                if (state == State::Susceptible) {
                    int infectedNeighbors = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        for (int dc = -1; dc <= 1; ++dc) {
                            if (dr == 0 && dc == 0) {
                                continue;
                            }

                            const State neighbor = localTile[
                                static_cast<std::size_t>(localRow + dr) * haloStride +
                                (localCol + dc)
                            ];
                            if (neighbor == State::Infected) {
                                ++infectedNeighbors;
                            }
                        }
                    }

                    if (random01(config.seed, day, globalIndex, 0) <
                        infectionProbability[infectedNeighbors]) {
                        nextState = State::Infected;
                        ++totalNewInfections;
                    }
                } else if (state == State::Infected) {
                    if (random01(config.seed, day, globalIndex, 1) < config.delta) {
                        nextState = State::Dead;
                    } else if (random01(config.seed, day, globalIndex, 2) < config.gamma) {
                        nextState = State::Recovered;
                    }
                }

                next[globalIndex] = nextState;

                switch (nextState) {
                    case State::Susceptible: ++totalS; break;
                    case State::Infected:    ++totalI; break;
                    case State::Recovered:   ++totalR; break;
                    case State::Dead:        ++totalD; break;
                }
            }
        }
    }

    const double removalProbability =
        config.delta + (1.0 - config.delta) * config.gamma;

    DailyStats stats{};
    stats.day = day + 1;
    stats.susceptible = totalS;
    stats.infected = totalI;
    stats.recovered = totalR;
    stats.dead = totalD;
    stats.newInfections = totalNewInfections;
    stats.cumulativeInfected = prevCumulative + totalNewInfections;
    stats.rEffProxy = (prevInfected > 0 && removalProbability > 0.0)
        ? (static_cast<double>(totalNewInfections) / prevInfected) / removalProbability
        : 0.0;

    return stats;
}

void writeCsv(const std::string& filename, const std::vector<DailyStats>& history) {
    std::ofstream file(filename);
    if (!file) {
        throw std::runtime_error("No se pudo crear el archivo " + filename);
    }

    file << "day,susceptible,infected,recovered,dead,new_infections,cumulative_infected,r_eff_proxy\n";
    for (const DailyStats& s : history) {
        file << s.day << ','
             << s.susceptible << ','
             << s.infected << ','
             << s.recovered << ','
             << s.dead << ','
             << s.newInfections << ','
             << s.cumulativeInfected << ','
             << std::fixed << std::setprecision(6) << s.rEffProxy << '\n';
    }
}

void saveFrame(const std::vector<State>& grid, const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("No se pudo crear el fotograma " + path);
    }
    out.write(reinterpret_cast<const char*>(grid.data()),
              static_cast<std::streamsize>(grid.size()));
}

double calculateEarlyReproductionProxy(const std::vector<DailyStats>& history, int days) {
    double sum = 0.0;
    int count = 0;
    for (int day = 1; day <= std::min(days, 5); ++day) {
        if (history[static_cast<std::size_t>(day)].rEffProxy > 0.0) {
            sum += history[static_cast<std::size_t>(day)].rEffProxy;
            ++count;
        }
    }
    return count > 0 ? sum / count : 0.0;
}

int main(int argc, char* argv[]) {
    try {
        int numThreads = 4;
        bool saveFrames = false;

        if (argc > 1) {
            numThreads = std::stoi(argv[1]);
        }
        if (numThreads < 1 || numThreads > 256) {
            throw std::invalid_argument("La cantidad de hilos debe estar entre 1 y 256.");
        }
        for (int i = 2; i < argc; ++i) {
            if (std::string(argv[i]) == "--frames") {
                saveFrames = true;
            } else {
                throw std::invalid_argument("Argumento no reconocido: " + std::string(argv[i]));
            }
        }

        omp_set_dynamic(0);
        omp_set_num_threads(numThreads);

        const Config config{
            1000,
            1000,
            365,
            0.25,
            0.10,
            0.01,
            2026,
            50
        };

        std::vector<State> current = createInitialGrid(config);
        std::vector<State> next(current.size(), State::Susceptible);

        const std::size_t totalPopulation = current.size();
        std::vector<DailyStats> history;
        history.reserve(static_cast<std::size_t>(config.days) + 1);
        history.push_back(DailyStats{
            0,
            totalPopulation - config.initialInfected,
            config.initialInfected,
            0, 0, 0,
            config.initialInfected,
            0.0
        });

        const auto start = std::chrono::steady_clock::now();

        for (int day = 1; day <= config.days; ++day) {
            const DailyStats& previous = history.back();
            DailyStats today = updateAndCountParallel(
                current,
                next,
                config,
                day - 1,
                previous.infected,
                previous.cumulativeInfected
            );

            current.swap(next);
            history.push_back(today);

            if (saveFrames && (day % 5 == 0 || day == 1)) {
                saveFrame(current, "Animacion/par_day_" + std::to_string(day) + ".bin");
            }
        }

        const auto end = std::chrono::steady_clock::now();
        const double elapsedMs =
            std::chrono::duration<double, std::milli>(end - start).count();

        const double removalProbability =
            config.delta + (1.0 - config.delta) * config.gamma;
        // Probabilidad de que un vecino susceptible se infecte antes
        // de que el caso indice salga del estado infeccioso.
        const double neighborTransmissionProbability =
            config.beta / (removalProbability + config.beta
                           - removalProbability * config.beta);
        // Aproximacion de R0 para una celda interior con ocho vecinos
        // susceptibles, sin competencia entre fuentes de contagio.
        const double r0TheoreticalApprox =
            8.0 * neighborTransmissionProbability;
        const double earlyReproductionProxy =
            calculateEarlyReproductionProxy(history, config.days);

        writeCsv(
            "Resultados/paralelo_" + std::to_string(numThreads) + "cores.csv",
            history
        );

        const DailyStats& finalStats = history.back();
        std::cout << "Hilos OpenMP: " << numThreads << '\n';
        std::cout << "Dia final - S: " << finalStats.susceptible
                  << ", I: " << finalStats.infected
                  << ", R: " << finalStats.recovered
                  << ", D: " << finalStats.dead << '\n';
        std::cout << "Infectados acumulados: " << finalStats.cumulativeInfected << '\n';
        std::cout << std::fixed << std::setprecision(4)
                  << "R0 teorico aproximado: " << r0TheoreticalApprox
                  << " | Proxy reproductivo medio (dias 1-5): "
                  << earlyReproductionProxy << '\n';
        std::cout << std::setprecision(3)
                  << "Tiempo de simulacion: " << elapsedMs << " ms\n";

    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
