#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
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

// Actualiza un dia y cuenta las estadisticas en el mismo recorrido.
// Esto hace comparable el trabajo medido con la version OpenMP.
DailyStats updateOneDay(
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

    DailyStats stats{};
    stats.day = day + 1;

    for (int row = 0; row < config.rows; ++row) {
        for (int col = 0; col < config.cols; ++col) {
            const std::size_t index =
                static_cast<std::size_t>(row) * config.cols + col;
            const State state = current[index];
            State nextState = state;

            if (state == State::Susceptible) {
                int infectedNeighbors = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) {
                            continue;
                        }

                        const int neighborRow = row + dr;
                        const int neighborCol = col + dc;

                        // Los vecinos fuera de la grilla se ignoran.
                        if (neighborRow < 0 || neighborRow >= config.rows ||
                            neighborCol < 0 || neighborCol >= config.cols) {
                            continue;
                        }

                        const std::size_t neighborIndex =
                            static_cast<std::size_t>(neighborRow) * config.cols + neighborCol;

                        if (current[neighborIndex] == State::Infected) {
                            ++infectedNeighbors;
                        }
                    }
                }

                if (random01(config.seed, day, index, 0) <
                    infectionProbability[infectedNeighbors]) {
                    nextState = State::Infected;
                    ++stats.newInfections;
                }
            } else if (state == State::Infected) {
                if (random01(config.seed, day, index, 1) < config.delta) {
                    nextState = State::Dead;
                } else if (random01(config.seed, day, index, 2) < config.gamma) {
                    nextState = State::Recovered;
                }
            }

            next[index] = nextState;

            switch (nextState) {
                case State::Susceptible: ++stats.susceptible; break;
                case State::Infected:    ++stats.infected; break;
                case State::Recovered:   ++stats.recovered; break;
                case State::Dead:        ++stats.dead; break;
            }
        }
    }

    const double removalProbability =
        config.delta + (1.0 - config.delta) * config.gamma;

    stats.cumulativeInfected = prevCumulative + stats.newInfections;
    stats.rEffProxy = (prevInfected > 0 && removalProbability > 0.0)
        ? (static_cast<double>(stats.newInfections) / prevInfected) / removalProbability
        : 0.0;

    return stats;
}

bool validateSmallCases() {
    Config testConfig{3, 3, 1, 1.0, 0.0, 0.0, 1234, 1};
    std::vector<State> current(9, State::Susceptible);
    std::vector<State> next(9, State::Susceptible);
    current[4] = State::Infected;

    DailyStats stats = updateOneDay(current, next, testConfig, 0, 1, 1);
    if (stats.newInfections != 8 || stats.infected != 9 ||
        !std::all_of(next.begin(), next.end(), [](State s) { return s == State::Infected; })) {
        std::cerr << "Fallo la prueba de contagio en grilla 3x3.\n";
        return false;
    }

    testConfig.beta = 0.0;
    testConfig.gamma = 1.0;
    testConfig.delta = 0.0;
    current.assign(9, State::Infected);
    stats = updateOneDay(current, next, testConfig, 1, 9, 9);
    if (stats.recovered != 9 || stats.infected != 0 ||
        !std::all_of(next.begin(), next.end(), [](State s) { return s == State::Recovered; })) {
        std::cerr << "Fallo la prueba de recuperacion.\n";
        return false;
    }

    testConfig.gamma = 0.0;
    testConfig.delta = 1.0;
    stats = updateOneDay(current, next, testConfig, 2, 9, 9);
    if (stats.dead != 9 || stats.infected != 0 ||
        !std::all_of(next.begin(), next.end(), [](State s) { return s == State::Dead; })) {
        std::cerr << "Fallo la prueba de fallecimiento.\n";
        return false;
    }

    return true;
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
        bool saveFrames = false;
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--frames") {
                saveFrames = true;
            } else {
                throw std::invalid_argument("Argumento no reconocido: " + std::string(argv[i]));
            }
        }

        if (!validateSmallCases()) {
            return 1;
        }
        std::cout << "Validacion de casos pequenos: CORRECTA\n";

        const Config config{
            1000,   // filas
            1000,   // columnas (1,000,000 personas)
            365,    // dias
            0.25,   // beta: contagio por vecino infectado
            0.10,   // gamma: recuperacion
            0.01,   // delta: muerte
            2026,   // semilla
            50      // infectados iniciales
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
            DailyStats today = updateOneDay(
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
                saveFrame(current, "Animacion/seq_day_" + std::to_string(day) + ".bin");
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

        writeCsv("Resultados/secuencial.csv", history);

        const DailyStats& finalStats = history.back();
        std::cout << "\nConfiguracion: " << config.rows << "x" << config.cols
                  << " durante " << config.days << " dias\n";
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
        std::cout << "CSV guardado en Resultados/secuencial.csv\n";

    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
