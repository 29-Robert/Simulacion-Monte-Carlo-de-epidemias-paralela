# Simulacion epidemiologica SIRD 2D con C++ y OpenMP

Proyecto de simulacion estocastica en una grilla bidimensional de **1,000 x 1,000 celdas (1,000,000 de personas)** durante **365 dias**. Cada celda representa una persona y puede estar en uno de cuatro estados: Susceptible, Infectado, Recuperado o Fallecido (SIRD).

La simulacion usa probabilidades aleatorias reproducibles. La poblacion se representa mediante una matriz sintetica uniforme: cada celda equivale a una persona y se seleccionan aleatoriamente 50 celdas infectadas al inicio, utilizando la semilla 2026. No se importa un censo ni un conjunto de datos demograficos externo. Es una ejecucion espacial de un modelo estocastico; no son multiples replicas Monte Carlo independientes.

## 1. Estructura del proyecto

```text
SimulacionEpidemica/
├── Secuencial/
│   └── main.cpp
├── Paralelo/
│   └── main.cpp
├── Herramientas/
│   └── benchmark.py
├── Resultados/
│   ├── secuencial.csv             # Se genera al ejecutar la version secuencial
│   ├── paralelo_1cores.csv      # Se generan al ejecutar OpenMP
│   ├── paralelo_2cores.csv
│   ├── paralelo_4cores.csv
│   ├── paralelo_8cores.csv
│   ├── tiempos.csv                # Se genera con benchmark.py
│   ├── tiempos_raw.csv            # Mediciones individuales
│   └── speedup.png                # Grafica de strong scaling
├── Animacion/
│   ├── generar_entregables.py
│   ├── comparacion_sird.gif       # Se genera a partir de los fotogramas
│   └── *.bin                     # Fotogramas temporales generados con --frames
├── Informe/
│   └── informe parcial.pdf           # Informe tecnico de cuatro paginas
└── Readme.md
```

## 2. Modelo matematico

Se usa la vecindad de Moore: cada celda tiene hasta ocho vecinos (horizontal, vertical y diagonal). Los bordes no se conectan entre si; los vecinos fuera de la grilla se ignoran.

Si una celda susceptible tiene `k` vecinos infectados, su probabilidad diaria de contagio es:

\[
P(S \rightarrow I \mid k)=1-(1-\beta)^k
\]

Para una celda infectada:

\[
P(I \rightarrow D)=\delta
\]

\[
P(I \rightarrow R)=(1-\delta)\gamma
\]

\[
P(I \rightarrow I)=(1-\delta)(1-\gamma)
\]

La probabilidad diaria de salir del estado infectado es:

\[
q=\delta+(1-\delta)\gamma
\]

Con los parametros usados en el experimento:

| Parametro | Valor |
|---|---:|
| Grilla | 1000 x 1000 |
| Dias | 365 |
| Infectados iniciales | 50 |
| Semilla aleatoria | 2026 |
| Probabilidad de contagio (beta) | 0.25 |
| Probabilidad de recuperacion (gamma) | 0.10 |
| Probabilidad de muerte (delta) | 0.01 |

Para estimar el numero basico de reproduccion en una celda interior, consideramos sus ocho vecinos susceptibles. La probabilidad de que un vecino concreto se infecte antes de que el caso indice salga del estado infeccioso es:

\[
p_{trans}=\frac{\beta}{q+\beta-q\beta}
\]

Esta expresion considera que cada dia existe una probabilidad \(\beta\) de transmitir a ese vecino y una probabilidad \(q\) de salir del estado infeccioso al finalizar el dia. Por tanto, una aproximacion local del numero basico de reproduccion es:

\[
R_0 \approx 8p_{trans}=8\frac{\beta}{q+\beta-q\beta}
\]

Con \(\beta=0.25\), \(\gamma=0.10\) y \(\delta=0.01\), se obtiene \(q=0.109\) y \(R_0\approx 6.03\). Es una aproximacion para una celda interior con ocho vecinos susceptibles, sin competencia entre fuentes de contagio. Las celdas de los bordes tienen menos vecinos y el valor efectivo de la epidemia puede variar durante la simulacion.

El programa tambien calcula un **proxy reproductivo diario** a partir de los contagios nuevos y los infectados del dia anterior:

\[
R_{eff}^{proxy}(t)=\frac{N_{nuevas}(t)/I(t-1)}{q}
\]

Este indicador sirve como aproximacion descriptiva para la fase inicial; no debe presentarse como un estimador epidemiologico exacto de `R0`.

## 3. Implementacion secuencial

La version secuencial sirve como referencia para validar la implementacion paralela. Utiliza dos arreglos: uno contiene los estados del dia actual y el otro recibe los estados del dia siguiente. Todos los cambios se calculan leyendo exclusivamente el arreglo actual y se aplican al intercambiar los arreglos al finalizar cada dia.

La semilla, el dia, el indice de celda y el tipo de evento determinan cada valor pseudoaleatorio. Esto evita compartir un generador aleatorio entre hilos y permite repetir la misma simulacion en ambos programas.

La version secuencial incluye pruebas con una grilla de 3 x 3 para verificar contagio garantizado, recuperacion garantizada y muerte garantizada.

## 4. Implementacion paralela con OpenMP

La grilla se divide en bloques de **64 x 64 celdas**. Cada bloque construye un buffer local con una capa adicional alrededor de su interior (ghost cells o halo). El halo copia los estados de las celdas vecinas desde la grilla del dia anterior; las posiciones fuera del dominio se consideran no infectadas.

Cada iteracion del bucle OpenMP procesa un bloque distinto. Los bloques leen la matriz actual y escriben regiones disjuntas de la matriz siguiente. Por eso no modifican datos que otros bloques necesitan leer durante el mismo dia.

Las estadisticas globales (nuevos contagios y cantidades S, I, R y D) se combinan mediante una clausula `reduction` de OpenMP. A partir del total global de nuevos contagios se actualiza el acumulado y se calcula el proxy reproductivo diario.

La version secuencial y la paralela cuentan los estados durante el mismo recorrido de actualizacion para que el trabajo incluido en sus tiempos sea comparable.

## 5. Compilacion y ejecucion en Windows (PowerShell)

Se necesita GCC/MinGW-w64 con soporte para OpenMP y Python 3.10 o superior.

Desde la carpeta raiz `SimulacionEpidemica`:

```powershell
g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -pedantic .\Secuencial\main.cpp -o .\Secuencial\simulacion.exe
g++ -std=c++17 -O3 -DNDEBUG -fopenmp -Wall -Wextra -pedantic .\Paralelo\main.cpp -o .\Paralelo\simulacion_par.exe
```

Ejecutar la version secuencial:

```powershell
.\Secuencial\simulacion.exe
```

Ejecutar la version paralela con diferentes cantidades de hilos OpenMP:

```powershell
.\Paralelo\simulacion_par.exe 1
.\Paralelo\simulacion_par.exe 2
.\Paralelo\simulacion_par.exe 4
.\Paralelo\simulacion_par.exe 8
```

## 6. Experimentos de strong scaling

Los experimentos se automatizan con `Herramientas/benchmark.py`. El script realiza una ejecucion de calentamiento por configuracion y, por defecto, cinco repeticiones medidas. Registra los tiempos individuales y calcula las medianas para reducir el efecto de variaciones puntuales del sistema.

```powershell
python .\Herramientas\benchmark.py --repeats 5 --warmups 1
```

Se generan:

- `Resultados/tiempos_raw.csv`: todas las mediciones individuales.
- `Resultados/tiempos.csv`: medianas, speed-up y eficiencia.
- `Resultados/speedup.png`: grafica de strong scaling.

Se reportan dos comparaciones diferentes:

1. `speedup_vs_secuencial = T_secuencial / T_paralelo,p`.
2. `speedup_strong_scaling = T_paralelo,1 / T_paralelo,p`.

La eficiencia de strong scaling se calcula como:

\[
E(p)=\frac{T_{paralelo,1}/T_{paralelo,p}}{p}\times100\%
\]

El script tambien compara byte por byte el CSV secuencial con los CSV paralelos. Si no coinciden, muestra un error y no se deben usar esos tiempos como evidencia de una implementacion validada.

Los resultados de rendimiento dependen del procesador, la memoria, el sistema operativo y los procesos activos. Por eso los tiempos y la grafica finales deben generarse en la computadora donde se realizaran los experimentos, no copiarse de otra maquina.

## 7. Generacion de la animacion

Para crear los fotogramas binarios de la version secuencial y de la paralela con cuatro hilos:

```powershell
.\Secuencial\simulacion.exe --frames
.\Paralelo\simulacion_par.exe 4 --frames
```

Despues, generar el GIF side-by-side:

```powershell
python .\Animacion\generar_entregables.py
```

El GIF presenta la evolucion diaria de ambas versiones y muestra el numero de celdas diferentes en cada fotograma. El resultado esperado es cero diferencias.

## 8. Dependencias de Python

Para la animacion y la grafica:

```powershell
python -m pip install numpy matplotlib pillow
```

## 9. Nota sobre los resultados

No se deben escribir tiempos manualmente en los CSV ni en la grafica. Los archivos de strong scaling deben generarse ejecutando `benchmark.py` en el equipo de prueba. El informe debe indicar el procesador y la cantidad de hilos logicos disponibles, ademas de explicar las condiciones de las mediciones.