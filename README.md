# TinyLLM: motor de inferencia en C++ y CUDA

Un modelo de lenguaje chico, entrenado con PyTorch (`reference/`), que se ejecuta con un motor propio escrito en C++ y CUDA, sin librerías de terceros. El motor tiene cuatro partes:

- un **tokenizer BPE** a nivel de bytes, que se entrena y codifica en CPU-seq, CPU-mt y GPU;
- el **forward pass con KV cache**, en cuatro versiones: CPU-seq, CPU-mt, GPU-naive y GPU-opt;
- el **sampling**: greedy, temperatura, top-k y top-p;
- un **servidor concurrente** con continuous batching.

Enlaces:

- Informe de benchmarks: [`report/report.pdf`](report/report.pdf)
- Video de la demo (2 min): [Google Drive](https://drive.google.com/file/d/1r_8okDctiEDyTF4cbdYU8oKkXij7anEl/view?usp=sharing). Es la celda H13 corrida dos veces con 8 clientes a la vez: primero con batch 1 y luego con batch 8. Las líneas `[metrics]` muestran en vivo las requests en cola y en curso; el throughput sube de 1832 a 3831 tokens/s y las 16 requests se responden una sola vez (`PASS`).

## Resultados principales

Todo se midió en una Tesla T4 de Google Colab, en FP32. El detalle está en el informe.

- **La GPU vale la pena desde el prompt más corto.** Con el modelo entrenado y 32 tokens, GPU-opt es 37 veces más rápida que CPU-mt contando copias y launches; con 2048 tokens en el modelo de 154 M de parámetros, 375 veces.
- **Contra PyTorch, el motor gana en todo lo que depende del costo de cada paso:** decode (hasta 13,5 veces), sampling (hasta 8,4 veces), entrenamiento del tokenizer (4,9 veces contra Hugging Face) y servidor con 16 clientes (2,3 veces).
- **La attention de prefill usa flash attention v2**, con bloques de 64 queries, tiles de 4×4 en registros y salto de los tiles que quedan fuera de la banda causal o de la ventana. Con ventana de 128 es hasta 7,75 veces más rápida que PyTorch.
- **El prefill largo es 2 veces más lento que el de PyTorch** (480 contra 249 ms con 2048 tokens).

## Qué hace GPU-opt

| Operación | Optimización |
|---|---|
| Linear en prefill (GEMM) | tiles de 64×64×16 en shared memory, corner turning de W, 4×4 salidas por thread en registros, epílogo fusionado (bias + GELU o bias + suma residual) |
| Linear en decode (GEMV) | un warp por feature de salida, lecturas coalesced de W, hasta 4 filas por lectura de W |
| Attention en prefill | flash attention v2: softmax online, 64 queries por bloque, reducciones de medio warp con `__shfl_xor` |
| Attention en decode | 8 warps se reparten las keys y combinan sus estados de softmax |
| LayerNorm | un warp por fila, reducciones con `__shfl` |
| Sampling | un bloque por fila: max y suma, bitonic sort, scan y corte top-k / top-p |
| Tokenizer BPE | histograma con `atomicAdd`, mejor par con `atomicMin` sobre una clave empaquetada, compactación con scan exclusivo |

## Compilar y probar

```bash
cmake -S . -B build && cmake --build build -j                          # solo CPU: los .cu se compilan como C++ (cuda_compat.h)
cmake -S . -B build-gpu -DUSE_CUDA=ON && cmake --build build-gpu -j    # CUDA real (arquitectura 75 por defecto = T4)
bash run_all_tests.sh                                                  # build de CPU + ctest, TSan, build de GPU + compute-sanitizer
```

## Estructura del repositorio

| Carpeta | Contenido |
|---|---|
| `include/tinyllm/` | headers públicos: tokenizer, pesos, ops, engine, sampling, kernels, servidor, utilidades |
| `src/tokenizer/` | BPE: `bpe_cpu.cpp` (secuencial), `bpe_mt.cpp` (threads), `bpe_gpu.cu` |
| `src/engine/` | carga de pesos, ops y engine de CPU, kernels de GPU (naive y opt), engine de GPU, wrappers de los kernels |
| `src/sampling/` | sampler de CPU y kernel de sampling de GPU |
| `src/server/` | cola de requests, scheduler con continuous batching, métricas |
| `apps/` | `tok_train`, `tok_encode`, `generate`, `serve_demo` y los `bench_*` |
| `tests/` | `test_tokenizer`, `test_kernels`, `test_sampling`, `test_reference`, `test_server` |
| `reference/` | modelo, entrenamiento, exportación y benchmarks de PyTorch (dados por el curso), más helpers |
| `tools/` | `get_corpus.py` (descarga del corpus), `plots.py`, `scoreboard.py`, `nsys_timeline.py` (figura del timeline de Nsight Systems a partir del export `.sqlite`), `env.sh` |
| `notebooks/` | `make_notebook.py` genera el notebook de Colab `tinyllm_colab.ipynb` |
| `results/` | archivos CSV de las mediciones |
| `report/` | informe (`report.pdf`), figuras generadas por `tools/plots.py` y tabla del scoreboard (`scoreboard.md`), generadas por la celda H11 |

## Reproducir en Colab

Abrir `notebooks/tinyllm_colab.ipynb` con un runtime T4 y correr las celdas H0 a H14 en orden. Los datos, los checkpoints y las exportaciones se guardan en Google Drive (`MyDrive/tinyllm`), no en git. Los pesos entrenados y los archivos del tokenizer no están en el repositorio: se reproducen con las celdas H5 (corpus y tokenizer, `merges.txt`), H6 (entrenamiento, 750 pasos) y H7 (exportación de `weights.bin`). La demo es la celda H13.

## Variables de entorno

| Variable | Uso |
|---|---|
| `TINYLLM_EXPORT` | carpeta de exportaciones para `test_reference` (una subcarpeta por exportación) |
| `TINYLLM_REF` | exportaciones a probar; por defecto `start_random,trained` |
| `TINYLLM_CPU_MAX_PROMPT` | los motores de CPU saltan los prompts más largos en `test_reference` (por defecto 256) |
| `TINYLLM_CORPUS` | prueba con el corpus completo en `test_tokenizer` |
| `TINYLLM_MACHINE` | etiqueta de la máquina en los archivos CSV |
