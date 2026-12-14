#pragma once
// Launchers of the GPU kernels. Every pointer is a DEVICE pointer and every function only launches
// (asynchronous on the GPU). Plain C++ types only, so this header needs no CUDA header.
//
// KV cache on the device: kvLayer = base + layer * 2 * context * d; the K of a slot starts at
// kvLayer + slot * slotStride, its V at K + context * d; inside, [head][position][headDim].
// Conv history: histLayer = base + layer * (width-1) * d; a slot starts at histLayer + slot * histStride.
#include <cstddef>

#include "tinyllm/sampling.h"

namespace tinyllm::gpu {

constexpr int kMaxContext = 4096;   // shared-memory scores of the naive decode attention
constexpr int kMaxHeadDim = 128;    // registers / shared memory of the optimized attention

enum Epilogue { kStore = 0, kGelu = 1, kAccumulate = 2 };   // y = v, y = gelu(v), y += v

// ---- the same in both variants
// positions == nullptr: position = row
void embed(const float* tokEmb, const float* posEmb, const int* ids, const int* positions, int rows, int d, float* x);
void causalConv(const float* xn, const float* W, const float* b, int rows, int d, int width, float* y);
void saveConvHistory(const float* xn, int rows, int d, int width, float* history);
void convStep(const float* xn, float* histLayer, size_t histStride, const int* slots, int batch, const float* W,
              const float* b, int d, int width, float* y);
void gelu(float* x, size_t n);
void add(float* x, const float* y, size_t n);
// k, v of each row of qkv ([rows][3d]) into the cache. slots == nullptr: every row goes to fixedSlot;
// positions == nullptr: position = row.
void storeKv(const float* qkv, int rows, const int* slots, int fixedSlot, const int* positions, int nHeads,
             int headDim, int context, size_t slotStride, float* kvLayer);

// ---- naive: one thread per output, the first version of every course example
void layerNormNaive(const float* x, const float* g, const float* b, int rows, int d, float* y);
void linearNaive(const float* x, const float* W, const float* bias, int rows, int in, int out, float* y);
// three kernels (ec2/13 step 3): scores [h][n][n] in global memory, softmax, P V
void attentionPrefillNaive(const float* q, int qStride, const float* K, const float* V, int n, int nHeads,
                           int headDim, int context, int window, float* scores, float* out);
// one block per (request, head)
void attentionDecodeNaive(const float* q, int qStride, const float* kvLayer, size_t slotStride, const int* slots,
                          const int* positions, int batch, int nHeads, int headDim, int context, int window,
                          float* out);

// ---- optimized
void layerNormOpt(const float* x, const float* g, const float* b, int rows, int d, float* y);   // d <= 1024
// rows <= 4: one warp per output (GEMV); otherwise tiled GEMM 64x64x16 with 4x4 outputs per thread.
// The epilogue fuses bias + GELU or bias + residual add.
void linearOpt(const float* x, const float* W, const float* bias, int rows, int in, int out, float* y, int epilogue);
// The intermediate steps of the GEMM, only for measuring one optimization at a time (no epilogue):
// 16x16 shared-memory tiles, without (step 1) or with (step 2) corner turning of the W tile.
void linearTiled16(const float* x, const float* W, const float* bias, int rows, int in, int out, float* y,
                   bool cornerTurning);
// the 64x64 GEMM of linearOpt for any number of rows (step 3 with kStore, step 4 with the epilogue)
void linearGemm64(const float* x, const float* W, const float* bias, int rows, int in, int out, float* y,
                  int epilogue);
// flash attention with online softmax; skips the key tiles outside the causal / window band.
// Opt: v2 (64 query rows per block, register tiles) for headDim <= 64, else v1.
// Flash16: always v1 (16 query rows per block), kept to measure the step from v1 to v2.
void attentionPrefillFlash16(const float* q, int qStride, const float* K, const float* V, int n, int nHeads,
                             int headDim, int context, int window, float* out);
void attentionPrefillOpt(const float* q, int qStride, const float* K, const float* V, int n, int nHeads, int headDim,
                         int context, int window, float* out);
// one block per (request, head); 8 warps split the keys and merge their online-softmax states
void attentionDecodeOpt(const float* q, int qStride, const float* kvLayer, size_t slotStride, const int* slots,
                        const int* positions, int batch, int nHeads, int headDim, int context, int window, float* out);
// one block per row; vocab <= 1024. tokens[r] = sampleToken(logits row r, params[r], u[r])
void sampleRows(const float* logits, int rows, int vocab, const SamplingParams* params, const float* u, int* tokens);

}  // namespace tinyllm::gpu
