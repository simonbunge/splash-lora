#pragma clang fp reassociate(off)
#include "metal/abi/LoraPair.h"
#include "metal/kernels/common/dense_epilogue.h"

// One lane owns an output column; both base sums remain float until their updates are applied.
kernel void lora_pair_finish(device const float *sums [[buffer(0)]],
                             device const bfloat *gate_t [[buffer(1)]], device const bfloat *gate_b [[buffer(2)]],
                             device const bfloat *up_t [[buffer(3)]], device const bfloat *up_b [[buffer(4)]],
                             device bfloat *output [[buffer(5)]], constant LoraPairParams &p [[buffer(6)]],
                             uint2 pos [[thread_position_in_grid]]) {
  if (pos.x >= p.columns || pos.y >= p.rows) return;
  const ulong at = ulong(pos.y) * 2 * p.columns + pos.x;
  float gate_delta = 0.0f, up_delta = 0.0f;
  for (uint k = 0; k < p.gate_rank; ++k)
    gate_delta += float(gate_t[ulong(pos.y) * p.gate_stride + p.gate_offset + k]) *
                  float(gate_b[ulong(pos.x) * p.gate_rank + k]);
  for (uint k = 0; k < p.up_rank; ++k)
    up_delta += float(up_t[ulong(pos.y) * p.up_stride + p.up_offset + k]) *
                float(up_b[ulong(pos.x) * p.up_rank + k]);
  const float gate = float(bfloat(sums[at] + gate_delta));
  const float up = float(bfloat(sums[at + p.columns] + up_delta));
  output[ulong(pos.y) * p.columns + pos.x] = bfloat(up * splash_silu(gate));
}
