#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Each segment takes its own slice of t = A x and matrix B.
struct GgufLora {
  uint32_t rank;         // inputs of a correction, a multiple of GGUF_STAGED_STEP
  uint32_t t_stride;     // values of a row of t
  uint32_t flags;        // bit i: correction i is present
  uint32_t t_offset[3];  // each correction's first value in a row of t
};
static_assert(sizeof(GgufLora) == 24, "LoRA tile parameters are 24 bytes on both sides");
// The tile kernel (lora_tile_*) that adds B t to the fp32 sums a plan
// without the update wrote, then the plan's epilogue: rows of row_stride
// values, up to three consecutive segments of `cols` columns each (0 past
// the last) from `column` on, in one dispatch; segment s takes correction s
// of `lora` (flags bit s, t_offset[s]) where it has one.
struct LoraTileParams {
  uint32_t rows;
  uint32_t row_stride;
  uint32_t cols[3];
  uint32_t column;
  struct GgufLora lora;
  uint32_t first_row;
  uint32_t physical_rows;
  uint32_t indexed;
  uint32_t bias_flags;
  uint32_t ratio_flags;
};
static_assert(sizeof(LoraTileParams) == 68, "LoRA tile parameters are 68 bytes on both sides");

struct LoraDoraParams {
  uint32_t inputs, outputs, rank, slot, format, layout, rotated;
  float base_scale;
  uint32_t float_factors;
};

// `rows` counts packed rows; indices outside `physical_rows` are padding.
struct LoraGatherParams {
  uint32_t rows;
  uint32_t input_size;
  uint32_t first_row;
  uint32_t physical_rows;
  uint32_t indexed;
};

struct LoraHeadScatterParams {
  LoraGatherParams rows;
  uint32_t tokens;
  float softcap;
};

struct LoraReplacementParams {
  uint32_t rows, inputs, outputs, row_stride, column;
  uint32_t first_row, physical_rows, indexed, has_bias;
};

struct LoraSharedOutputParams {
  uint32_t hidden_size;
  uint32_t routes_per_row;
  uint32_t physical_rows;
  uint32_t first_row;
  uint32_t indexed;
};

struct LoraLaneRowsParams {
  uint32_t lanes;
  uint32_t physical_rows;
  uint64_t lane_mask;
  uint32_t slots;
};

#ifdef __METAL_VERSION__
template <class Params>
inline uint lora_output_row(constant Params &p, device const uint *indices, uint packed_row) {
  return p.indexed ? indices[packed_row] - p.first_row : p.first_row + packed_row;
}
#endif
