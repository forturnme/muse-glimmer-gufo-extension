#include "hip/attend.hip.hpp"
#include "hip/device.hip.hpp"
#include "hip/layers.hpp"

#include <algorithm>

namespace gufo::models::muse_glimmer::rocm {
namespace {

/// A partial: each head's maximum and sum, then [head][dim] values.
constexpr std::uint32_t kPartialHead = 2 * kShare;
constexpr std::uint32_t kPartialFloats = kPartialHead + kShare * kHeadDim;

__device__ __forceinline__ State AttendRow(const AttentionArgs& a,
                                           std::uint32_t row, std::uint32_t kv,
                                           std::uint32_t from,
                                           std::uint32_t to) {
  const std::uint16_t* q =
      a.q + ((std::size_t{row} * a.kv_heads + kv) * kShare +
             threadIdx.x % kLanes % 16) *
                kHeadDim;
  return Attend(a.cache, a.kv_heads, q, kv, from, to);
}

__device__ __forceinline__ std::uint32_t FirstKey(const AttentionArgs& a,
                                                  std::uint32_t position) {
  return a.window != 0 && position + 1 > a.window ? position + 1 - a.window : 0;
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0F / (1.0F + expf(-x));
}

constexpr std::uint32_t kKStride = kHeadDim + 8;  // 136 halfs (4 mod 32 banks)
constexpr std::uint32_t kVStride = kKeyTile + 8;  // 24 halfs (12 mod 32 banks)

using v4u = std::uint32_t __attribute__((ext_vector_type(4)));

/// Double-buffered loader of one 16-key tile of K and V into LDS.
template<bool kPacked>
struct TileLoader;

template<>
struct TileLoader<false> {
  const std::uint16_t* k_base;
  const std::uint16_t* v_base;
  std::uint32_t ring_tiles, kv_heads, kv, tid;
  v4u k_next, v_next;

  __device__ __forceinline__ TileLoader(const KvView& c, std::uint32_t kvh,
                                        std::uint32_t h, std::uint32_t t)
      : k_base(c.k),
        v_base(c.v),
        ring_tiles(c.ring_tiles),
        kv_heads(kvh),
        kv(h),
        tid(t) {}

  __device__ __forceinline__ void Fetch(std::uint32_t tile) {
    const std::size_t base =
        (std::size_t{tile % ring_tiles} * kv_heads + kv) * kTileValues;
    k_next = reinterpret_cast<const v4u*>(k_base + base)[tid];
    v_next = reinterpret_cast<const v4u*>(v_base + base)[tid];
  }
  __device__ __forceinline__ void Commit(
      std::uint16_t (&s_k)[kKeyTile][kKStride],
      std::uint16_t (&s_v)[kHeadDim][kVStride]) const {
    const std::uint32_t k_slot = tid / (kHeadDim / 8);
    const std::uint32_t k_col = (tid % (kHeadDim / 8)) * 8;
    const std::uint32_t v_dim = tid / (kKeyTile / 8);
    const std::uint32_t v_slot = (tid % (kKeyTile / 8)) * 8;
    *reinterpret_cast<v4u*>(&s_k[k_slot][k_col]) = k_next;
    *reinterpret_cast<v4u*>(&s_v[v_dim][v_slot]) = v_next;
  }
};

template<>
struct TileLoader<true> {
  const std::uint32_t* k_codes;
  const std::uint32_t* v_codes;
  const std::uint32_t* k_meta_ptr;
  const std::uint32_t* v_meta_ptr;
  std::uint32_t ring_tiles, kv_heads, kv, tid;
  std::uint32_t k_code, v_code, k_meta, v_meta;

  __device__ __forceinline__ TileLoader(const KvView& c, std::uint32_t kvh,
                                        std::uint32_t h, std::uint32_t t)
      : k_codes(reinterpret_cast<const std::uint32_t*>(c.k)),
        v_codes(reinterpret_cast<const std::uint32_t*>(c.v)),
        k_meta_ptr(c.k_meta),
        v_meta_ptr(c.v_meta),
        ring_tiles(c.ring_tiles),
        kv_heads(kvh),
        kv(h),
        tid(t) {}

  __device__ __forceinline__ void Fetch(std::uint32_t tile) {
    const std::size_t tb = std::size_t{tile % ring_tiles} * kv_heads + kv;
    k_code = k_codes[tb * 256 + tid];
    v_code = v_codes[tb * 256 + tid];
    k_meta = k_meta_ptr[tb * 64 + (tid >> 2U)];
    v_meta = v_meta_ptr[tb * 64 + (tid >> 2U)];
  }
  __device__ __forceinline__ void Commit(
      std::uint16_t (&s_k)[kKeyTile][kKStride],
      std::uint16_t (&s_v)[kHeadDim][kVStride]) const {
    const std::uint32_t slot = tid >> 4U;
    const std::uint32_t chunk = tid & 15U;
    const float ks = Half(static_cast<std::uint16_t>(k_meta));
    const float ko = Half(static_cast<std::uint16_t>(k_meta >> 16U));
    const auto pack2 = [&](std::uint32_t code, std::uint32_t shift, float s,
                           float o) {
      const std::uint16_t a = __builtin_bit_cast(
          std::uint16_t,
          SaturateToHalf((static_cast<float>((code >> shift) & 15U) + o) * s));
      const std::uint16_t b = __builtin_bit_cast(
          std::uint16_t,
          SaturateToHalf(
              (static_cast<float>((code >> (shift + 4U)) & 15U) + o) * s));
      return std::uint32_t{a} | (std::uint32_t{b} << 16U);
    };
    const v4u kv4{pack2(k_code, 0U, ks, ko), pack2(k_code, 8U, ks, ko),
                  pack2(k_code, 16U, ks, ko), pack2(k_code, 24U, ks, ko)};
    *reinterpret_cast<v4u*>(&s_k[slot][chunk * 8]) = kv4;

    const float vs = Half(static_cast<std::uint16_t>(v_meta));
    const float vo = Half(static_cast<std::uint16_t>(v_meta >> 16U));
    // XOR spreads the 8 row writes across LDS banks without conflicts.
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t j = i ^ (chunk & 7U);
      const __half vh = SaturateToHalf(
          (static_cast<float>((v_code >> (4U * j)) & 15U) + vo) * vs);
      s_v[chunk * 8 + j][slot] = __builtin_bit_cast(std::uint16_t, vh);
    }
  }
};

/// Exchanges a value with the lane 16 away. Every lane of a wave takes part,
/// so a fixed permutation of the two rows of lanes does, without LDS.
__device__ __forceinline__ std::uint32_t AcrossHalves(std::uint32_t x) {
  return __builtin_amdgcn_permlanex16(0U, x, 0x76543210U, 0xFEDCBA98U, false,
                                      false);
}
__device__ __forceinline__ float AcrossHalves(float x) {
  return __builtin_bit_cast(float,
                            AcrossHalves(__builtin_bit_cast(std::uint32_t, x)));
}

/// Attends the 16 keys from position `first` on for 16 query heads of one row.
/// load_k(d) is components 16 d .. 16 d + 15 of the key of slot `sub`, and
/// load_v(d) component 16 d + sub of the 16 values.
template<class LoadK, class LoadV>
__device__ __forceinline__ void AttendKeys(
    const LoadK& load_k, const LoadV& load_v, const v16h (&query)[kSlices],
    State* st, std::uint32_t first, std::uint32_t from, std::uint32_t to) {
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t half = lane / 16;
  v8f score{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d)
    score =
        __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_k(d), query[d], score);
  const bool inside = first >= from && first + kKeyTile <= to;
  float top = st->top;
#pragma unroll
  for (std::uint32_t l = 0; l < 8; ++l) {
    const std::uint32_t key = first + 2 * l + half;
    if (!inside && (key < from || key >= to))
      score[l] = -INFINITY;
    top = fmaxf(top, score[l]);
  }
  top = fmaxf(top, AcrossHalves(top));
  const float decay = __builtin_amdgcn_exp2f(st->top - top);
  st->top = top;
  _Float16 mine[8];
  float sum = 0.0F;
#pragma unroll
  for (std::uint32_t l = 0; l < 8; ++l) {
    const float p = __builtin_amdgcn_exp2f(score[l] - top);
    sum += p;
    mine[l] = static_cast<_Float16>(p);
  }
  sum += AcrossHalves(sum);
  st->sum = fmaf(st->sum, decay, sum);
  v16h weights;
#pragma unroll
  for (std::uint32_t n = 0; n < 4; ++n) {
    std::uint32_t own;
    __builtin_memcpy(&own, &mine[2 * n], 4);
    const std::uint32_t other = AcrossHalves(own);
    // The even key's half first: bytes 0 to 3 of a selector name `own`'s.
    const std::uint32_t order = half == 0 ? 0x05040100U : 0x01000504U;
    const std::uint32_t words[2] = {
        __builtin_amdgcn_perm(other, own, order),
        __builtin_amdgcn_perm(other, own, order + 0x02020202U)};
    _Float16 four[4];
    __builtin_memcpy(four, words, 8);
#pragma unroll
    for (std::uint32_t i = 0; i < 4; ++i)
      weights[4 * n + i] = four[i];
  }
  // The maximum rarely moves after the first keys, and a decay of one changes
  // no bit.
  if (__builtin_amdgcn_ballot_w32(decay != 1.0F) != 0) {
#pragma unroll
    for (std::uint32_t d = 0; d < kSlices; ++d)
      st->values[d] *= decay;
  }
  if (inside) {
#pragma unroll
    for (std::uint32_t d = 0; d < kSlices; ++d)
      st->values[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          load_v(d), weights, st->values[d]);
  } else {
    v8u keep;
#pragma unroll
    for (std::uint32_t n = 0; n < 8; ++n) {
      const std::uint32_t key = first + 2 * n;
      keep[n] = (key >= from && key < to ? 0xFFFFU : 0U) |
                (key + 1 >= from && key + 1 < to ? 0xFFFF0000U : 0U);
    }
#pragma unroll
    for (std::uint32_t d = 0; d < kSlices; ++d) {
      const v16h kept =
          __builtin_bit_cast(v16h, __builtin_bit_cast(v8u, load_v(d)) & keep);
      st->values[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kept, weights,
                                                                 st->values[d]);
    }
  }
}

/// The same for a tile staged in LDS.
__device__ __forceinline__ void AttendTile(
    const std::uint16_t (&s_k)[kKeyTile][kKStride],
    const std::uint16_t (&s_v)[kHeadDim][kVStride],
    const v16h (&query)[kSlices], State* st, std::uint32_t first,
    std::uint32_t from, std::uint32_t to) {
  const std::uint32_t sub = threadIdx.x % 16;
  AttendKeys([&](std::uint32_t d) { return Load(s_k[sub] + d * 16); },
             [&](std::uint32_t d) { return Load(s_v[d * 16 + sub]); }, query,
             st, first, from, to);
}

/// Task (row, kv head, segment), rows running fastest: the rows of a segment
/// read its keys together.
__global__ void __launch_bounds__(kThreads)
    PartialKernel(AttentionArgs a, std::uint32_t first_segment,
                  std::uint32_t segments) {
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t task = blockIdx.x * kWaves + threadIdx.x / kLanes;
  if (task >= a.rows * a.kv_heads * segments)
    return;
  const std::uint32_t row = task % a.rows;
  const std::uint32_t kv = task / a.rows % a.kv_heads;
  const std::uint32_t index = task / a.rows / a.kv_heads;
  const std::uint32_t position = a.first_position + row;
  const std::uint32_t start = a.segments.Start(first_segment + index);
  const std::uint32_t end = a.segments.Start(first_segment + index + 1);
  const std::uint32_t from = max(FirstKey(a, position), start);
  const std::uint32_t to = min(position + 1, end);
  float* out =
      a.partials + ((std::size_t{row} * a.kv_heads + kv) * segments + index) *
                       kPartialFloats;
  const std::uint32_t sub = lane % 16;
  if (from >= to) {
    if (lane < 16) {
      out[sub] = -INFINITY;
      out[kShare + sub] = 0.0F;
    }
    return;
  }
  const State st = AttendRow(a, row, kv, from, to);
  if (lane < 16) {
    out[sub] = st.top;
    out[kShare + sub] = st.sum;
  }
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l)
      out[kPartialHead + sub * kHeadDim + d * 16 + 2 * l + lane / 16] =
          st.values[d][l];
  }
}

/// Multi-row partial: block (row group of up to 8, kv head, segment). All waves
/// share each 16-key K/V tile through double-buffered LDS, preserving exact
/// per-row bits.
template<bool kPacked>
__global__ void __launch_bounds__(kThreads, 2)
    PartialSharedKernel(AttentionArgs a, std::uint32_t first_segment,
                        std::uint32_t segments) {
  __shared__ std::uint16_t s_k[2][kKeyTile][kKStride];
  __shared__ std::uint16_t s_v[2][kHeadDim][kVStride];

  const std::uint32_t row_groups = (a.rows + kWaves - 1) / kWaves;
  const std::uint32_t row0 = (blockIdx.x % row_groups) * kWaves;
  const std::uint32_t kv = blockIdx.x / row_groups % a.kv_heads;
  const std::uint32_t index = blockIdx.x / row_groups / a.kv_heads;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;
  const std::uint32_t row = row0 + wave;
  const bool live = row < a.rows;

  const std::uint32_t start = a.segments.Start(first_segment + index);
  const std::uint32_t end = a.segments.Start(first_segment + index + 1);
  const std::uint32_t last_row = min(row0 + kWaves - 1, a.rows - 1);
  const std::uint32_t block_from =
      max(FirstKey(a, a.first_position + row0), start);
  const std::uint32_t block_to = min(a.first_position + last_row + 1, end);

  float* out =
      live ? a.partials +
                 ((std::size_t{row} * a.kv_heads + kv) * segments + index) *
                     kPartialFloats
           : nullptr;
  if (block_from >= block_to) {
    if (live && lane < 16) {
      out[sub] = -INFINITY;
      out[kShare + sub] = 0.0F;
    }
    return;
  }

  const std::uint32_t position = a.first_position + (live ? row : last_row);
  const std::uint32_t from = max(FirstKey(a, position), start);
  const std::uint32_t to = min(position + 1, end);
  const bool active = live && from < to;

  v16h query[kSlices];
  State st;
  st.top = -INFINITY;
  st.sum = 0.0F;
  const std::uint16_t* q_ptr =
      a.q + ((std::size_t{live ? row : 0} * a.kv_heads + kv) * kShare + sub) *
                kHeadDim;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
    st.values[d] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    query[d] = Load(q_ptr + d * 16);
  }

  const std::uint32_t first_tile = block_from / kKeyTile;
  const std::uint32_t end_tile = (block_to + kKeyTile - 1) / kKeyTile;
  TileLoader<kPacked> loader(a.cache, a.kv_heads, kv, tid);

  loader.Fetch(first_tile);
  loader.Commit(s_k[0], s_v[0]);
  if (first_tile + 1 < end_tile)
    loader.Fetch(first_tile + 1);

  for (std::uint32_t tile = first_tile; tile < end_tile; ++tile) {
    const std::uint32_t stage = (tile - first_tile) & 1U;
    __syncthreads();
    if (tile + 1 < end_tile)
      loader.Commit(s_k[stage ^ 1U], s_v[stage ^ 1U]);
    if (tile + 2 < end_tile)
      loader.Fetch(tile + 2);
    __builtin_amdgcn_sched_barrier(0);

    const std::uint32_t first = tile * kKeyTile;
    if (!active || first >= to || first + kKeyTile <= from)
      continue;
    AttendTile(s_k[stage], s_v[stage], query, &st, first, from, to);
  }

  if (!live)
    return;
  if (!active) {
    if (lane < 16) {
      out[sub] = -INFINITY;
      out[kShare + sub] = 0.0F;
    }
    return;
  }
  if (lane < 16) {
    out[sub] = st.top;
    out[kShare + sub] = st.sum;
  }
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l)
      out[kPartialHead + sub * kHeadDim + d * 16 + 2 * l + half] =
          st.values[d][l];
  }
}

/// Attends the tile from position `first` on for one row of a tree: the keys of
/// the row's ancestors, wherever they are stored, take the places they would
/// have after one another, so that every operation is that of a lone row.
template<bool kPacked>
__device__ __forceinline__ void AttendPathTile(
    const KvView& c, std::uint32_t kv_heads, std::uint32_t kv,
    std::uint32_t start, std::uint64_t path, const v16h (&query)[kSlices],
    State* st, std::uint32_t first, std::uint32_t from, std::uint32_t to) {
  const std::uint32_t sub = threadIdx.x % 16;
  // The slot of a position; one past the row reads row 0's and is masked.
  const auto slot_of = [&](std::uint32_t position) {
    const std::uint32_t at =
        position < start
            ? position
            : start + (static_cast<std::uint32_t>(
                           path >> (4U * ((position - start) & 15U))) &
                       15U);
    return (at / kKeyTile % c.ring_tiles * kv_heads + kv) * kKeyTile +
           at % kKeyTile;
  };
  const std::size_t key = slot_of(first + sub);
  std::uint32_t slots[kKeyTile];
#pragma unroll
  for (std::uint32_t n = 0; n < kKeyTile; ++n)
    slots[n] = slot_of(first + n);
  if constexpr (kPacked) {
    const auto value = [](std::uint32_t code, std::uint32_t at,
                          std::uint32_t meta) {
      return __builtin_bit_cast(
          _Float16,
          SaturateToHalf((static_cast<float>((code >> (4U * at)) & 15U) +
                          Half(static_cast<std::uint16_t>(meta >> 16U))) *
                         Half(static_cast<std::uint16_t>(meta))));
    };
    const auto* const k = reinterpret_cast<const std::uint32_t*>(c.k);
    const auto* const v = reinterpret_cast<const std::uint32_t*>(c.v);
    AttendKeys(
        [&](std::uint32_t d) {
          // Slice by slice: loads moved ahead of it would not fit in registers.
          __builtin_amdgcn_sched_barrier(0);
          const std::uint32_t meta = c.k_meta[key * kKvGroups + d / 2];
          v16h out;
#pragma unroll
          for (std::uint32_t w = 0; w < 2; ++w) {
            const std::uint32_t code = k[key * (kHeadDim / 8) + 2 * d + w];
#pragma unroll
            for (std::uint32_t i = 0; i < 8; ++i)
              out[8 * w + i] = value(code, i, meta);
          }
          return out;
        },
        [&](std::uint32_t d) {
          __builtin_amdgcn_sched_barrier(0);
          v16h out;
#pragma unroll
          for (std::uint32_t n = 0; n < kKeyTile; ++n)
            out[n] = value(
                v[std::size_t{slots[n]} * (kHeadDim / 8) + 2 * d + sub / 8],
                sub % 8, c.v_meta[std::size_t{slots[n]} * kKvGroups + d / 2]);
          return out;
        },
        query, st, first, from, to);
  } else {
    AttendKeys(
        [&](std::uint32_t d) { return Load(c.k + key * kHeadDim + d * 16); },
        [&](std::uint32_t d) {
          __builtin_amdgcn_sched_barrier(0);
          v16h out;
#pragma unroll
          for (std::uint32_t n = 0; n < kKeyTile; ++n)
            out[n] = __builtin_bit_cast(
                _Float16, c.v[std::size_t{slots[n] / kKeyTile} * kTileValues +
                              (d * 16 + sub) * kKeyTile + slots[n] % kKeyTile]);
          return out;
        },
        query, st, first, from, to);
  }
}

/// PartialSharedKernel for the rows of a tree. The tiles before the one that
/// row 0 is in hold the same keys for every row, so the rows share them; each
/// gathers the one or two after them for itself.
template<bool kPacked>
__global__ void __launch_bounds__(kThreads, 2)
    PartialTreeKernel(AttentionArgs a, TreeRows tree,
                      std::uint32_t first_segment, std::uint32_t segments) {
  __shared__ std::uint16_t s_k[2][kKeyTile][kKStride];
  __shared__ std::uint16_t s_v[2][kHeadDim][kVStride];

  const std::uint32_t row_groups = (a.rows + kWaves - 1) / kWaves;
  const std::uint32_t row0 = (blockIdx.x % row_groups) * kWaves;
  const std::uint32_t kv = blockIdx.x / row_groups % a.kv_heads;
  const std::uint32_t index = blockIdx.x / row_groups / a.kv_heads;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t row = row0 + tid / kLanes;
  const bool live = row < a.rows;
  const std::uint32_t start = a.segments.Start(first_segment + index);
  const std::uint32_t end = a.segments.Start(first_segment + index + 1);
  const std::uint32_t position =
      a.first_position + (live ? tree.Depth(row) : 0);
  const std::uint32_t from = max(FirstKey(a, position), start);
  const std::uint32_t to = min(position + 1, end);
  const bool active = live && from < to;

  v16h query[kSlices];
  State st;
  st.top = -INFINITY;
  st.sum = 0.0F;
  const std::uint16_t* q_ptr =
      a.q + ((std::size_t{live ? row : 0} * a.kv_heads + kv) * kShare + sub) *
                kHeadDim;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
    st.values[d] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    query[d] = Load(q_ptr + d * 16);
  }

  // No row's window begins before that of row 0.
  const std::uint32_t own_tile = a.first_position / kKeyTile;
  const std::uint32_t first_tile =
      max(FirstKey(a, a.first_position), start) / kKeyTile;
  const std::uint32_t end_tile = min(own_tile, end / kKeyTile);
  if (first_tile < end_tile) {
    TileLoader<kPacked> loader(a.cache, a.kv_heads, kv, tid);
    loader.Fetch(first_tile);
    loader.Commit(s_k[0], s_v[0]);
    if (first_tile + 1 < end_tile)
      loader.Fetch(first_tile + 1);
    for (std::uint32_t tile = first_tile; tile < end_tile; ++tile) {
      const std::uint32_t stage = (tile - first_tile) & 1U;
      __syncthreads();
      if (tile + 1 < end_tile)
        loader.Commit(s_k[stage ^ 1U], s_v[stage ^ 1U]);
      if (tile + 2 < end_tile)
        loader.Fetch(tile + 2);
      __builtin_amdgcn_sched_barrier(0);
      const std::uint32_t first = tile * kKeyTile;
      if (!active || first >= to || first + kKeyTile <= from)
        continue;
      AttendTile(s_k[stage], s_v[stage], query, &st, first, from, to);
    }
  }
  if (!live)
    return;
  float* const out =
      a.partials + ((std::size_t{row} * a.kv_heads + kv) * segments + index) *
                       kPartialFloats;
  if (!active) {
    if (lane < 16) {
      out[sub] = -INFINITY;
      out[kShare + sub] = 0.0F;
    }
    return;
  }
  for (std::uint32_t first = max(own_tile * kKeyTile, start); first < to;
       first += kKeyTile) {
    if (first + kKeyTile > from)
      AttendPathTile<kPacked>(a.cache, a.kv_heads, kv, a.first_position,
                              tree.path[row], query, &st, first, from, to);
  }
  if (lane < 16) {
    out[sub] = st.top;
    out[kShare + sub] = st.sum;
  }
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l)
      out[kPartialHead + sub * kHeadDim + d * 16 + 2 * l + lane / 16] =
          st.values[d][l];
  }
}

/// One block per (row, kv head); a thread owns 8 components of one head.
__global__ void __launch_bounds__(kThreads)
    MergeKernel(AttentionArgs a, std::uint32_t segments) {
  const std::uint32_t head = threadIdx.x / 16;
  const std::uint32_t dim = threadIdx.x % 16 * 8;
  const float* in =
      a.partials + std::size_t{blockIdx.x} * segments * kPartialFloats;
  float top = -INFINITY;
  for (std::uint32_t s = 0; s < segments; ++s)
    top = fmaxf(top, in[std::size_t{s} * kPartialFloats + head]);
  float sum = 0.0F;
  float value[8] = {};
  for (std::uint32_t s = 0; s < segments; ++s) {
    const float* part = in + std::size_t{s} * kPartialFloats;
    const float part_sum = part[kShare + head];
    if (part_sum == 0.0F)
      continue;
    const float weight = __builtin_amdgcn_exp2f(part[head] - top);
    sum = fmaf(part_sum, weight, sum);
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i)
      value[i] = fmaf(part[kPartialHead + head * kHeadDim + dim + i], weight,
                      value[i]);
  }
  const std::size_t at =
      (std::size_t{blockIdx.x} * kShare + head) * kHeadDim + dim;
#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i)
    a.out[at + i] = value[i] / sum * Sigmoid(a.gate[at + i]);
}

/// One block per row (kv_heads == 2, 4096 dims = 16 groups of 256): merges
/// segments for both KV heads and fuses QuantizeActivationRows in one launch.
__global__ void __launch_bounds__(kThreads)
    MergeQuantizeKernel(AttentionArgs a, std::uint32_t segments) {
  __shared__ float scratch[kWaves];
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t wave = threadIdx.x / kLanes;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t head = wave * 2 + lane / 16;
  const std::uint32_t dim = (lane % 16) * 8;
  float values[2][8];
  float top = 0.0F;
#pragma unroll
  for (std::uint32_t kv = 0; kv < 2; ++kv) {
    const float* in =
        a.partials + std::size_t{row * 2 + kv} * segments * kPartialFloats;
    float best = -INFINITY;
    for (std::uint32_t s = 0; s < segments; ++s)
      best = fmaxf(best, in[std::size_t{s} * kPartialFloats + head]);
    float sum = 0.0F;
    float acc[8] = {};
    for (std::uint32_t s = 0; s < segments; ++s) {
      const float* part = in + std::size_t{s} * kPartialFloats;
      const float part_sum = part[kShare + head];
      if (part_sum == 0.0F)
        continue;
      const float weight = __builtin_amdgcn_exp2f(part[head] - best);
      sum = fmaf(part_sum, weight, sum);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i)
        acc[i] = fmaf(part[kPartialHead + head * kHeadDim + dim + i], weight,
                      acc[i]);
    }
    const std::size_t at =
        (std::size_t{row * 2 + kv} * kShare + head) * kHeadDim + dim;
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const float v = acc[i] / sum * Sigmoid(a.gate[at + i]);
      values[kv][i] = v;
      top = fmaxf(top, fabsf(v));
    }
  }
  const float scale = ActivationScale(BlockMax(top, scratch));
  if (threadIdx.x == 0)
    a.out_act.scale[row] = scale;
  constexpr std::uint32_t kCols = 2 * kShare * kHeadDim;  // 4096
  constexpr std::uint32_t kGroups = kCols / kGroup;       // 16
#pragma unroll
  for (std::uint32_t kv = 0; kv < 2; ++kv)
    StoreActivationGroup(values[kv], scale, kv * kWaves + wave,
                         a.out_act.codes + std::size_t{row} * (kCols / 4),
                         a.out_act.sums + std::size_t{row} * kGroups);
}

/// Block (row group of 8, kv head): all 8 waves share each 16-key K/V tile
/// through double-buffered LDS, reducing global KV reads by 8x during prefill.
template<bool kPacked>
__global__ void __launch_bounds__(kThreads, 2) WholeKernel(AttentionArgs a) {
  __shared__ std::uint16_t s_k[2][kKeyTile][kKStride];
  __shared__ std::uint16_t s_v[2][kHeadDim][kVStride];

  const std::uint32_t row_blocks = (a.rows + kWaves - 1) / kWaves;
  const std::uint32_t row0 = (blockIdx.x % row_blocks) * kWaves;
  const std::uint32_t kv = blockIdx.x / row_blocks;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;
  const std::uint32_t row = row0 + wave;
  const bool live = row < a.rows;

  const std::uint32_t last_row = min(row0 + kWaves - 1, a.rows - 1);
  const std::uint32_t first_tile =
      FirstKey(a, a.first_position + row0) / kKeyTile;
  const std::uint32_t end_tile =
      (a.first_position + last_row + kKeyTile) / kKeyTile;

  const std::uint32_t position = a.first_position + (live ? row : last_row);
  const std::uint32_t from = FirstKey(a, position);
  const std::uint32_t to = position + 1;

  v16h query[kSlices];
  State st;
  st.top = -INFINITY;
  st.sum = 0.0F;
  const std::uint16_t* q_ptr =
      a.q + ((std::size_t{live ? row : 0} * a.kv_heads + kv) * kShare + sub) *
                kHeadDim;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
    st.values[d] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    query[d] = Load(q_ptr + d * 16);
  }

  TileLoader<kPacked> loader(a.cache, a.kv_heads, kv, tid);

  if (first_tile < end_tile) {
    loader.Fetch(first_tile);
    loader.Commit(s_k[0], s_v[0]);
    if (first_tile + 1 < end_tile)
      loader.Fetch(first_tile + 1);
  }

  for (std::uint32_t tile = first_tile; tile < end_tile; ++tile) {
    const std::uint32_t stage = (tile - first_tile) & 1U;
    __syncthreads();
    if (tile + 1 < end_tile)
      loader.Commit(s_k[stage ^ 1U], s_v[stage ^ 1U]);
    if (tile + 2 < end_tile)
      loader.Fetch(tile + 2);
    __builtin_amdgcn_sched_barrier(0);

    const std::uint32_t first = tile * kKeyTile;
    if (!live || first >= to || first + kKeyTile <= from)
      continue;
    AttendTile(s_k[stage], s_v[stage], query, &st, first, from, to);
  }

  if (!live)
    return;
  const std::size_t base =
      ((std::size_t{row} * a.kv_heads + kv) * kShare + sub) * kHeadDim;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l) {
      const std::size_t at = base + d * 16 + 2 * l + half;
      a.out[at] = st.values[d][l] / st.sum * Sigmoid(a.gate[at]);
    }
  }
}

/// Prefill over a packed cache without a window: a block of `kWide` waves, one
/// per row, shares each K/V tile, so a tile is read and expanded once per
/// `kWide` rows. A stage is kWide / 16 tiles, and a thread expands one word of
/// K or of V of one of them. The first `skip` blocks are left out.
template<std::uint32_t kWide>
__global__ void __launch_bounds__(kWide* kLanes, 2)
    WideKernel(AttentionArgs a, std::uint32_t skip) {
  constexpr std::uint32_t kTiles = kWide / 16;
  __shared__ std::uint16_t s_k[2][kTiles][kKeyTile][kKStride];
  __shared__ std::uint16_t s_v[2][kTiles][kHeadDim][kVStride];
  const std::uint32_t row_blocks = (a.rows + kWide - 1) / kWide;
  const std::uint32_t row0 = ((blockIdx.x + skip) % row_blocks) * kWide;
  const std::uint32_t kv = (blockIdx.x + skip) / row_blocks;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;
  const std::uint32_t row = row0 + tid / kLanes;
  const bool live = row < a.rows;
  const std::uint32_t last_row = min(row0 + kWide - 1, a.rows - 1);
  const std::uint32_t end_tile =
      (a.first_position + last_row + kKeyTile) / kKeyTile;
  const std::uint32_t stages = (end_tile + kTiles - 1) / kTiles;
  const std::uint32_t to = a.first_position + (live ? row : last_row) + 1;

  v16h query[kSlices];
  State st;
  st.top = -INFINITY;
  st.sum = 0.0F;
  const std::uint16_t* q_ptr =
      a.q + ((std::size_t{live ? row : 0} * a.kv_heads + kv) * kShare + sub) *
                kHeadDim;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
    st.values[d] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    query[d] = Load(q_ptr + d * 16);
  }

  // This thread's word: values of 8 components of one key.
  const std::uint32_t word = tid % 256;
  const bool is_v = (tid / 256) % 2 != 0;
  const std::uint32_t mine = tid / 512;
  const std::uint32_t slot = word >> 4U;
  const std::uint32_t chunk = word & 15U;
  const std::uint32_t* const codes =
      reinterpret_cast<const std::uint32_t*>(is_v ? a.cache.v : a.cache.k);
  const std::uint32_t* const metas = is_v ? a.cache.v_meta : a.cache.k_meta;
  std::uint32_t code = 0;
  std::uint32_t meta = 0;
  const auto fetch = [&](std::uint32_t stage) {
    const std::size_t tb =
        std::size_t{(stage * kTiles + mine) % a.cache.ring_tiles} * a.kv_heads +
        kv;
    code = codes[tb * 256 + word];
    meta = metas[tb * 64 + (word >> 2U)];
  };
  const auto commit = [&](std::uint32_t at) {
    const float s = Half(static_cast<std::uint16_t>(meta));
    const float o = Half(static_cast<std::uint16_t>(meta >> 16U));
    const auto value = [&](std::uint32_t i) {
      return std::uint32_t{__builtin_bit_cast(
          std::uint16_t,
          SaturateToHalf((static_cast<float>((code >> (4U * i)) & 15U) + o) *
                         s))};
    };
    if (is_v) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t j = i ^ (chunk & 7U);
        s_v[at][mine][chunk * 8 + j][slot] =
            static_cast<std::uint16_t>(value(j));
      }
    } else {
      const v4u four{value(0) | (value(1) << 16), value(2) | (value(3) << 16),
                     value(4) | (value(5) << 16), value(6) | (value(7) << 16)};
      *reinterpret_cast<v4u*>(&s_k[at][mine][slot][chunk * 8]) = four;
    }
  };
  fetch(0);
  commit(0);
  if (stages > 1)
    fetch(1);
  for (std::uint32_t stage = 0; stage < stages; ++stage) {
    const std::uint32_t at = stage & 1U;
    __syncthreads();
    if (stage + 1 < stages)
      commit(at ^ 1U);
    if (stage + 2 < stages)
      fetch(stage + 2);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (std::uint32_t t = 0; t < kTiles; ++t) {
      const std::uint32_t first = (stage * kTiles + t) * kKeyTile;
      if (live && first < to)
        AttendTile(s_k[at][t], s_v[at][t], query, &st, first, 0, to);
    }
  }
  if (!live)
    return;
  const std::size_t base =
      ((std::size_t{row} * a.kv_heads + kv) * kShare + sub) * kHeadDim;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l) {
      const std::size_t to_at = base + d * 16 + 2 * l + half;
      a.out[to_at] = st.values[d][l] / st.sum * Sigmoid(a.gate[to_at]);
    }
  }
}

/// Workgroup processors, each of which holds one block of 32 waves.
std::uint32_t Processors() {
  static const std::uint32_t count = [] {
    int device = 0;
    int processors = 0;
    if (hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetAttribute(&processors,
                              hipDeviceAttributeMultiprocessorCount,
                              device) != hipSuccess)
      processors = 0;
    return static_cast<std::uint32_t>(std::max(processors, 1));
  }();
  return count;
}

}  // namespace

void Attention(const AttentionArgs& a, hipStream_t stream) {
  if (a.rows > kMaxGemvRows) {
    const std::uint32_t row_blocks = (a.rows + kWaves - 1) / kWaves;
    if (a.cache.packed && a.window == 0) {
      // Whole rounds of the largest blocks. Those left over would leave most of
      // the GPU idle, so they run as twice as many of half the size.
      const std::uint32_t blocks = (a.rows + 31) / 32 * a.kv_heads;
      const std::uint32_t whole =
          a.rows % 32 == 0 ? blocks / Processors() * Processors() : blocks;
      if (whole != 0)
        WideKernel<32><<<whole, 32 * kLanes, 0, stream>>>(a, 0);
      if (whole != blocks)
        WideKernel<16>
            <<<2 * (blocks - whole), 16 * kLanes, 0, stream>>>(a, 2 * whole);
    } else if (a.cache.packed)
      WholeKernel<true><<<row_blocks * a.kv_heads, kThreads, 0, stream>>>(a);
    else
      WholeKernel<false><<<row_blocks * a.kv_heads, kThreads, 0, stream>>>(a);
    CheckLaunch("Attention");
    return;
  }
  const std::uint32_t oldest = a.window != 0 && a.first_position + 1 > a.window
                                   ? a.first_position + 1 - a.window
                                   : 0;
  const std::uint32_t first = a.segments.Of(oldest);
  const std::uint32_t segments =
      a.segments.Of(a.first_position + a.rows - 1) - first + 1;
  if (a.cache.packed) {
    const std::uint32_t row_groups = (a.rows + kWaves - 1) / kWaves;
    PartialSharedKernel<true>
        <<<row_groups * a.kv_heads * segments, kThreads, 0, stream>>>(a, first,
                                                                      segments);
  } else if (a.rows > 1) {
    const std::uint32_t row_groups = (a.rows + kWaves - 1) / kWaves;
    PartialSharedKernel<false>
        <<<row_groups * a.kv_heads * segments, kThreads, 0, stream>>>(a, first,
                                                                      segments);
  } else {
    const std::uint32_t tasks = a.rows * a.kv_heads * segments;
    PartialKernel<<<(tasks + kWaves - 1) / kWaves, kThreads, 0, stream>>>(
        a, first, segments);
  }
  CheckLaunch("Attention partials");
  if (a.out_act.codes != nullptr && a.kv_heads == 2) {
    MergeQuantizeKernel<<<a.rows, kThreads, 0, stream>>>(a, segments);
  } else {
    MergeKernel<<<a.rows * a.kv_heads, kThreads, 0, stream>>>(a, segments);
  }
  CheckLaunch("Attention merge");
}

void TreeAttention(const AttentionArgs& a, const TreeRows& tree,
                   hipStream_t stream) {
  if (a.rows != tree.rows)
    throw std::invalid_argument("TreeAttention: another tree");
  const std::uint32_t oldest = a.window != 0 && a.first_position + 1 > a.window
                                   ? a.first_position + 1 - a.window
                                   : 0;
  const std::uint32_t first = a.segments.Of(oldest);
  const std::uint32_t segments =
      a.segments.Of(a.first_position + tree.deepest) - first + 1;
  const std::uint32_t blocks =
      (a.rows + kWaves - 1) / kWaves * a.kv_heads * segments;
  if (a.cache.packed)
    PartialTreeKernel<true>
        <<<blocks, kThreads, 0, stream>>>(a, tree, first, segments);
  else
    PartialTreeKernel<false>
        <<<blocks, kThreads, 0, stream>>>(a, tree, first, segments);
  CheckLaunch("TreeAttention partials");
  if (a.out_act.codes != nullptr && a.kv_heads == 2)
    MergeQuantizeKernel<<<a.rows, kThreads, 0, stream>>>(a, segments);
  else
    MergeKernel<<<a.rows * a.kv_heads, kThreads, 0, stream>>>(a, segments);
  CheckLaunch("TreeAttention merge");
}

std::size_t AttentionPartialFloats(std::uint32_t kv_heads,
                                   std::uint32_t max_keys,
                                   const KeySegments& segments) {
  return std::size_t{kMaxGemvRows} * kv_heads * (segments.Of(max_keys) + 2) *
         kPartialFloats;
}

}  // namespace gufo::models::muse_glimmer::rocm
