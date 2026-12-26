/* SPDX-License-Identifier: GPL-3.0-only
 * Pure C++20 policy and state helpers for GLaDiOS DXMT iOS optimizations:
 *   1. Real GPU timestamp conversion (seconds -> ns, 1 GHz), global queue
 *      monotonicity, history ring, and TimestampDisjoint detection.
 *   2. iOS memory-adaptive RingBumpState tier selection with hysteresis.
 *   3. Strictly guarded MTLStorageModeMemoryless static admission and
 *      render-pass load/store contract verification.
 *   4. Safe StoreActionDontCare / MultisampleResolve dead-store demotion
 *      and DiscardView / DiscardResource whole-view matching.
 *   5. Per-encoder residency mask normalization and delta emission.
 *   6. Compute & Blit encoder merging and UAV overlap concurrency policy.
 *   7. Hot-path D3D11 & encoding-thread state deduplication policy.
 *   8. Dynamic buffer O(1) eligible-reserve trim, direct shared-memory
 *      update admission, pending event-query flush guard, and mutex yield.
 *
 * Kept free of Windows/Metal headers so both DXMT and host-side ASan/UBSan
 * unit tests compile and execute the exact same implementation.
 */
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace dxmt::opt {

// ============================================================================
// 1. Real GPU Timestamp Conversion, Monotonicity & Disjoint Tracker (1 GHz)
// ============================================================================

inline constexpr uint64_t kGpuTimestampFrequencyHz = 1'000'000'000ull;
inline constexpr uint64_t kTimestampDisjointBackstepNs = 10'000'000ull; // 10 ms
inline constexpr size_t kTimestampHistorySize = 512;
inline constexpr double kMaxValidGpuTimeSeconds = 1.8e10; // ~570 years, prevents uint64 overflow

enum class TimestampSamplePoint : uint8_t {
  Start = 0,
  End = 1,
};

struct TimestampConvertResult {
  uint64_t start_ns = 0;
  uint64_t end_ns = 0;
  bool valid = false;
  bool disjoint = false;
};

struct TimestampDisjointResult {
  uint64_t frequency = kGpuTimestampFrequencyHz;
  bool disjoint = false;
};

inline TimestampConvertResult
ConvertGpuSecondsPairToNs(double start_sec, double end_sec) noexcept {
  TimestampConvertResult out{};
  if (!std::isfinite(start_sec) || !std::isfinite(end_sec))
    return out;
  if (start_sec < 0.0 || end_sec < 0.0)
    return out;
  if (start_sec >= kMaxValidGpuTimeSeconds || end_sec >= kMaxValidGpuTimeSeconds)
    return out;
  // Empty/unexecuted command buffers report 0.0 for both start and end.
  if (end_sec <= 0.0 && start_sec <= 0.0)
    return out;

  double s = start_sec;
  double e = end_sec;
  if (s <= 0.0 && e > 0.0) {
    s = e;
  } else if (e <= 0.0 && s > 0.0) {
    e = s;
    out.disjoint = true;
  } else if (e < s) {
    e = s;
    out.disjoint = true;
  }

  out.start_ns = static_cast<uint64_t>(s * 1e9 + 0.5);
  out.end_ns = static_cast<uint64_t>(e * 1e9 + 0.5);
  if (out.end_ns < out.start_ns)
    out.end_ns = out.start_ns;
  out.valid = true;
  return out;
}

class GpuTimestampTracker {
public:
  struct Entry {
    uint64_t seq_id = 0;
    uint64_t start_ns = 0;
    uint64_t end_ns = 0;
    uint32_t disjoint_epoch = 0;
    bool valid = false;
    bool disjoint = false;
  };

  void
  RecordChunk(uint64_t seq_id, double start_sec, double end_sec, bool ctl_ok, bool device_error) noexcept {
    Entry entry{};
    entry.seq_id = seq_id;

    bool chunk_disjoint = device_error;
    if (ctl_ok) {
      auto conv = ConvertGpuSecondsPairToNs(start_sec, end_sec);
      if (conv.valid) {
        if (conv.disjoint)
          chunk_disjoint = true;

        // Detect large backward clock jump (e.g. suspend/resume or driver reset).
        if (has_valid_sample_ && conv.end_ns + kTimestampDisjointBackstepNs < last_end_ns_) {
          chunk_disjoint = true;
        }

        // Enforce non-decreasing global queue timestamps so unsigned (t1 - t0)
        // never underflows across overlapping or adjacent command buffers.
        uint64_t mono_start = conv.start_ns;
        if (has_valid_sample_ && mono_start < last_end_ns_)
          mono_start = last_end_ns_;
        uint64_t mono_end = conv.end_ns;
        if (mono_end < mono_start)
          mono_end = mono_start;

        entry.start_ns = mono_start;
        entry.end_ns = mono_end;
        entry.valid = true;
        last_start_ns_ = mono_start;
        last_end_ns_ = mono_end;
        has_valid_sample_ = true;
      } else {
        entry.start_ns = last_end_ns_;
        entry.end_ns = last_end_ns_;
        entry.valid = false;
      }
    } else {
      entry.start_ns = last_end_ns_;
      entry.end_ns = last_end_ns_;
      entry.valid = false;
    }

    if (chunk_disjoint)
      ++disjoint_epoch_;
    entry.disjoint = chunk_disjoint;
    entry.disjoint_epoch = disjoint_epoch_;

    ring_[seq_id & (kTimestampHistorySize - 1)] = entry;
    if (seq_id > latest_recorded_seq_)
      latest_recorded_seq_ = seq_id;
  }

  // Returns true if the exact seq_id had a valid GPU timestamp; otherwise fills
  // out_ns with the safest monotonic fallback (last_end_ns_ or 0).
  bool
  QueryTimestamp(uint64_t seq_id, TimestampSamplePoint point, uint64_t &out_ns) const noexcept {
    if (seq_id == 0) {
      out_ns = has_valid_sample_ ? last_end_ns_ : 0;
      return false;
    }
    const Entry &e = ring_[seq_id & (kTimestampHistorySize - 1)];
    if (e.seq_id == seq_id) {
      if (e.valid) {
        out_ns = (point == TimestampSamplePoint::Start) ? e.start_ns : e.end_ns;
        return true;
      }
      out_ns = has_valid_sample_ ? e.end_ns : 0;
      return false;
    }
    out_ns = has_valid_sample_ ? last_end_ns_ : 0;
    return false;
  }

  TimestampDisjointResult
  QueryDisjoint(uint64_t begin_seq_id, uint64_t end_seq_id, bool device_error) const noexcept {
    TimestampDisjointResult res{kGpuTimestampFrequencyHz, device_error};
    if (res.disjoint)
      return res;
    if (end_seq_id == 0)
      return res;
    if (begin_seq_id == 0 || begin_seq_id > end_seq_id)
      begin_seq_id = end_seq_id;

    // If the bracket fell off the history ring, report disjoint if any disjoint
    // epoch has occurred at all (conservative), otherwise check every chunk.
    if (end_seq_id - begin_seq_id >= kTimestampHistorySize ||
        (latest_recorded_seq_ > begin_seq_id && latest_recorded_seq_ - begin_seq_id >= kTimestampHistorySize)) {
      res.disjoint = (disjoint_epoch_ != 0);
      return res;
    }

    for (uint64_t seq = begin_seq_id; seq <= end_seq_id; ++seq) {
      const Entry &e = ring_[seq & (kTimestampHistorySize - 1)];
      if (e.seq_id == seq && e.disjoint) {
        res.disjoint = true;
        return res;
      }
    }
    return res;
  }

  uint64_t LatestTimestampNs() const noexcept { return has_valid_sample_ ? last_end_ns_ : 0; }
  uint32_t DisjointEpoch() const noexcept { return disjoint_epoch_; }
  bool HasValidSample() const noexcept { return has_valid_sample_; }

private:
  std::array<Entry, kTimestampHistorySize> ring_{};
  uint64_t latest_recorded_seq_ = 0;
  uint64_t last_start_ns_ = 0;
  uint64_t last_end_ns_ = 0;
  uint32_t disjoint_epoch_ = 0;
  bool has_valid_sample_ = false;
};

// ============================================================================
// 2. iOS Memory-Adaptive RingBumpState Policy
// ============================================================================

enum class RingMemoryTier : uint8_t {
  High = 0,   // >= 2048 MB headroom (or unmeasured)
  Medium = 1, // 1024..2047 MB headroom
  Low = 2,    // < 1024 MB headroom (including valid 0 MB)
};

inline constexpr size_t kRingBlockHigh64 = 16u * 1024u * 1024u;  // 16 MB
inline constexpr size_t kRingBlockMedium = 8u * 1024u * 1024u;   // 8 MB
inline constexpr size_t kRingBlockLow = 4u * 1024u * 1024u;      // 4 MB

inline constexpr size_t kRingLifetimeUpstream = 300;
inline constexpr size_t kRingLifetimeHigh = 120;
inline constexpr size_t kRingLifetimeMedium = 60;
inline constexpr size_t kRingLifetimeLow = 30;

inline constexpr int64_t kRingEnterMediumMB = 2048;
inline constexpr int64_t kRingExitMediumMB = 2304; // +256 MB hysteresis
inline constexpr int64_t kRingEnterLowMB = 1024;
inline constexpr int64_t kRingExitLowMB = 1280; // +256 MB hysteresis

inline constexpr RingMemoryTier
NextRingMemoryTier(RingMemoryTier current, int64_t headroom_mb) noexcept {
  if (headroom_mb < 0)
    return RingMemoryTier::High;
  if (headroom_mb < kRingEnterLowMB)
    return RingMemoryTier::Low;
  if (headroom_mb >= kRingExitMediumMB)
    return RingMemoryTier::High;

  switch (current) {
  case RingMemoryTier::High:
    return (headroom_mb < kRingEnterMediumMB) ? RingMemoryTier::Medium : RingMemoryTier::High;
  case RingMemoryTier::Medium:
    return RingMemoryTier::Medium;
  case RingMemoryTier::Low:
    return (headroom_mb >= kRingExitLowMB) ? RingMemoryTier::Medium : RingMemoryTier::Low;
  }
  return RingMemoryTier::High;
}

inline constexpr size_t
EffectiveRingBlockSize(
    size_t natural_size, RingMemoryTier tier, bool small_rings_override, bool adaptive_enabled, bool is_ios_64bit
) noexcept {
  if (small_rings_override)
    return natural_size > kRingBlockLow ? kRingBlockLow : natural_size;
  if (!adaptive_enabled)
    return natural_size;

  size_t cap = natural_size;
  switch (tier) {
  case RingMemoryTier::High:
    cap = is_ios_64bit ? kRingBlockHigh64 : natural_size;
    break;
  case RingMemoryTier::Medium:
    cap = kRingBlockMedium;
    break;
  case RingMemoryTier::Low:
    cap = kRingBlockLow;
    break;
  }
  return natural_size > cap ? cap : natural_size;
}

inline constexpr size_t
EffectiveRingBlockLifetime(RingMemoryTier tier, bool adaptive_enabled) noexcept {
  if (!adaptive_enabled)
    return kRingLifetimeUpstream;
  switch (tier) {
  case RingMemoryTier::High:
    return kRingLifetimeHigh;
  case RingMemoryTier::Medium:
    return kRingLifetimeMedium;
  case RingMemoryTier::Low:
    return kRingLifetimeLow;
  }
  return kRingLifetimeHigh;
}

inline constexpr bool
AllowReusableOversize(RingMemoryTier tier, bool adaptive_enabled) noexcept {
  return !(adaptive_enabled && tier == RingMemoryTier::Low);
}

// ============================================================================
// 3. Strictly Guarded MTLStorageModeMemoryless Admission & Pass Contract
// ============================================================================

inline constexpr uint32_t kBindShaderResource = 0x8u;
inline constexpr uint32_t kBindRenderTarget = 0x20u;
inline constexpr uint32_t kBindDepthStencil = 0x40u;
inline constexpr uint32_t kBindUnorderedAccess = 0x80u;
inline constexpr uint32_t kMetalUsageRenderTargetOnly = 0x4u; // WMTTextureUsageRenderTarget

enum class AttachmentLoad : uint8_t {
  DontCare = 0, // WMTLoadActionDontCare
  Load = 1,     // WMTLoadActionLoad
  Clear = 2,    // WMTLoadActionClear
};

enum class AttachmentStore : uint8_t {
  DontCare = 0,                   // WMTStoreActionDontCare
  Store = 1,                      // WMTStoreActionStore
  MultisampleResolve = 2,         // WMTStoreActionMultisampleResolve
  StoreAndMultisampleResolve = 3, // WMTStoreActionStoreAndMultisampleResolve
  Unknown = 4,                    // WMTStoreActionUnknown
};

struct MemorylessCandidateInput {
  bool is_ios = false;
  bool supports_apple_tbdr = false;
  bool enabled = false;
  bool is_texture_2d = false;
  bool is_default_usage = false;
  bool has_initial_data = false;
  uint32_t bind_flags = 0;
  uint32_t cpu_access_flags = 0;
  uint32_t misc_flags = 0;
  uint32_t mip_levels = 0;
  uint32_t array_size = 0;
  uint32_t sample_count = 0;
  uint32_t metal_usage = 0;
};

inline constexpr bool
IsMemorylessCandidate(const MemorylessCandidateInput &in) noexcept {
  if (!in.is_ios || !in.supports_apple_tbdr || !in.enabled)
    return false;
  if (!in.is_texture_2d || !in.is_default_usage || in.has_initial_data)
    return false;
  if (in.cpu_access_flags != 0 || in.misc_flags != 0)
    return false;
  if (in.mip_levels != 1 || in.array_size != 1 || in.sample_count == 0)
    return false;
  // Never admit textures that can be sampled, written by compute/UAV, or
  // format-reinterpreted via PixelFormatView.
  if (in.metal_usage != kMetalUsageRenderTargetOnly)
    return false;
  if (in.bind_flags & (kBindShaderResource | kBindUnorderedAccess))
    return false;

  const bool pure_dsv = (in.bind_flags == kBindDepthStencil);
  const bool pure_msaa_rt = (in.bind_flags == kBindRenderTarget && in.sample_count > 1);
  return pure_dsv || pure_msaa_rt;
}

inline constexpr bool
ValidateMemorylessRenderPassUsage(AttachmentLoad load, AttachmentStore store, bool has_resolve_target) noexcept {
  if (load == AttachmentLoad::Load)
    return false;
  if (store == AttachmentStore::DontCare)
    return true;
  if (store == AttachmentStore::MultisampleResolve && has_resolve_target)
    return true;
  return false;
}

inline constexpr bool
NeedsZeroInitOnMaterialize(AttachmentLoad first_load, bool first_is_non_render_read) noexcept {
  return first_is_non_render_read || first_load == AttachmentLoad::Load;
}

// ============================================================================
// 4. Safe StoreActionDontCare & Discard Policy
// ============================================================================

inline constexpr bool
IsFullViewDiscard(
    uint32_t num_rects, int32_t left, int32_t top, int32_t right, int32_t bottom, uint32_t width, uint32_t height
) noexcept {
  if (num_rects == 0)
    return true;
  if (num_rects > 1 || width == 0 || height == 0)
    return false;
  if (left != 0 || top != 0 || right < 0 || bottom < 0)
    return false;
  return static_cast<uint32_t>(right) >= width && static_cast<uint32_t>(bottom) >= height;
}

inline constexpr AttachmentStore
DemoteStoreActionOnOverwrite(AttachmentStore current, bool has_resolve_target) noexcept {
  switch (current) {
  case AttachmentStore::Store:
    return AttachmentStore::DontCare;
  case AttachmentStore::StoreAndMultisampleResolve:
    return has_resolve_target ? AttachmentStore::MultisampleResolve : AttachmentStore::DontCare;
  case AttachmentStore::DontCare:
  case AttachmentStore::MultisampleResolve:
  case AttachmentStore::Unknown:
    return current;
  }
  return current;
}

inline constexpr bool
CanDemoteRenderStoreToRenderClear(
    bool same_attachment, bool same_subresource, bool same_dimensions, AttachmentLoad next_load, bool next_readonly
) noexcept {
  return same_attachment && same_subresource && same_dimensions && next_load == AttachmentLoad::Clear && !next_readonly;
}

inline constexpr bool
CanDemoteRenderLoadAfterDiscard(bool attachment_matches, AttachmentLoad load, bool readonly) noexcept {
  return attachment_matches && load == AttachmentLoad::Load && !readonly;
}

// ============================================================================
// 5. Per-Encoder Residency Normalization & Delta Emission
// ============================================================================

inline constexpr uint32_t kResVertexRead = 1u << 0;
inline constexpr uint32_t kResVertexWrite = 1u << 1;
inline constexpr uint32_t kResFragmentRead = 1u << 2;
inline constexpr uint32_t kResFragmentWrite = 1u << 3;
inline constexpr uint32_t kResObjectRead = 1u << 4;
inline constexpr uint32_t kResObjectWrite = 1u << 5;
inline constexpr uint32_t kResMeshRead = 1u << 6;
inline constexpr uint32_t kResMeshWrite = 1u << 7;
inline constexpr uint32_t kResMeshGsRead = 1u << 8;
inline constexpr uint32_t kResMeshGsWrite = 1u << 9;
inline constexpr uint32_t kResObjectGsRead = 1u << 10;
inline constexpr uint32_t kResObjectGsWrite = 1u << 11;
inline constexpr uint32_t kResAllRead =
    kResVertexRead | kResFragmentRead | kResObjectRead | kResMeshRead | kResMeshGsRead | kResObjectGsRead;
inline constexpr uint32_t kResAllWrite =
    kResVertexWrite | kResFragmentWrite | kResObjectWrite | kResMeshWrite | kResMeshGsWrite | kResObjectGsWrite;

inline constexpr uint32_t
NormalizeResidencyMask(uint32_t mask, bool is_compute) noexcept {
  if (is_compute) {
    uint32_t out = 0;
    if (mask & kResAllRead)
      out |= kResVertexRead;
    if (mask & kResAllWrite)
      out |= kResVertexWrite;
    return out;
  }
  // Fold Metal-equivalent GS object/mesh stage aliases into canonical bits so
  // switching between TS and GS within one render encoder does not emit
  // duplicate useResource commands with identical (usage, stages).
  uint32_t out = mask & ~(kResMeshGsRead | kResMeshGsWrite | kResObjectGsRead | kResObjectGsWrite);
  if (mask & kResObjectGsRead)
    out |= kResObjectRead;
  if (mask & kResObjectGsWrite)
    out |= kResObjectWrite;
  if (mask & kResMeshGsRead)
    out |= kResMeshRead;
  if (mask & kResMeshGsWrite)
    out |= kResMeshWrite;
  return out;
}

inline constexpr bool
CheckResidencyDelta(
    uint64_t &last_encoder_id, uint32_t &last_mask, uint64_t encoder_id, uint32_t &requested, bool is_compute
) noexcept {
  const uint32_t norm = NormalizeResidencyMask(requested, is_compute);
  if (norm == 0)
    return false;
  if (encoder_id > last_encoder_id) {
    last_encoder_id = encoder_id;
    last_mask = norm;
    requested = norm;
    return true;
  }
  if (encoder_id == last_encoder_id) {
    if ((last_mask & norm) == norm)
      return false;
    const uint32_t merged = last_mask | norm;
    const bool had_write = (last_mask & kResAllWrite) != 0;
    const bool now_write = (merged & kResAllWrite) != 0;
    const uint32_t delta = norm & ~last_mask;
    last_mask = merged;
    // For read-only stage expansion (e.g. VertexRead -> FragmentRead), emit only
    // the newly added stage(s). When upgrading usage to include Write or for
    // compute encoders, emit the full merged mask so Metal sees full usage.
    requested = (!is_compute && !now_write && !had_write && delta != 0) ? delta : merged;
    return true;
  }
  return false;
}

// ============================================================================
// 6. Compute & Blit Encoder Merging and UAV Overlap Concurrency Policy
// ============================================================================

inline constexpr bool
CanMergeComputeEncoders(
    bool merge_enabled, bool former_concurrent, bool latter_concurrent, bool has_dependency
) noexcept {
  if (!merge_enabled)
    return false;
  if (former_concurrent != latter_concurrent)
    return false;
  // Two concurrent compute encoders with a data dependency MUST keep an encoder
  // boundary between them so Metal enforces the required UAV barrier.
  // Two serial compute encoders (MTLDispatchTypeSerial) execute dispatches
  // sequentially in submission order, so merging preserves RAW/WAW/WAR order.
  if (former_concurrent && has_dependency)
    return false;
  return true;
}

inline constexpr bool
CanMergeBlitEncoders(bool merge_enabled) noexcept {
  return merge_enabled;
}

inline constexpr bool
ShouldSplitComputeForUavOverlap(uint32_t prev_depth, uint32_t next_depth, bool in_compute_encoder) noexcept {
  if (!in_compute_encoder)
    return false;
  return (prev_depth == 0 && next_depth > 0) || (prev_depth > 0 && next_depth == 0);
}

inline constexpr bool
NeedsComputeArgbufRebind(uint64_t former_tail_argbuf, uint64_t latter_head_argbuf) noexcept {
  return latter_head_argbuf != 0 && former_tail_argbuf != latter_head_argbuf;
}

inline constexpr bool
ShouldStayInComputeOnClearUav(bool merge_enabled, uint32_t uav_overlap_depth, bool promote_flush) noexcept {
  return merge_enabled && uav_overlap_depth == 0 && !promote_flush;
}

// ============================================================================
// 7. Hot-Path D3D11 & Encoding-Thread State Deduplication Policy
// ============================================================================

inline constexpr bool
Float4BitsEqual(const float a[4], const float b[4]) noexcept {
  return std::bit_cast<uint32_t>(a[0]) == std::bit_cast<uint32_t>(b[0]) &&
         std::bit_cast<uint32_t>(a[1]) == std::bit_cast<uint32_t>(b[1]) &&
         std::bit_cast<uint32_t>(a[2]) == std::bit_cast<uint32_t>(b[2]) &&
         std::bit_cast<uint32_t>(a[3]) == std::bit_cast<uint32_t>(b[3]);
}

inline constexpr bool
ShouldInvalidateTopologyPipeline(
    bool dedup_enabled, uint32_t old_topo_class, uint32_t new_topo_class, bool has_gs, bool has_hs
) noexcept {
  if (!dedup_enabled || has_gs || has_hs)
    return true;
  return old_topo_class != new_topo_class;
}

inline constexpr bool
ShouldDirtyDepthStencilState(
    bool dedup_enabled, const void *old_eff_dss, const void *new_eff_dss, uint32_t old_stencil_ref,
    uint32_t new_stencil_ref, bool &only_stencil_ref_changed
) noexcept {
  only_stencil_ref_changed = false;
  if (!dedup_enabled)
    return true;
  if (old_eff_dss != new_eff_dss)
    return true;
  if (old_stencil_ref != new_stencil_ref) {
    only_stencil_ref_changed = true;
    return false;
  }
  return false;
}

inline constexpr bool
ShouldDirtyBlendFactor(bool dedup_enabled, const float old_rgba[4], const float new_rgba[4]) noexcept {
  if (!dedup_enabled)
    return true;
  return !Float4BitsEqual(old_rgba, new_rgba);
}

inline constexpr bool
ShouldEmitVertexBufferOffset(
    bool dedup_enabled, uint32_t old_stride, uint32_t new_stride, uint32_t old_offset, uint32_t new_offset
) noexcept {
  if (!dedup_enabled)
    return true;
  return old_stride != new_stride || old_offset != new_offset;
}

inline constexpr bool
ShouldEmitConstantBufferRange(
    bool dedup_enabled, uint32_t old_first, uint32_t new_first, uint32_t old_num, uint32_t new_num,
    bool &offset_changed
) noexcept {
  if (!dedup_enabled) {
    offset_changed = true;
    return true;
  }
  offset_changed = (old_first != new_first);
  return offset_changed || (old_num != new_num);
}

class EncoderStateDedupCache {
public:
  void
  ResetRender() noexcept {
    render_pso_valid_ = false;
    render_pso_ = 0;
    dsso_valid_ = false;
    dsso_ = 0;
    blend_valid_ = false;
    blend_bits_ = {};
    stencil_valid_ = false;
    stencil_ref_ = 0;
  }

  void
  ResetCompute() noexcept {
    compute_pso_valid_ = false;
    compute_pso_ = 0;
    tg_w_ = tg_h_ = tg_d_ = 0;
  }

  void
  InvalidateRenderPso() noexcept {
    render_pso_valid_ = false;
    render_pso_ = 0;
  }

  void
  InvalidateDepthStencil() noexcept {
    dsso_valid_ = false;
    dsso_ = 0;
    stencil_valid_ = false;
  }

  void
  InvalidateComputePso() noexcept {
    compute_pso_valid_ = false;
    compute_pso_ = 0;
  }

  bool
  ShouldEmitRenderPso(bool enabled, uint64_t pso) noexcept {
    if (!enabled) {
      render_pso_ = pso;
      render_pso_valid_ = true;
      return true;
    }
    if (render_pso_valid_ && render_pso_ == pso)
      return false;
    render_pso_ = pso;
    render_pso_valid_ = true;
    return true;
  }

  bool
  ShouldEmitComputePso(bool enabled, uint64_t pso, uint64_t tg_w, uint64_t tg_h, uint64_t tg_d) noexcept {
    if (!enabled) {
      compute_pso_ = pso;
      tg_w_ = tg_w;
      tg_h_ = tg_h;
      tg_d_ = tg_d;
      compute_pso_valid_ = true;
      return true;
    }
    if (compute_pso_valid_ && compute_pso_ == pso && tg_w_ == tg_w && tg_h_ == tg_h && tg_d_ == tg_d)
      return false;
    compute_pso_ = pso;
    tg_w_ = tg_w;
    tg_h_ = tg_h;
    tg_d_ = tg_d;
    compute_pso_valid_ = true;
    return true;
  }

  bool
  ShouldEmitDepthStencil(bool enabled, uint64_t dsso, uint32_t stencil_ref) noexcept {
    if (!enabled) {
      dsso_ = dsso;
      dsso_valid_ = true;
      stencil_ref_ = stencil_ref;
      stencil_valid_ = true;
      return true;
    }
    if (dsso_valid_ && dsso_ == dsso && stencil_valid_ && stencil_ref_ == stencil_ref)
      return false;
    dsso_ = dsso;
    dsso_valid_ = true;
    stencil_ref_ = stencil_ref;
    stencil_valid_ = true;
    return true;
  }

  bool
  ShouldEmitBlendFactorAndStencilRef(bool enabled, const float rgba[4], uint32_t stencil_ref) noexcept {
    const std::array<uint32_t, 4> bits = {
        std::bit_cast<uint32_t>(rgba[0]),
        std::bit_cast<uint32_t>(rgba[1]),
        std::bit_cast<uint32_t>(rgba[2]),
        std::bit_cast<uint32_t>(rgba[3]),
    };
    if (!enabled) {
      blend_bits_ = bits;
      blend_valid_ = true;
      stencil_ref_ = stencil_ref;
      stencil_valid_ = true;
      return true;
    }
    if (blend_valid_ && blend_bits_ == bits && stencil_valid_ && stencil_ref_ == stencil_ref)
      return false;
    blend_bits_ = bits;
    blend_valid_ = true;
    stencil_ref_ = stencil_ref;
    stencil_valid_ = true;
    return true;
  }

private:
  uint64_t render_pso_ = 0;
  uint64_t dsso_ = 0;
  std::array<uint32_t, 4> blend_bits_{};
  uint32_t stencil_ref_ = 0;
  bool render_pso_valid_ = false;
  bool dsso_valid_ = false;
  bool blend_valid_ = false;
  bool stencil_valid_ = false;

  uint64_t compute_pso_ = 0;
  uint64_t tg_w_ = 0;
  uint64_t tg_h_ = 0;
  uint64_t tg_d_ = 0;
  bool compute_pso_valid_ = false;
};

// ============================================================================
// 8. Dynamic Buffer O(1) Trim, Direct Shared Update, Query Flush & Mutex Yield
// ============================================================================

inline constexpr size_t kDynamicKeepEligibleDefault = 64;
inline constexpr uint32_t kDeviceMutexSpinBeforeYield = 64;

// Given a FIFO ordered by non-decreasing will_free_at, compute how many front
// entries are strictly surplus beyond `keep_reserve` eligible entries (where
// eligible means will_free_at <= coherent_seq_id) in O(dropped) instead of O(N).
template <typename GetWillFreeAt>
inline size_t
ComputeDynamicTrimCount(
    size_t fifo_size, size_t keep_reserve, GetWillFreeAt &&will_free_at, uint64_t coherent_seq_id
) noexcept {
  size_t drop = 0;
  while (fifo_size - drop > keep_reserve) {
    // Check both the candidate to pop (`drop`) and the `keep_reserve`-th
    // remaining element (`drop + keep_reserve`): if both are <= coherent, at
    // least `keep_reserve + 1` entries are eligible, so popping `drop` leaves
    // at least `keep_reserve` eligible entries and NEVER pops a fenced entry.
    if (will_free_at(drop) > coherent_seq_id)
      break;
    if (will_free_at(drop + keep_reserve) > coherent_seq_id)
      break;
    ++drop;
  }
  return drop;
}

// A pending event/timestamp query only benefits from Flush() when the chunk
// holding its signalEvent has not yet been committed (current_seq <= issue_chunk).
// Flushing a strictly newer chunk splits unrelated later work and adds lock
// contention without speeding up the already-committed query chunk.
inline constexpr bool
ShouldFlushForPendingEventQuery(uint64_t current_seq_id, uint64_t issue_chunk_id, bool do_not_flush) noexcept {
  if (do_not_flush)
    return false;
  if (issue_chunk_id == 0)
    return true;
  return current_seq_id <= issue_chunk_id;
}

inline constexpr bool
CanDirectSharedBufferUpdate(
    bool is_ios, bool is_remote_metal, bool opt_enabled, bool has_mapped_memory, bool is_gpu_managed
) noexcept {
  if (!has_mapped_memory)
    return false;
  if (!is_gpu_managed)
    return true;
  return is_ios && !is_remote_metal && opt_enabled;
}

inline constexpr bool
CanDirectSharedStagingCopy(
    bool is_ios, bool is_remote_metal, bool opt_enabled, bool has_cpu_mapping
) noexcept {
  return is_ios && !is_remote_metal && opt_enabled && has_cpu_mapping;
}

inline constexpr bool
ShouldYieldSpinLock(uint32_t spin_iter) noexcept {
  return spin_iter >= kDeviceMutexSpinBeforeYield;
}

// ============================================================================
// 9. iOS Memory-Pressure Budgets, TrimMemory(tier) & Default Resource Policies
// ============================================================================

enum class MemoryPressureTier : uint8_t {
  Normal = 0,   // op 40 tier 0
  Warn = 1,     // op 40 tier 1
  Critical = 2, // op 40 tier 2
  Terminal = 3, // op 40 tier 3
};

inline constexpr uint32_t kDefaultPressurePollInterval = 60;

inline constexpr size_t kStagingBudgetDesktopMB = 256;
inline constexpr size_t kStagingBudgetIosHighMB = 128;
inline constexpr size_t kStagingBudgetIosLowMB = 64;

inline constexpr size_t kRefillBudgetDesktopBytes = size_t(192) << 20;
inline constexpr size_t kRefillBudgetIosBytes = size_t(64) << 20;
inline constexpr size_t kRefillBudgetIosCriticalBytes = size_t(32) << 20;

inline constexpr size_t kDynamicLinearTexHighWaterNormal = 8;
inline constexpr size_t kDynamicLinearTexHighWaterWarn = 2;
inline constexpr size_t kDynamicLinearTexHighWaterCritical = 0;

inline constexpr size_t kDynamicBufferTrimKeepNormal = kDynamicKeepEligibleDefault;
inline constexpr size_t kDynamicBufferTrimKeepWarn = 8;
inline constexpr size_t kDynamicBufferTrimKeepCritical = 0;

inline constexpr bool
DefaultTypelessCompressionEnabled() noexcept {
  return true;
}

inline constexpr bool
ShouldDropTypelessPfv(
    bool compression_enabled, bool always_pfv, bool is_depth_or_stencil_planar, bool is_bc
) noexcept {
  return compression_enabled && !always_pfv && !is_depth_or_stencil_planar && !is_bc;
}

inline constexpr bool
DefaultKeepShaderIR() noexcept {
  return false;
}

inline constexpr MemoryPressureTier
ClampMemoryPressureTier(uint64_t raw_tier) noexcept {
  if (raw_tier >= 3u)
    return MemoryPressureTier::Terminal;
  return static_cast<MemoryPressureTier>(raw_tier);
}

inline constexpr bool
ShouldPollMemoryPressure(uint64_t tick, uint32_t interval) noexcept {
  return interval > 0u && (tick % interval) == 0u;
}

inline constexpr size_t
EffectiveStagingRenameBudgetMB(bool is_ios, RingMemoryTier tier, int env_override_mb) noexcept {
  if (env_override_mb >= 0)
    return static_cast<size_t>(env_override_mb);
  if (!is_ios)
    return kStagingBudgetDesktopMB;
  return (tier == RingMemoryTier::High) ? kStagingBudgetIosHighMB : kStagingBudgetIosLowMB;
}

inline constexpr size_t
EffectiveRefillBudgetBytes(bool is_ios, MemoryPressureTier pressure, int env_override_mb) noexcept {
  if (env_override_mb >= 0)
    return static_cast<size_t>(env_override_mb) << 20;
  if (!is_ios)
    return kRefillBudgetDesktopBytes;
  if (pressure >= MemoryPressureTier::Critical)
    return kRefillBudgetIosCriticalBytes;
  return kRefillBudgetIosBytes;
}

inline constexpr size_t
DynamicLinearTexHighWater(MemoryPressureTier pressure) noexcept {
  switch (pressure) {
  case MemoryPressureTier::Normal:
    return kDynamicLinearTexHighWaterNormal;
  case MemoryPressureTier::Warn:
    return kDynamicLinearTexHighWaterWarn;
  case MemoryPressureTier::Critical:
  case MemoryPressureTier::Terminal:
    return kDynamicLinearTexHighWaterCritical;
  }
  return kDynamicLinearTexHighWaterNormal;
}

inline constexpr size_t
DynamicBufferTrimKeepForPressure(MemoryPressureTier pressure) noexcept {
  switch (pressure) {
  case MemoryPressureTier::Normal:
    return kDynamicBufferTrimKeepNormal;
  case MemoryPressureTier::Warn:
    return kDynamicBufferTrimKeepWarn;
  case MemoryPressureTier::Critical:
  case MemoryPressureTier::Terminal:
    return kDynamicBufferTrimKeepCritical;
  }
  return kDynamicBufferTrimKeepNormal;
}

// Hard safety invariant: NEVER evict a ring block whose last_used_seq_id > coherent_id.
inline constexpr bool
ShouldEvictRingBlockOnTrim(uint64_t block_last_used, uint64_t coherent_id, MemoryPressureTier pressure) noexcept {
  if (pressure < MemoryPressureTier::Warn)
    return false;
  return block_last_used <= coherent_id;
}

inline constexpr bool
ShouldShrinkStagingEntry(
    uint64_t entry_will_free_at, uint64_t coherent_id, uint64_t spare_bytes, uint64_t budget_bytes,
    MemoryPressureTier pressure
) noexcept {
  if (entry_will_free_at > coherent_id)
    return false;
  if (pressure >= MemoryPressureTier::Critical)
    return true;
  if (pressure == MemoryPressureTier::Warn)
    return spare_bytes > budget_bytes || budget_bytes == 0;
  return false;
}

// ============================================================================
// 10. Vectorized Clear Dispatch & MSAA Resolve Store-Action Policy
// ============================================================================

inline constexpr uint64_t
ClearBufferVectorDispatchCount(uint64_t elements_uint) noexcept {
  return (elements_uint / 4u) + ((elements_uint & 3u) != 0u ? 1u : 0u);
}

inline constexpr bool
CanUseVectorUint4Store(uintptr_t ptr_addr, uint32_t offset_elems, uint32_t total_elems) noexcept {
  return (offset_elems + 4u <= total_elems) && ((ptr_addr & 15u) == 0u);
}

inline constexpr AttachmentStore
ResolveStoreAction(bool opt_enabled, bool src_is_memoryless, bool src_dead_after) noexcept {
  if (src_is_memoryless)
    return AttachmentStore::MultisampleResolve;
  if (opt_enabled && src_dead_after)
    return AttachmentStore::MultisampleResolve;
  return AttachmentStore::StoreAndMultisampleResolve;
}

// ============================================================================
// 11. Wave 7: cs_clear_buffer_uint Alignment Plan, Render->Resolve Fusion,
//             and Direct/Strip BC Software Decode Guards
// ============================================================================

struct ClearBufferUintPlan {
  uint32_t lead_elems = 0;      // [0, lead_elems) scalar prologue
  uint32_t vec4_count = 0;      // [lead_elems, lead_elems + 4*vec4_count) aligned uint4 stores
  uint32_t tail_start = 0;      // [tail_start, size) scalar epilogue
  uint32_t dispatch_count = 0;  // total threads dispatched (ceil(size / 4))
  bool aligned_fast_path = false;
};

inline constexpr ClearBufferUintPlan
ComputeClearBufferUintPlan(uintptr_t ptr_addr, uint32_t size) noexcept {
  ClearBufferUintPlan plan{};
  if (size == 0u)
    return plan;
  plan.dispatch_count = static_cast<uint32_t>(ClearBufferVectorDispatchCount(size));
  if ((ptr_addr & 3u) != 0u) {
    // Defensive fallback if pointer is not even 4-byte aligned.
    plan.aligned_fast_path = false;
    plan.tail_start = 0u;
    return plan;
  }
  const uint32_t raw_lead = (4u - static_cast<uint32_t>((ptr_addr >> 2) & 3u)) & 3u;
  plan.lead_elems = (raw_lead < size) ? raw_lead : size;
  const uint32_t rem = size - plan.lead_elems;
  plan.vec4_count = rem >> 2;
  plan.tail_start = plan.lead_elems + (plan.vec4_count << 2);
  plan.aligned_fast_path = true;
  return plan;
}

struct ResolveFuseCandidate {
  bool fuse_enabled = false;
  bool has_custom_pso = false;
  bool is_depth = false;
  bool same_allocation = false;
  bool color_has_resolve = false;
  bool color_store_is_store = false;
  bool view_matched = false;
  bool src_is_multisampled = false;
  bool dst_is_single_sample = false;
  bool dst_aliases_render_attachment = false;
  bool has_subrect = false;
  bool has_dst_origin = false;
  bool full_size_match = false;
};

inline constexpr bool
CanFuseRenderResolve(const ResolveFuseCandidate &c) noexcept {
  if (!c.fuse_enabled || c.has_custom_pso || c.is_depth)
    return false;
  if (!c.same_allocation || c.color_has_resolve || !c.color_store_is_store || !c.view_matched)
    return false;
  if (!c.src_is_multisampled || !c.dst_is_single_sample || c.dst_aliases_render_attachment)
    return false;
  if (c.has_subrect || c.has_dst_origin || !c.full_size_match)
    return false;
  return true;
}

inline constexpr bool
ComputeBCStripDimensions(
    uint32_t width, uint32_t height, uint32_t texel_size, size_t max_strip_bytes,
    size_t &out_pitch, size_t &out_slice, uint32_t &out_strip_rows
) noexcept {
  out_pitch = 0;
  out_slice = 0;
  out_strip_rows = 0;
  if (width == 0u || height == 0u || texel_size == 0u)
    return false;
  constexpr size_t kMaxUint32 = 0xFFFFFFFFull;
  if (static_cast<size_t>(width) > kMaxUint32 / texel_size)
    return false;
  const size_t pitch = static_cast<size_t>(width) * texel_size;
  if (pitch > kMaxUint32 / height)
    return false;
  const size_t slice = pitch * height;

  // Strip height is always a multiple of 4 (one BC block row) so every strip
  // aligns cleanly on block boundaries, with minimum 4 rows (1 block row).
  size_t rows = (max_strip_bytes >= pitch * 4u) ? (max_strip_bytes / pitch) : 4u;
  rows &= ~size_t(3u);
  if (rows < 4u)
    rows = 4u;
  if (rows > height)
    rows = (static_cast<size_t>(height) + 3u) & ~size_t(3u);

  out_pitch = pitch;
  out_slice = slice;
  out_strip_rows = static_cast<uint32_t>(rows);
  return true;
}

inline constexpr bool
ShouldUseDirectBCDecode(
    bool opt_enabled, bool is_bc, bool supports_bc, uint32_t depth, uint32_t width, uint32_t height,
    uint32_t texel_size, size_t &out_pitch, size_t &out_slice
) noexcept {
  out_pitch = 0;
  out_slice = 0;
  if (!opt_enabled || !is_bc || supports_bc || depth != 1u)
    return false;
  uint32_t unused_strip = 0;
  return ComputeBCStripDimensions(width, height, texel_size, 2u << 20, out_pitch, out_slice, unused_strip);
}

// ============================================================================
// 12. Wave 8: RenamableTexturePool Trim, Marshal Safety, Pressure & Present
// ============================================================================

inline constexpr size_t kRenamableKeepIdleWarn = 2;
inline constexpr size_t kRenamableKeepIdleCritical = 0;

inline constexpr size_t
RenamableTexturePoolKeepIdle(MemoryPressureTier pressure) noexcept {
  switch (pressure) {
  case MemoryPressureTier::Normal:
    return static_cast<size_t>(-1);
  case MemoryPressureTier::Warn:
    return kRenamableKeepIdleWarn;
  case MemoryPressureTier::Critical:
  case MemoryPressureTier::Terminal:
    return kRenamableKeepIdleCritical;
  }
  return static_cast<size_t>(-1);
}

inline constexpr bool
ShouldEvictRenamableSlot(
    uint64_t slot_last_used, uint64_t alloc_last_retained, uint64_t coherent_id, bool is_active,
    MemoryPressureTier pressure
) noexcept {
  if (pressure < MemoryPressureTier::Warn || is_active)
    return false;
  return slot_last_used <= coherent_id && alloc_last_retained <= coherent_id;
}

inline constexpr uint32_t
ComputeEffectivePressureTier(uint32_t arch_tier, uint32_t ext_tier) noexcept {
  const uint32_t a = arch_tier > 3u ? 3u : arch_tier;
  const uint32_t e = ext_tier > 3u ? 3u : ext_tier;
  return a >= e ? a : e;
}

struct MarshalDispatchArgs {
  uint32_t x = 0;
  uint32_t y = 0;
  uint32_t z = 0;
};

inline constexpr MarshalDispatchArgs
ComputeTSMarshalDispatch(
    uint32_t count, uint32_t instances, uint16_t control_point_count, uint16_t patch_per_group,
    uint64_t max_object_threadgroups
) noexcept {
  if (count == 0u || instances == 0u || control_point_count == 0u || patch_per_group == 0u)
    return {};
  const uint32_t patch_count_per_instance = count / static_cast<uint32_t>(control_point_count);
  if (patch_count_per_instance == 0u)
    return {};
  const uint32_t x = (patch_count_per_instance - 1u) / static_cast<uint32_t>(patch_per_group) + 1u;
  if (static_cast<uint64_t>(x) * static_cast<uint64_t>(instances) > max_object_threadgroups)
    return {};
  return {x, instances, 1u};
}

inline constexpr MarshalDispatchArgs
ComputeGSMarshalDispatch(
    uint32_t count, uint32_t instances, uint32_t vertex_count_per_warp, uint64_t max_object_threadgroups
) noexcept {
  if (count == 0u || instances == 0u || vertex_count_per_warp == 0u)
    return {};
  const uint32_t x = (count - 1u) / vertex_count_per_warp + 1u;
  if (static_cast<uint64_t>(x) * static_cast<uint64_t>(instances) > max_object_threadgroups)
    return {};
  return {x, instances, 1u};
}

inline constexpr bool
ResolvePresenterSrgbMode(
    bool opt_enabled, bool is_hdr, bool gamma_enabled, bool source_is_srgb, bool layer_supports_srgb,
    bool &out_shader_needs_srgb
) noexcept {
  const bool use_hw_srgb = opt_enabled && !is_hdr && !gamma_enabled && source_is_srgb && layer_supports_srgb;
  out_shader_needs_srgb = source_is_srgb && !use_hw_srgb;
  return use_hw_srgb;
}

} // namespace dxmt::opt
