// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 GeekerwanLab
// Additional permission under GPL section 7: Madeira Converter Exception, see LICENSE-MADEIRA.md.

#pragma once

#include "dxmt_opt_policy.hpp"
#include <algorithm>
#include <atomic>
#include <cstdint>

namespace dxmt::opt {

// A fence can retire hundreds of renames together. Do not throw away the rest
// of that batch on the first successful pop. The window only delays eviction:
// the FIFO and its fence checks still own every allocation.
class DynamicReuseWindow {
public:
  enum class Pass { Hit, Miss, RepeatWarn, Forced };

  static constexpr uint32_t minCharge = 4096;
  static constexpr uint32_t normalBytes = 32 * 1024 * 1024;
  static constexpr uint32_t warnBytes = 24 * 1024 * 1024;
  static constexpr uint64_t maxAge = 9; // completed submissions, not frames

  DynamicReuseWindow(uint64_t length, uint32_t limit) noexcept
      : limit_(length && length <= 64 * 1024 ? limit : 0),
        charge_(limit_ ? std::max(minCharge, (uint32_t(length) + 255u) & ~255u) : 0) {}
  DynamicReuseWindow(const DynamicReuseWindow &) = delete;
  DynamicReuseWindow &operator=(const DynamicReuseWindow &) = delete;
  ~DynamicReuseWindow() { release(); }

  // Optional packing is for hot DEFAULT constant buffers only. Once a
  // stream has enough *unretired* renames, new backing objects can serve
  // several distinct writes without another trip through the FIFO. Keep
  // this decision per resource, never per device or per command list.
  inline static std::atomic<uint64_t> pages{0}, subwrites{0}, fallbacks{0};
  inline static std::atomic<uint64_t> polls[4]{};
  static constexpr uint32_t minPending = 16;
  static constexpr uint32_t maxSlices = 16;
  static constexpr uint32_t sliceStride(uint64_t length) noexcept {
    return (uint32_t(length) + 255u) & ~255u;
  }

  static constexpr uint32_t sliceCapacity(uint64_t length) noexcept {
    return length >= 4096 && length <= 16384 && !(length & 15)
               ? std::min(maxSlices, 65536u / sliceStride(length)) : 1u;
  }

  // Called only on a miss under the FIFO mutex. Until this point ordinary
  // reserves, allocations and eligibility checks are identical to before.
  // Re-price even the older, smaller entries at the new size so that the
  // mixture cannot be undercharged. This is a one-way promotion.
  uint32_t promote(uint64_t length, uint32_t requested, size_t pending) noexcept {
    if (slices_ == 1 && requested >= 2 && pending >= minPending && limit_ >= 2) {
      const uint32_t count = std::min({requested, sliceCapacity(length), limit_});
      if (count > 1) {
        release();
        slices_ = count;
        limit_ /= count;
        charge_ = sliceStride(length) * count;
      }
    }
    return slices_;
  }

  size_t coldObjects(size_t entries) const noexcept {
    // In particular Warn may round to zero when the page holds >8 names.
    // Critical and Terminal always keep zero.
    return slices_ == 1 ? entries : entries / slices_;
  }

  static uint32_t reservedBytes() noexcept { return reserved_.load(std::memory_order_relaxed); }

  // FIFO sequences are non-decreasing. A bound search estimates reserve
  // demand only. Both actual pop and trim still check the original fences.
  template <typename Seq>
  static size_t prefix(size_t lo, size_t hi, uint64_t completed, Seq &&at) noexcept {
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (at(mid) <= completed)
        lo = mid + 1;
      else
        hi = mid;
    }
    return lo;
  }

  // Called with the existing per-buffer mutex held. No shared pool of objects,
  // cross-buffer fence comparisons, extra GPU work or preallocation.
  template <typename Seq>
  size_t keep(size_t base, MemoryPressureTier pressure, Pass pass,
              uint64_t coherent, size_t depth, Seq &&at) noexcept {
    if (!limit_)
      return base;
    if (pressure >= MemoryPressureTier::Critical || pass == Pass::Forced)
      lastHit_ = UINT64_MAX;
    else if (pass == Pass::Hit)
      lastHit_ = coherent;
    // Repeated warning polls may coincide with the exact instant that the
    // next batch is ready. A poll must never renew the activity timestamp.
    const bool active = pass == Pass::Hit ||
        (pass == Pass::RepeatWarn && pressure == MemoryPressureTier::Warn &&
         lastHit_ <= coherent && coherent - lastHit_ <= maxAge);
    if (limit_ <= base || !active || pressure >= MemoryPressureTier::Critical ||
        depth <= base || at(base) > coherent || at(0) > coherent) {
      release();
      return base;
    }
    // Keep recent completions behind an old prefix, e.g. after a long
    // scheduling gap. Never discard a new batch just because one name aged.
    size_t first = 0;
    if (coherent - at(0) > maxAge) {
      first = prefix(0, depth, coherent - maxAge - 1, at);
      release();
      depth -= first;
      if (depth <= base || at(first + base) > coherent)
        return base;
    }

    // Account only for names *in addition* to the legacy cold reserve. A
    // pressure transition re-prices existing grants before using either cap.
    if (extra_ && pressure != tier_)
      release();
    tier_ = pressure;
    const size_t have = base + extra_;
    // Give other streams credit as this burst drains, without a shared
    // atomic decrement per draw. Small grants are returned in one piece.
    if (extra_ >= 32) {
      const uint32_t give = extra_ / 4;
      if (depth <= have - give || at(first + have - give) > coherent) {
        reserved_.fetch_sub(give * charge_, std::memory_order_relaxed);
        extra_ -= give;
        return have - give;
      }
    }
    if (have >= limit_ || depth <= have || at(first + have) > coherent)
      return have;

    // Find the end of the completed prefix only when the window must grow.
    // A shallow ready prefix in a long in-flight queue consumes no extra credit.
    const size_t end = prefix(first + have + 1, first + std::min<size_t>(limit_, depth), coherent, at);
    const uint32_t want = uint32_t(end - first - have);
    const uint32_t cap = pressure == MemoryPressureTier::Warn ? warnBytes : normalBytes;
    uint32_t used = reservedBytes();
    while (used < cap) {
      const uint32_t grant = std::min(want, (cap - used) / charge_);
      if (!grant)
        break;
      if (reserved_.compare_exchange_weak(used, used + grant * charge_, std::memory_order_relaxed)) {
        extra_ += grant;
        break;
      }
    }
    return base + extra_;
  }

private:
  void release() noexcept {
    if (extra_) {
      reserved_.fetch_sub(extra_ * charge_, std::memory_order_relaxed);
      extra_ = 0;
    }
  }

  // Charge aligned logical bytes, with a 4 KiB floor to bound object count.
  // GPU allocation groups, metadata and in-flight bytes are not included.
  // Each grant is clipped to available credit before multiplying by charge_.
  inline static std::atomic<uint32_t> reserved_{0};
  uint32_t limit_, charge_;
  uint32_t slices_ = 1;
  uint64_t lastHit_ = UINT64_MAX;
  uint32_t extra_ = 0;
  MemoryPressureTier tier_ = MemoryPressureTier::Normal;
};

} // namespace dxmt::opt
