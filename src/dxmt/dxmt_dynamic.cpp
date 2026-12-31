#include "dxmt_dynamic.hpp"
#include "dxmt_opt_policy.hpp"
#include "dxmt_texture.hpp"
#include "dxmt_mem_census.hpp"
#include "util_env.hpp"
#include "log/log.hpp"
#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

namespace dxmt {

namespace {
std::atomic<uint8_t> g_dyn_buf_pressure_tier{0};
dxmt::mutex g_dyn_buf_registry_mutex;
std::vector<DynamicBuffer *> g_dyn_buf_registry;
} // namespace

void
DynamicBuffer::setPressureTier(opt::MemoryPressureTier pressure) {
  g_dyn_buf_pressure_tier.store(static_cast<uint8_t>(pressure), std::memory_order_relaxed);
#if defined(DXMT_IOS) && defined(_WIN64)
  const auto tier = opt::ClampMemoryPressureTier(static_cast<uint8_t>(pressure));
  opt::DynamicReuseWindow::polls[static_cast<unsigned>(tier)].fetch_add(1, std::memory_order_relaxed);
#endif
}

opt::MemoryPressureTier
DynamicBuffer::currentPressureTier() {
  return opt::ClampMemoryPressureTier(g_dyn_buf_pressure_tier.load(std::memory_order_relaxed));
}

#if defined(DXMT_IOS) && defined(_WIN64)
// Opt-in cumulative counters. The old per-instance table stops at 8192
// resources; this census is independent of creation order and KEEP override.
struct ReuseStats {
  std::atomic<uint64_t> hit{0}, empty{0}, fenced{0};
  std::atomic<uint64_t> on_alloc{0}, on_poll{0}, forced{0};
  std::atomic<uint64_t> base_max{0}, keep_max{0}, ready_max{0}, pending_max{0};
};

static constexpr const char *reuseLabels[] = {"managed-4K", "managed-16K", "managed-64K", "other"};
static ReuseStats reuseStats[4][4];

static bool
reuseTracing() {
  static const bool enabled = env::getEnvVar("DXMT_DYN_REUSE_TRACE") == "1";
  return enabled;
}

static void
reuseMax(std::atomic<uint64_t> &counter, uint64_t n) {
  auto old = counter.load(std::memory_order_relaxed);
  while (old < n && !counter.compare_exchange_weak(old, n, std::memory_order_relaxed)) {}
}

static void
reportReuse(uint64_t seq) {
  if (!reuseTracing())
    return;
  static std::atomic<uint64_t> last{0};
  auto prev = last.load(std::memory_order_relaxed);
  if (seq < prev || seq - prev < 120 || !last.compare_exchange_strong(prev, seq, std::memory_order_relaxed))
    return;
  for (unsigned tier = 0; tier < 4; ++tier) {
    for (unsigned size = 0; size < 4; ++size) {
      auto &r = reuseStats[tier][size];
      const auto hit = r.hit.load(), empty = r.empty.load(), fenced = r.fenced.load();
      const auto alloc = r.on_alloc.load(), poll = r.on_poll.load(), forced = r.forced.load();
      if (!(hit || empty || fenced || alloc || poll || forced))
        continue;
      ERR("[dyn-reuse] seq=", seq, " tier=", tier, " class=", reuseLabels[size],
          " hit=", hit, " empty=", empty, " fenced=", fenced, " drop_alloc=", alloc,
          " drop_poll=", poll, " drop_forced=", forced, " base_max=", r.base_max.load(),
          " keep_max=", r.keep_max.load(), " ready_max=", r.ready_max.load(),
          " pending_max=", r.pending_max.load(), " reserved=", opt::DynamicReuseWindow::reservedBytes());
    }
  }
}
#endif

/* DXMT_DYN_KEEP = <entries>, default unset/0 = no cold reserve override.
 * On local iOS arm64ec, a separate bounded window protects recently completed
 * GpuManaged bursts. Explicit KEEP=0 or DXMT_DYN_BURST=0 disables it.
 * The following description of cold storage does not include this window.
 *
 * Off, a DynamicBuffer keeps at most DYN_KEEP_ELIGIBLE (64) retired names. A constant
 * buffer that the game renames once per draw (Dark Souls III: ~600 draws a frame)
 * retires ~600 names a frame; as soon as the GPU catches up, the trim below frees all
 * but 64, and the next frame mints ~540 brand-new Metal buffers for it again: 15-30k
 * fresh MTLBuffers a second (~1000 a frame, avg 438 bytes), each a newBuffer plus a
 * release on the game's own render threads.
 *
 * On, an instance keeps up to max(64, min(DXMT_DYN_KEEP, DXMT_DYN_KEEP_KB*1024/length))
 * retired names (DXMT_DYN_KEEP_KB default 4096): a 256-byte constant buffer keeps up to
 * DXMT_DYN_KEEP, a 64 KB buffer still 64. The O(depth) census walk (ml681 per-instance
 * statistics) is skipped in this mode -- with ~1000 retained names it would cost more
 * than it measures; [dyn-census] then shows stale per-instance rows, [trim] and
 * "dynamic recycle" totals stay exact. */
static uint32_t
dynKeepFor(uint64_t length) {
  static const uint32_t keep_n = [] {
    const std::string v = env::getEnvVar("DXMT_DYN_KEEP");
    long n = v.empty() ? 0 : std::strtol(v.c_str(), nullptr, 0);
    if (n < 0) n = 0;
    if (n > 65536) n = 65536;
    if (n)
      ERR("[dyn-keep] DXMT_DYN_KEEP=", n, " (retired names kept per dynamic buffer)");
    return (uint32_t)n;
  }();
  static const uint64_t budget = [] {
    const std::string v = env::getEnvVar("DXMT_DYN_KEEP_KB");
    long kb = v.empty() ? 4096 : std::strtol(v.c_str(), nullptr, 0);
    if (kb < 0) kb = 0;
    return (uint64_t)kb * 1024;
  }();
  if (!keep_n)
    return 0;
  uint64_t by_bytes = length ? budget / length : keep_n;
  uint64_t k = std::min<uint64_t>(keep_n, by_bytes);
  return (uint32_t)std::max<uint64_t>(k, 64);
}

#if defined(DXMT_IOS) && defined(_WIN64)
static uint32_t
dynBurstFor(uint64_t length) {
  static const uint32_t requested = [] {
    const auto opt = env::getEnvVar("DXMT_DYN_BURST");
    if (opt == "0" || opt == "false" || opt == "off" || !env::getEnvVar("DXMT_REMOTE_METAL").empty())
      return 0u;
    const auto v = env::getEnvVar("DXMT_DYN_KEEP");
    return v.empty() ? 4096u : uint32_t(std::clamp(std::strtol(v.c_str(), nullptr, 0), 0L, 65536L));
  }();
  // The implicit 4 MiB default only bounds cold storage. If specified,
  // the user's per-instance byte limit also applies to an active batch.
  static const uint64_t budget = [] {
    const auto v = env::getEnvVar("DXMT_DYN_KEEP_KB");
    return v.empty() ? UINT64_MAX : uint64_t(std::max(0L, std::strtol(v.c_str(), nullptr, 0))) * 1024;
  }();
  return uint32_t(std::min<uint64_t>(requested, budget / std::max<uint64_t>(length, 256)));
}

static uint32_t
dynSliceRequest() {
  // Explicit opt-in. A disabled burst policy also disables packing.
  static const uint32_t count = [] {
    const auto v = env::getEnvVar("DXMT_DYN_SLICES");
    if (v.empty())
      return 1u;
    char *end = nullptr;
    const auto n = std::strtol(v.c_str(), &end, 10);
    if (*end || n < 2 || n > long(opt::DynamicReuseWindow::maxSlices))
      return 1u;
    ERR("[dyn-slices] max=", n, " (hot DEFAULT constant buffers only)");
    return uint32_t(n);
  }();
  return count;
}

static uint32_t
eligibleSlices(uint64_t length, Flags<BufferAllocationFlag> flags, bool plain_constant) {
  if (!plain_constant || flags != Flags<BufferAllocationFlag>(BufferAllocationFlag::GpuManaged) ||
      opt::DynamicReuseWindow::sliceCapacity(length) < 2 || dynSliceRequest() < 2 ||
      dynBurstFor(opt::DynamicReuseWindow::sliceStride(length)) < 2)
    return 1;
  return dynSliceRequest();
}

static uint64_t
retainedLength(uint64_t length, uint32_t slices) {
  return slices > 1 ? opt::DynamicReuseWindow::sliceStride(length) : length;
}

DynamicBuffer::DynamicBuffer(Buffer *buffer, Flags<BufferAllocationFlag> flags, bool plain_constant) :
#else
DynamicBuffer::DynamicBuffer(Buffer *buffer, Flags<BufferAllocationFlag> flags) :
#endif
    buffer(buffer),
    flags_(flags),
#if defined(DXMT_IOS) && defined(_WIN64)
    requested_slices_(eligibleSlices(buffer->length(), flags, plain_constant)),
    keep_override_(dynKeepFor(retainedLength(buffer->length(), requested_slices_))),
    reuse_(buffer->length(), flags == Flags<BufferAllocationFlag>(BufferAllocationFlag::GpuManaged)
                                 ? dynBurstFor(retainedLength(buffer->length(), requested_slices_)) : 0),
#endif
    name_(buffer->current()) {
  /* ml681 */
  g_live_dynbuf.created.fetch_add(1, std::memory_order_relaxed);   /* ml684 */
  census_id_ = g_dyn_next_id.fetch_add(1, std::memory_order_relaxed);
  if (census_id_ < DYN_CENSUS_SLOTS)
    g_dyn_stats[census_id_].length.store(buffer ? buffer->length() : 0, std::memory_order_relaxed);
  std::lock_guard<dxmt::mutex> reg_lock(g_dyn_buf_registry_mutex);
  g_dyn_buf_registry.push_back(this);
}

DynamicBuffer::~DynamicBuffer() {
  std::lock_guard<dxmt::mutex> reg_lock(g_dyn_buf_registry_mutex);
  auto it = std::find(g_dyn_buf_registry.begin(), g_dyn_buf_registry.end(), this);
  if (it != g_dyn_buf_registry.end()) {
    *it = g_dyn_buf_registry.back();
    g_dyn_buf_registry.pop_back();
  }
}

size_t
DynamicBuffer::trimLocked(
#if defined(DXMT_IOS) && defined(_WIN64)
    uint64_t coherent_seq_id, opt::MemoryPressureTier pressure, std::vector<Rc<BufferAllocation>> &out,
    Pass pass
#else
    uint64_t coherent_seq_id, opt::MemoryPressureTier pressure, std::vector<Rc<BufferAllocation>> &out
#endif
) {
  const bool stats = census_id_ < DYN_CENSUS_SLOTS;
#if defined(DXMT_IOS) && defined(_WIN64)
  const size_t cold = pressure == opt::MemoryPressureTier::Normal && keep_override_
                          ? size_t(keep_override_) : opt::DynamicBufferTrimKeepForPressure(pressure);
  const size_t cold_objects = reuse_.coldObjects(cold);
  const size_t keep_reserve = reuse_.keep(cold_objects, pressure, pass, coherent_seq_id, fifo.size(),
                                          [&](size_t i) { return fifo[i].will_free_at; });
#else
  const uint32_t keep_override = (pressure == opt::MemoryPressureTier::Normal)
                                     ? dynKeepFor(buffer ? buffer->length() : 0)
                                     : 0u;
  const size_t keep_reserve =
      keep_override ? size_t(keep_override) : opt::DynamicBufferTrimKeepForPressure(pressure);
#endif
  /* O(dropped) safe trim: fifo is ordered by non-decreasing will_free_at, so
   * surplus eligible entries beyond keep_reserve can be counted and moved out
   * without an O(N) walk, and released after unlocking mutex_ (and registry). */
  const size_t drop_count = opt::ComputeDynamicTrimCount(
      fifo.size(), keep_reserve, [&](size_t idx) { return fifo[idx].will_free_at; }, coherent_seq_id
  );
#if defined(DXMT_IOS) && defined(_WIN64)
  if (reuseTracing()) [[unlikely]] {
    const bool managed = flags_ == Flags<BufferAllocationFlag>(BufferAllocationFlag::GpuManaged);
    const uint64_t len = buffer->length();
    const unsigned size = !managed || len > 65536 ? 3 : (len <= 4096 ? 0 : (len <= 16384 ? 1 : 2));
    auto &r = reuseStats[static_cast<unsigned>(pressure)][size];
    if (pass == Pass::Hit)
      r.hit.fetch_add(1, std::memory_order_relaxed);
    else if (pass == Pass::Miss)
      (fifo.empty() ? r.empty : r.fenced).fetch_add(1, std::memory_order_relaxed);
    if (drop_count) {
      auto &drops = pass == Pass::Forced ? r.forced : pass == Pass::RepeatWarn ? r.on_poll : r.on_alloc;
      drops.fetch_add(drop_count, std::memory_order_relaxed);
    }
    // Only diagnostic mode searches the FIFO for every sample. Measure
    // completed and in-flight entries after the pop and before any eviction.
    const size_t ready = opt::DynamicReuseWindow::prefix(
        0, fifo.size(), coherent_seq_id, [&](size_t i) { return fifo[i].will_free_at; });
    reuseMax(r.base_max, cold_objects);
    reuseMax(r.keep_max, keep_reserve);
    reuseMax(r.ready_max, ready);
    reuseMax(r.pending_max, fifo.size() - ready);
  }
#endif
  if (drop_count > 0) {
    out.reserve(out.size() + drop_count);
    uint64_t freed = 0;
    for (size_t i = 0; i < drop_count; ++i) {
      QueueEntry &f = fifo.front();
      freed += f.allocation.ptr() ? f.allocation->census_bytes_ : 0;
      out.push_back(std::move(f.allocation));
      fifo.pop_front();
    }
    trimmed_last_ = true;
    g_trim_total_n.fetch_add(drop_count, std::memory_order_relaxed);
    g_trim_total_bytes.fetch_add(freed, std::memory_order_relaxed);
    if (stats) {
      DynStat &st = g_dyn_stats[census_id_];
      st.trimmed_n.fetch_add(drop_count, std::memory_order_relaxed);
      st.trimmed_bytes.fetch_add(freed, std::memory_order_relaxed);
      st.depth.store(fifo.size(), std::memory_order_relaxed);
    }
  }
  return drop_count;
}

size_t
DynamicBuffer::trim(uint64_t coherent_seq_id, opt::MemoryPressureTier pressure) {
  std::vector<Rc<BufferAllocation>> trimmed_release;
  size_t dropped = 0;
  {
    std::lock_guard<dxmt::mutex> lock(mutex_);
    dropped = trimLocked(coherent_seq_id, pressure, trimmed_release);
  }
  // Release trimmed BufferAllocations (and underlying MTLBuffers) outside mutex_.
  trimmed_release.clear();
  return dropped;
}

size_t
#if defined(DXMT_IOS) && defined(_WIN64)
DynamicBuffer::trimAll(uint64_t coherent_seq_id, opt::MemoryPressureTier pressure, bool repeat_warn) {
#else
DynamicBuffer::trimAll(uint64_t coherent_seq_id, opt::MemoryPressureTier pressure) {
#endif
  std::vector<Rc<BufferAllocation>> trimmed_release;
  size_t total_dropped = 0;
  {
    std::lock_guard<dxmt::mutex> reg_lock(g_dyn_buf_registry_mutex);
    for (DynamicBuffer *buf : g_dyn_buf_registry) {
      std::lock_guard<dxmt::mutex> lock(buf->mutex_);
#if defined(DXMT_IOS) && defined(_WIN64)
      total_dropped += buf->trimLocked(coherent_seq_id, pressure, trimmed_release,
                                      repeat_warn ? Pass::RepeatWarn : Pass::Forced);
#else
      total_dropped += buf->trimLocked(coherent_seq_id, pressure, trimmed_release);
#endif
    }
  }
  // Release BufferAllocations outside both registry and instance locks.
  trimmed_release.clear();
  return total_dropped;
}

void
DynamicBuffer::incRef() {
  refcount_.fetch_add(1u, std::memory_order_acquire);
};

void
DynamicBuffer::decRef() {
  if (refcount_.fetch_sub(1u, std::memory_order_release) == 1u) {
    g_live_dynbuf.destroyed.fetch_add(1, std::memory_order_relaxed);   /* ml684 */
    delete this;
  }
};

Rc<BufferAllocation>
DynamicBuffer::allocate(uint64_t coherent_seq_id, bool *out_minted_fresh) {
  std::vector<Rc<BufferAllocation>> trimmed_release;
  Rc<BufferAllocation> ret;
#if defined(DXMT_IOS) && defined(_WIN64)
  uint32_t slices = 1;
#endif
  bool was_trimmed = false;
  uint64_t fifo_depth_after = 0;
  {
    std::lock_guard<dxmt::mutex> lock(mutex_);
    /* ml685 TRIM REGRET: did we release something and then immediately have to
     * allocate again? That -- not the raw churn count -- is what says the 64-entry
     * reserve is too tight. Cleared every call, set only by an actual trim. */
    was_trimmed = trimmed_last_;
    trimmed_last_ = false;
    for (;;) {
      if (fifo.empty()) {
        break;
      }
      auto &entry = fifo.front();
      if (entry.will_free_at > coherent_seq_id) {
        break;
      }
      ret = std::move(entry.allocation);
      fifo.pop_front();
      break;
    }
    const bool stats = census_id_ < DYN_CENSUS_SLOTS;
#if defined(DXMT_IOS) && defined(_WIN64)
    const uint32_t keep_override = keep_override_;
#else
    const uint32_t keep_override = dynKeepFor(buffer ? buffer->length() : 0);
#endif
    static const bool full_census_walk = [] {
      const std::string v = env::getEnvVar("DXMT_DYN_CENSUS_FULL");
      return v == "1" || v == "true" || v == "on";
    }();
    if (full_census_walk && !keep_override && stats) {
      uint64_t en = 0, eb = 0, in_n = 0, in_b = 0, lo = ~0ull, hi = 0, dup = 0;
      const void *prev_seen[8] = {nullptr};
      unsigned pi = 0;
      for (const auto &e : fifo) {
        uint64_t bytes = e.allocation.ptr() ? e.allocation->census_bytes_ : 0;
        if (e.will_free_at <= coherent_seq_id) { en++; eb += bytes; }
        else                                   { in_n++; in_b += bytes; }
        if (e.will_free_at < lo) lo = e.will_free_at;
        if (e.will_free_at > hi) hi = e.will_free_at;
        for (unsigned k = 0; k < 8; k++)
          if (prev_seen[k] && prev_seen[k] == (const void *)e.allocation.ptr()) { dup++; break; }
        prev_seen[pi++ & 7] = (const void *)e.allocation.ptr();
      }
      DynStat &st = g_dyn_stats[census_id_];
      st.eligible_n.store(en, std::memory_order_relaxed);
      st.eligible_bytes.store(eb, std::memory_order_relaxed);
      st.inelig_n.store(in_n, std::memory_order_relaxed);
      st.inelig_bytes.store(in_b, std::memory_order_relaxed);
      st.wfa_min.store(lo == ~0ull ? 0 : lo, std::memory_order_relaxed);
      st.wfa_max.store(hi, std::memory_order_relaxed);
      if (dup) st.dup_ptrs.fetch_add(dup, std::memory_order_relaxed);
    }

#if defined(DXMT_IOS) && defined(_WIN64)
    const auto pressure = currentPressureTier();
    if (!ret.ptr() && requested_slices_ > 1 && pressure != opt::MemoryPressureTier::Terminal)
      slices = reuse_.promote(buffer->length(), requested_slices_, fifo.size());
    trimLocked(coherent_seq_id, pressure, trimmed_release, ret.ptr() ? Pass::Hit : Pass::Miss);
#else
    trimLocked(coherent_seq_id, currentPressureTier(), trimmed_release);
#endif
    fifo_depth_after = fifo.size();
    if (stats)
      g_dyn_stats[census_id_].depth.store(fifo_depth_after, std::memory_order_relaxed);
  }
  // Release trimmed BufferAllocations (and underlying MTLBuffers) outside mutex_.
  trimmed_release.clear();

  /* ml684: report on SEQUENCE ADVANCEMENT, not only on memory high-water marks.
   * Every prior census fired on a rising HWM, so once the footprint plateaued
   * near jetsam the reports stopped -- exactly when the retained set was most
   * interesting. Sampling on the fence means the burst is observed while it is
   * happening. */
  {
    static std::atomic<uint64_t> last_reported{0};
    uint64_t lr = last_reported.load(std::memory_order_relaxed);
    if (coherent_seq_id >= lr + 30 &&
        last_reported.compare_exchange_strong(lr, coherent_seq_id, std::memory_order_relaxed)) {
      mem_census_report("seq");
#if defined(DXMT_IOS) && defined(_WIN64)
      reportReuse(coherent_seq_id);
#endif
    }
  }

  /* ml680 */
  g_mem_census.dyn_seq_coherent.store(coherent_seq_id, std::memory_order_relaxed);
  g_mem_census.dyn_fifo_depth.store(fifo_depth_after, std::memory_order_relaxed);
  {
    uint64_t d = fifo_depth_after, mx = g_mem_census.dyn_fifo_depth_max.load(std::memory_order_relaxed);
    while (d > mx && !g_mem_census.dyn_fifo_depth_max.compare_exchange_weak(mx, d, std::memory_order_relaxed)) {}
    uint64_t cur = g_mem_census.dyn_seq_current.load(std::memory_order_relaxed);
    if (cur > coherent_seq_id) {
      uint64_t lag = cur - coherent_seq_id, lm = g_mem_census.dyn_seq_lag_max.load(std::memory_order_relaxed);
      while (lag > lm && !g_mem_census.dyn_seq_lag_max.compare_exchange_weak(lm, lag, std::memory_order_relaxed)) {}
    }
  }
  if (out_minted_fresh)
    *out_minted_fresh = !ret.ptr();
  if (!ret.ptr()) {
    g_mem_census.dyn_reuse_miss.fetch_add(1, std::memory_order_relaxed);
    if (was_trimmed) g_trim_regret.fetch_add(1, std::memory_order_relaxed);   /* ml685 */
    if (census_id_ < DYN_CENSUS_SLOTS) g_dyn_stats[census_id_].reuse_miss.fetch_add(1, std::memory_order_relaxed);
#if defined(DXMT_IOS) && defined(_WIN64)
    ret = buffer->allocate(flags_, "DynamicBuffer::allocate", slices);
#else
    ret = buffer->allocate(flags_, "DynamicBuffer::allocate");
#endif
  } else {
    g_mem_census.dyn_reuse_hit.fetch_add(1, std::memory_order_relaxed);
    if (census_id_ < DYN_CENSUS_SLOTS) {
      g_dyn_stats[census_id_].reuse_hit.fetch_add(1, std::memory_order_relaxed);
      g_dyn_stats[census_id_].pops.fetch_add(1, std::memory_order_relaxed);
    }
  }
  return ret;
}

void
DynamicBuffer::updateImmediateName(uint64_t current_seq_id, Rc<BufferAllocation> &&allocation, uint32_t suballocation, bool owned_by_command_list) {
  std::lock_guard<dxmt::mutex> lock(mutex_);
  g_mem_census.dyn_seq_current.store(current_seq_id, std::memory_order_relaxed);   /* ml680 */
  if (!owned_by_command_list_ && census_id_ < DYN_CENSUS_SLOTS)
    g_dyn_stats[census_id_].push_update.fetch_add(1, std::memory_order_relaxed);   /* ml681 */
  if (!owned_by_command_list_)
    fifo.push_back(QueueEntry{.allocation = std::move(name_), .will_free_at = current_seq_id});
  name_ = std::move(allocation);
  name_suballocation_ = suballocation;
  owned_by_command_list_ = owned_by_command_list;
}

void
DynamicBuffer::recycle(uint64_t current_seq_id, Rc<BufferAllocation> &&allocation) {
  std::lock_guard<dxmt::mutex> lock(mutex_);
  if (owned_by_command_list_) {
    if (name_.ptr() == allocation.ptr()) {
      owned_by_command_list_ = false;
      auto _ = std::move(allocation);
      return;
    }
  }
  if (census_id_ < DYN_CENSUS_SLOTS)
    g_dyn_stats[census_id_].push_recycle.fetch_add(1, std::memory_order_relaxed);   /* ml681 */
  fifo.push_back(QueueEntry{.allocation = std::move(allocation), .will_free_at = current_seq_id});
}

uint32_t
DynamicBuffer::nextSuballocation() {
#if defined(DXMT_IOS) && defined(_WIN64)
  // Replaying a deferred list restores its last slice. Appending an immediate
  // write to that same page on each replay would overwrite the previous run.
  if (requested_slices_ > 1 && owned_by_command_list_.load(std::memory_order_acquire))
    return 0;
#endif
  if (name_->hasSuballocatoin(name_suballocation_ + 1)) {
    return ++name_suballocation_;
  }
  return 0;
}

namespace {
std::atomic<uint8_t> g_dyn_pressure_tier{0};
dxmt::mutex g_dyn_ltex_registry_mutex;
std::vector<DynamicLinearTexture *> g_dyn_ltex_registry;
} // namespace

void
DynamicLinearTexture::setPressureTier(opt::MemoryPressureTier pressure) {
  g_dyn_pressure_tier.store(static_cast<uint8_t>(pressure), std::memory_order_relaxed);
}

opt::MemoryPressureTier
DynamicLinearTexture::currentPressureTier() {
  return opt::ClampMemoryPressureTier(g_dyn_pressure_tier.load(std::memory_order_relaxed));
}

DynamicLinearTexture::DynamicLinearTexture(Texture *texture, Flags<TextureAllocationFlag> flags) :
    texture(texture),
    flags_(flags),
    name_(texture->current()) {
  std::lock_guard<dxmt::mutex> reg_lock(g_dyn_ltex_registry_mutex);
  g_dyn_ltex_registry.push_back(this);
}

DynamicLinearTexture::~DynamicLinearTexture() {
  std::lock_guard<dxmt::mutex> reg_lock(g_dyn_ltex_registry_mutex);
  auto it = std::find(g_dyn_ltex_registry.begin(), g_dyn_ltex_registry.end(), this);
  if (it != g_dyn_ltex_registry.end()) {
    *it = g_dyn_ltex_registry.back();
    g_dyn_ltex_registry.pop_back();
  }
}

void
DynamicLinearTexture::incRef() {
  refcount_.fetch_add(1u, std::memory_order_acquire);
};

void
DynamicLinearTexture::decRef() {
  if (refcount_.fetch_sub(1u, std::memory_order_release) == 1u)
    delete this;
};

size_t
DynamicLinearTexture::trimLocked(
    uint64_t coherent_seq_id, opt::MemoryPressureTier pressure, std::vector<Rc<TextureAllocation>> &out
) {
  const size_t keep_reserve = opt::DynamicLinearTexHighWater(pressure);
  const size_t drop_count = opt::ComputeDynamicTrimCount(
      fifo.size(), keep_reserve, [&](size_t idx) { return fifo[idx].will_free_at; }, coherent_seq_id
  );
  if (drop_count > 0) {
    out.reserve(out.size() + drop_count);
    for (size_t i = 0; i < drop_count; ++i) {
      out.push_back(std::move(fifo.front().allocation));
      fifo.pop_front();
    }
  }
  return drop_count;
}

size_t
DynamicLinearTexture::trim(uint64_t coherent_seq_id, opt::MemoryPressureTier pressure) {
  std::vector<Rc<TextureAllocation>> trimmed_release;
  size_t dropped = 0;
  {
    std::lock_guard<dxmt::mutex> lock(mutex_);
    dropped = trimLocked(coherent_seq_id, pressure, trimmed_release);
  }
  trimmed_release.clear();
  return dropped;
}

size_t
DynamicLinearTexture::trimAll(uint64_t coherent_seq_id, opt::MemoryPressureTier pressure) {
  std::vector<Rc<TextureAllocation>> trimmed_release;
  size_t total_dropped = 0;
  {
    std::lock_guard<dxmt::mutex> reg_lock(g_dyn_ltex_registry_mutex);
    for (DynamicLinearTexture *tex : g_dyn_ltex_registry) {
      std::lock_guard<dxmt::mutex> lock(tex->mutex_);
      total_dropped += tex->trimLocked(coherent_seq_id, pressure, trimmed_release);
    }
  }
  // Release TextureAllocations outside both registry and instance locks.
  trimmed_release.clear();
  return total_dropped;
}

Rc<TextureAllocation>
DynamicLinearTexture::allocate(uint64_t coherent_seq_id) {
  std::vector<Rc<TextureAllocation>> trimmed_release;
  Rc<TextureAllocation> ret;
  {
    std::lock_guard<dxmt::mutex> lock(mutex_);
    for (;;) {
      if (fifo.empty()) {
        break;
      }
      auto &entry = fifo.front();
      if (entry.will_free_at > coherent_seq_id) {
        break;
      }
      ret = std::move(entry.allocation);
      fifo.pop_front();
      break;
    }
    trimLocked(coherent_seq_id, currentPressureTier(), trimmed_release);
  }
  trimmed_release.clear();
  if (!ret.ptr())
    ret = texture->allocate(flags_);
  return ret;
}

void
DynamicLinearTexture::updateImmediateName(uint64_t current_seq_id, Rc<TextureAllocation> &&allocation, bool owned_by_command_list) {
  std::lock_guard<dxmt::mutex> lock(mutex_);
  if (!owned_by_command_list_)
    fifo.push_back(QueueEntry{.allocation = std::move(name_), .will_free_at = current_seq_id});
  name_ = std::move(allocation);
  owned_by_command_list_ = owned_by_command_list;
}

void
DynamicLinearTexture::recycle(uint64_t current_seq_id, Rc<TextureAllocation> &&allocation) {
  std::lock_guard<dxmt::mutex> lock(mutex_);
  if (owned_by_command_list_) {
    if (name_.ptr() == allocation.ptr()) {
      owned_by_command_list_ = false;
      auto _ = std::move(allocation);
      return;
    }
  }
  fifo.push_back(QueueEntry{.allocation = std::move(allocation), .will_free_at = current_seq_id});
}

} // namespace dxmt
