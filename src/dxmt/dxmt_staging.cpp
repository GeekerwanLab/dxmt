#include "dxmt_staging.hpp"
#include <algorithm>
#include <cassert>

namespace dxmt {

namespace {
dxmt::mutex g_staging_registry_mutex;
std::vector<StagingResource *> g_staging_registry;
} // namespace

std::atomic<uint64_t> StagingResource::spare_bytes = {0u};

StagingResource::~StagingResource() {
  {
    std::lock_guard<dxmt::mutex> reg_lock(g_staging_registry_mutex);
    auto it = std::find(g_staging_registry.begin(), g_staging_registry.end(), this);
    if (it != g_staging_registry.end()) {
      *it = g_staging_registry.back();
      g_staging_registry.pop_back();
    }
  }
  size_t live = 0;
  for (const auto &alloc : buffer_pool) {
    if (alloc.ptr())
      ++live;
  }
  if (live > 1)
    spare_bytes.fetch_sub((live - 1) * length, std::memory_order_relaxed);
}

uint64_t
StagingResource::trimLocked(
    uint64_t coherent_seq_id, uint64_t budget_bytes, opt::MemoryPressureTier pressure,
    std::vector<Rc<BufferAllocation>> &out
) {
  uint64_t freed = 0;
  while (!fifo.empty()) {
    const uint64_t cur_spare = spare_bytes.load(std::memory_order_relaxed);
    auto &entry = fifo.front();
    if (!opt::ShouldShrinkStagingEntry(entry.will_free_at, coherent_seq_id, cur_spare, budget_bytes, pressure))
      break;
    const uint64_t id = entry.id;
    fifo.pop();
    if (id < buffer_pool.size() && buffer_pool[id].ptr()) {
      out.push_back(std::move(buffer_pool[id]));
      spare_bytes.fetch_sub(length, std::memory_order_relaxed);
      freed += length;
    }
  }
  return freed;
}

uint64_t
StagingResource::trimAllIdle(uint64_t coherent_seq_id, uint64_t budget_bytes, opt::MemoryPressureTier pressure) {
  if (pressure < opt::MemoryPressureTier::Warn)
    return 0;
  std::vector<Rc<BufferAllocation>> trimmed_release;
  uint64_t total_freed = 0;
  {
    std::lock_guard<dxmt::mutex> reg_lock(g_staging_registry_mutex);
    for (StagingResource *res : g_staging_registry) {
      std::lock_guard<dxmt::mutex> lock(res->mutex_);
      total_freed += res->trimLocked(coherent_seq_id, budget_bytes, pressure, trimmed_release);
    }
  }
  trimmed_release.clear();
  return total_freed;
}

bool
StagingResource::canRenameWithoutGrowth(uint64_t coherent_seq_id) {
  std::lock_guard<dxmt::mutex> lock(mutex_);
  return !fifo.empty() && fifo.front().will_free_at <= coherent_seq_id;
}

StagingResource::StagingResource(
  WMT::Device device, uint64_t length, uint32_t bytes_per_row, uint32_t bytes_per_image
) :
    bytesPerRow(bytes_per_row),
    bytesPerImage(bytes_per_image),
    length(length),
    device_(device) {
  buffer_ = new Buffer(length, device);
  immediate_name_ = allocate(0);
  buffer_->rename(allocation(0));
  std::lock_guard<dxmt::mutex> reg_lock(g_staging_registry_mutex);
  g_staging_registry.push_back(this);
}

void
StagingResource::incRef() {
  refcount_.fetch_add(1u, std::memory_order_acquire);
};

void
StagingResource::decRef() {
  if (refcount_.fetch_sub(1u, std::memory_order_release) == 1u)
    delete this;
};

void
StagingResource::useCopyDestination(uint64_t seq_id) {
  assert(!mapped && "write to staging resource while being mapped");
  // coherent read-after-write
  cpu_coherent_after_finished_seq_id = std::max(seq_id, cpu_coherent_after_finished_seq_id);
  // coherent write-after-write
  gpu_occupied_until_finished_seq_id = std::max(seq_id, gpu_occupied_until_finished_seq_id);
}
void
StagingResource::useCopySource(uint64_t seq_id) {
  assert(!mapped && "read from staging resource while being mapped");
  gpu_occupied_until_finished_seq_id = std::max(seq_id, gpu_occupied_until_finished_seq_id);
}

StagingMapResult
StagingResource::tryMap(uint64_t coherent_seq_id, bool read, bool write) {
  if (mapped)
    return StagingMapResult::Mapped;
  if (read && coherent_seq_id < cpu_coherent_after_finished_seq_id)
    return StagingMapResult(cpu_coherent_after_finished_seq_id - coherent_seq_id);
  if (write && coherent_seq_id < gpu_occupied_until_finished_seq_id) {
    if (coherent_seq_id >= cpu_coherent_after_finished_seq_id)
      return StagingMapResult::Renamable;
    return StagingMapResult(gpu_occupied_until_finished_seq_id - coherent_seq_id);
  }
  return StagingMapResult::Mappable;
}

void
StagingResource::unmap() {
  mapped = false;
}

uint64_t
StagingResource::allocate(uint64_t coherent_seq_id) {
  std::lock_guard<dxmt::mutex> lock(mutex_);
  uint64_t ret = ~0ull;
  for (;;) {
    if (fifo.empty()) {
      break;
    }
    auto entry = fifo.front();
    if (entry.will_free_at > coherent_seq_id) {
      break;
    }
    ret = entry.id;
    fifo.pop();
    break;
  }
  if (ret == ~0ull) {
    Flags<BufferAllocationFlag> flags;
#ifdef __i386__
    flags.set(BufferAllocationFlag::CpuPlaced);
#endif
    uint64_t reuse_slot = ~0ull;
    for (uint64_t i = 0; i < buffer_pool.size(); ++i) {
      if (!buffer_pool[i].ptr()) {
        reuse_slot = i;
        break;
      }
    }
    auto fresh = buffer_->allocate(flags, "StagingResource::pool");
    if (reuse_slot != ~0ull) {
      buffer_pool[reuse_slot] = std::move(fresh);
      spare_bytes.fetch_add(length, std::memory_order_relaxed);
      ret = reuse_slot;
    } else {
      if (!buffer_pool.empty())
        spare_bytes.fetch_add(length, std::memory_order_relaxed);
      buffer_pool.push_back(std::move(fresh));
      ret = buffer_pool.size() - 1;
    }
  }
  return ret;
}

void
StagingResource::updateImmediateName(uint64_t current_seq_id, uint64_t allocation) {
  std::lock_guard<dxmt::mutex> lock(mutex_);
  fifo.push(QueueEntry{.id = immediate_name_, .will_free_at = current_seq_id});
  immediate_name_ = allocation;
  cpu_coherent_after_finished_seq_id = 0;
  gpu_occupied_until_finished_seq_id = 0;
}

} // namespace dxmt
