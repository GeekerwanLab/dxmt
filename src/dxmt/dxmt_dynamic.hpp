#pragma once
#include "dxmt_buffer.hpp"
#include "dxmt_opt_policy.hpp"
#include "dxmt_texture.hpp"
#if defined(DXMT_IOS) && defined(_WIN64)
#include "DeckDynamicReuse.hpp"
#endif
#include <deque>
#include <vector>

namespace dxmt {

class DynamicBuffer {
public:
  void incRef();
  void decRef();

  // out_minted_fresh, when given, reports whether the FIFO had nothing retired
  // to hand back and a new allocation had to be minted. Worth distinguishing
  // because the two outcomes differ in CONTENT, not just in cost: a recycled
  // allocation still holds the bytes it was last written with, while a fresh
  // one comes up zeroed. Anything that reads such a buffer before its upload
  // lands therefore renders last frame's data in the recycled case and nothing
  // at all in the fresh case, so the fresh rate bounds how often that class of
  // mistake can be visible.
  Rc<BufferAllocation> allocate(uint64_t coherent_seq_id, bool *out_minted_fresh = nullptr);
  void updateImmediateName(uint64_t current_seq_id, Rc<BufferAllocation> &&allocation, uint32_t suballocation, bool owned_by_command_list);
  void recycle(uint64_t current_seq_id, Rc<BufferAllocation> &&allocation);
  uint32_t nextSuballocation();
  size_t trim(uint64_t coherent_seq_id, opt::MemoryPressureTier pressure);
#if defined(DXMT_IOS) && defined(_WIN64)
  static size_t trimAll(uint64_t coherent_seq_id, opt::MemoryPressureTier pressure, bool repeat_warn = false);
#else
  static size_t trimAll(uint64_t coherent_seq_id, opt::MemoryPressureTier pressure);
#endif
  static void setPressureTier(opt::MemoryPressureTier pressure);
  static opt::MemoryPressureTier currentPressureTier();

  ~DynamicBuffer();

  Rc<BufferAllocation>
  immediateName() {
    return name_;
  }

  uint32_t
  immediateSuballocation() {
    return name_suballocation_;
  }

  void *
  immediateMappedMemory() {
    return name_->mappedMemory(name_suballocation_);
  }

#if defined(DXMT_IOS) && defined(_WIN64)
  DynamicBuffer(Buffer *buffer, Flags<BufferAllocationFlag> flags, bool plain_constant = false);
#else
  DynamicBuffer(Buffer *buffer, Flags<BufferAllocationFlag> flags);
#endif

  struct QueueEntry {
    Rc<BufferAllocation> allocation;
    uint64_t will_free_at;
  };

  /**
   * readonly
   */
  Buffer *buffer;

private:
  Flags<BufferAllocationFlag> flags_;
  std::atomic<uint32_t> refcount_ = {0u};
  /* ml681: a deque, not a queue, purely so the retained set can be WALKED --
   * eligible vs ineligible cannot be separated without iterating, and that
   * distinction is the whole question. FIFO discipline is unchanged
   * (push_back / pop_front). */
  std::deque<QueueEntry> fifo;
public:
  uint32_t census_id_ = 0;      /* ml681: index into the per-instance stats */
private:
  dxmt::mutex mutex_;
#if defined(DXMT_IOS) && defined(_WIN64)
  const uint32_t requested_slices_, keep_override_;
  opt::DynamicReuseWindow reuse_;
#endif
  Rc<BufferAllocation> name_;
  uint32_t name_suballocation_ = 0;
#if defined(DXMT_IOS) && defined(_WIN64)
  // A deferred list may release its last reference on the encoding thread.
  // The immediate context checks ownership on its lock-free append path.
  std::atomic<bool> owned_by_command_list_{false};
#else
  bool owned_by_command_list_ = false;
#endif
  bool trimmed_last_ = false;      /* ml685: trim-regret latch */
#if defined(DXMT_IOS) && defined(_WIN64)
  using Pass = opt::DynamicReuseWindow::Pass;
  size_t trimLocked(uint64_t coherent_seq_id, opt::MemoryPressureTier pressure,
                    std::vector<Rc<BufferAllocation>> &out, Pass pass = Pass::Forced);
#else
  size_t trimLocked(uint64_t coherent_seq_id, opt::MemoryPressureTier pressure, std::vector<Rc<BufferAllocation>> &out);
#endif
};

class DynamicLinearTexture {
public:
  void incRef();
  void decRef();

  Rc<TextureAllocation> allocate(uint64_t coherent_seq_id);
  void updateImmediateName(uint64_t current_seq_id, Rc<TextureAllocation> &&allocation, bool owned_by_command_list);
  void recycle(uint64_t current_seq_id, Rc<TextureAllocation> &&allocation);
  size_t trim(uint64_t coherent_seq_id, opt::MemoryPressureTier pressure);
  static size_t trimAll(uint64_t coherent_seq_id, opt::MemoryPressureTier pressure);
  static void setPressureTier(opt::MemoryPressureTier pressure);
  static opt::MemoryPressureTier currentPressureTier();

  ~DynamicLinearTexture();

  Rc<TextureAllocation>
  immediateName() {
    return name_;
  };

  void *
  mappedMemory() {
    return name_->mappedMemory;
  }

  DynamicLinearTexture(Texture *buffer, Flags<TextureAllocationFlag> flags);

  struct QueueEntry {
    Rc<TextureAllocation> allocation;
    uint64_t will_free_at;
  };
  /**
   * readonly
   */
  Texture *texture;

private:
  Flags<TextureAllocationFlag> flags_;
  std::atomic<uint32_t> refcount_ = {0u};
  std::deque<QueueEntry> fifo;
  dxmt::mutex mutex_;
  Rc<TextureAllocation> name_;
  bool owned_by_command_list_ = false;
  size_t trimLocked(uint64_t coherent_seq_id, opt::MemoryPressureTier pressure, std::vector<Rc<TextureAllocation>> &out);
};

} // namespace dxmt
