#include "d3d11_multithread.hpp"
#include "dxmt_opt_policy.hpp"
#include "thread.hpp"
#include "util_bit.hpp"
#include "util_likely.hpp"
#include <atomic>

namespace dxmt {

void d3d11_device_mutex::lock() {
  if (!protected_)
    return;
  uint32_t tid = dxmt::this_thread::get_id();
  uint32_t expected = 0;
  uint32_t spin = 0;
  while(!owner_.compare_exchange_weak(expected, tid, std::memory_order_acquire)) {
    if (unlikely(expected == tid))
      break;
    // Two-phase spin-then-yield so long GPU waits on another thread do not burn
    // 100% of an Apple Silicon core or starve the encode/finish threads.
    while (owner_.load(std::memory_order_relaxed)) {
      if (opt::ShouldYieldSpinLock(spin)) {
        dxmt::this_thread::yield();
      } else {
        ++spin;
#if defined(DXMT_ARCH_ARM64) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
        __asm__ __volatile__("yield");
#elif defined(DXMT_ARCH_X86) || defined(__i386__) || defined(__x86_64__)
        __builtin_ia32_pause();
#else
        dxmt::this_thread::yield();
#endif
      }
    }
    expected = 0;
  }
  counter_++;
}
void d3d11_device_mutex::unlock() noexcept {
  if (!protected_)
    return;
  counter_--;
  if (likely(counter_ == 0))
    owner_.store(0, std::memory_order_release);
}

bool d3d11_device_mutex::set_protected(bool Protected) {
  bool ret = protected_;
  protected_ = Protected;
  if (ret && !Protected) {
    counter_ = 0;
    owner_.store(0, std::memory_order_release);
  }
  return ret;
}
bool d3d11_device_mutex::get_protected() { return protected_; }

}; // namespace dxmt