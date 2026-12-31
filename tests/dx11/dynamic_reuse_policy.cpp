// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 GeekerwanLab
// Additional permission under GPL section 7: Madeira Converter Exception, see LICENSE-MADEIRA.md.

// Host-only regression for the production retention policy. No D3D or Metal device required.
#include "../../src/dxmt/DeckDynamicReuse.hpp"
#include <cassert>

using Window = dxmt::opt::DynamicReuseWindow;
using Pass = Window::Pass;
using Tier = dxmt::opt::MemoryPressureTier;

static auto batch(uint64_t fence) {
  return [fence](size_t) { return fence; };
}

static void sharedBudget() {
  // Each extra 64 KiB object consumes one of 512 normal or 384 warning slots.
  Window first(65536, 4096), second(65536, 4096);
  assert(first.keep(64, Tier::Normal, Pass::Hit, 10, 1024, batch(10)) == 64 + 512);
  assert(second.keep(64, Tier::Normal, Pass::Hit, 10, 1024, batch(10)) == 64);
  assert(Window::reservedBytes() == 32 * 1024 * 1024);

  assert(first.keep(8, Tier::Warn, Pass::Forced, 10, 1024, batch(10)) == 8);
  assert(first.keep(8, Tier::Warn, Pass::RepeatWarn, 10, 1024, batch(10)) == 8);
  assert(second.keep(8, Tier::Warn, Pass::Hit, 10, 1024, batch(10)) == 8 + 384);
  assert(Window::reservedBytes() == 24 * 1024 * 1024);
  assert(second.keep(0, Tier::Critical, Pass::Hit, 10, 1024, batch(10)) == 0);
  assert(Window::reservedBytes() == 0);
}

static void warningExpiry() {
  Window names(1024, 4096);
  // One stale prefix entry, twelve recent completions and twenty pending entries.
  auto fences = [](size_t i) { return i == 0 ? 90u : i <= 12 ? 100u : 109u; };
  assert(names.keep(8, Tier::Warn, Pass::Hit, 100, 33, fences) == 12);
  assert(Window::reservedBytes() == 4 * 4096);

  // The poll can protect fresh completions at age nine, but cannot renew the hit.
  auto remaining = [&](size_t i) { return fences(i + 1); };
  assert(names.keep(8, Tier::Warn, Pass::RepeatWarn, 109, 32, remaining) == 32);
  assert(names.keep(8, Tier::Warn, Pass::RepeatWarn, 110, 32, remaining) == 8);
  assert(Window::reservedBytes() == 0);
}

static void packedCharge() {
  // 4112 rounds up to 4352 bytes. Only 15 such slices fit in a 64 KiB page.
  Window names(4112, 32);
  assert(names.promote(4112, 16, 15) == 1);
  assert(names.keep(8, Tier::Warn, Pass::Hit, 11, 12, batch(11)) == 12);
  assert(Window::reservedBytes() == 4 * 4352);
  assert(names.promote(4112, 16, 16) == 15);
  assert(Window::reservedBytes() == 0);
  assert(names.coldObjects(8) == 0);
  assert(names.keep(0, Tier::Warn, Pass::Hit, 12, 12, batch(12)) == 2);
  assert(Window::reservedBytes() == 2 * 15 * 4352);
}

int main() {
  sharedBudget();
  warningExpiry();
  packedCharge();
  assert(Window::reservedBytes() == 0);
}
