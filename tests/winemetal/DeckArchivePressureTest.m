// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 GeekerwanLab
// Additional permission under GPL section 7: Madeira Converter Exception, see LICENSE-MADEIRA.md.
// Exercise the restored op 40 and game config with deterministic Mach snapshots.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <mach/mach.h>
#include <stdatomic.h>
#include <time.h>
#include "madeira_cfg.h"

#define MIB (1ull << 20)
static uint64_t now_ns = 1000000000ull;
static task_vm_info_data_t vm;
static mach_msg_type_number_t revision = TASK_VM_INFO_COUNT;
static kern_return_t result = KERN_SUCCESS;
static _Atomic unsigned reads;

static kern_return_t sample_vm(task_flavor_t flavor, task_info_t info, mach_msg_type_number_t *count) {
  assert(flavor == TASK_VM_INFO && *count >= revision);
  atomic_fetch_add(&reads, 1);
  *count = revision;
  memcpy(info, &vm, revision * sizeof(natural_t));
  return result;
}

#define task_info(task, flavor, info, count) sample_vm(flavor, info, count)
#define clock_gettime_nsec_np(clock) now_ns
#include "DeckPipelineArchive.h"
#undef task_info
#undef clock_gettime_nsec_np

static void config(const char *file, unsigned enabled) {
  FILE *f = fopen(file, "w");
  assert(f);
  assert(fprintf(f, "adaptive-gpu-pressure = %u\n", enabled) > 0);
  assert(fclose(f) == 0);
}

static void expect(uint64_t mb, uint32_t tier) {
  uint64_t p = UINT64_MAX, l = UINT64_MAX;
  assert(deck_arch_ctl_op40(&p, &l) == (mb > 0 || getenv("MADEIRA_MEM_PRESSURE_OVERRIDE") != NULL));
  assert(p == mb && l == tier);
}

static void begin_session(void) {
  deck_arch_pressure_begin(madeira_cfg_bool("adaptive-gpu-pressure", 0));
}

static void at(uint64_t limit_mb, uint64_t left_mb, uint32_t tier) {
  vm.phys_footprint = (limit_mb - left_mb) * MIB;
  vm.limit_bytes_remaining = left_mb * MIB;
  now_ns += 100000000ull;
  expect(limit_mb - left_mb, tier);
}

int main(void) {
  char root[] = "/tmp/deck-pressure.XXXXXX";
  assert(mkdtemp(root) && chdir(root) == 0);
  setenv("MADEIRA_DOCS_DIR", root, 1);
  setenv("MADEIRA_CFG_GAME", "game.cfg", 1);
  unsetenv("MADEIRA_MEM_PRESSURE_OVERRIDE");
  unsetenv("MADEIRA_MEM_PRESSURE_L1_MB");
  unsetenv("MADEIRA_MEM_PRESSURE_L2_MB");
  unsetenv("MADEIRA_MEM_PRESSURE_L3_MB");

  // Default path keeps strict comparisons and live footprint reporting.
  const unsigned fixed[] = {5500, 6200, 6800};
  for (unsigned i = 0; i < 3; ++i) {
    vm.phys_footprint = fixed[i] * MIB;
    vm.limit_bytes_remaining = MIB;
    expect(fixed[i], i);
    vm.phys_footprint += MIB;
    expect(fixed[i] + 1, i + 1);
  }
  config("bcd.cfg", 1);
  config("game.cfg", 0);
  begin_session();
  at(6144, 100, 1);
  config("bcd.cfg", 0);
  config("game.cfg", 1);
  at(6144, 100, 1); // prior session retains its choice until reset
  begin_session();
  at(6144, 200, 3); // reading the old profile between launches cannot pin it
  begin_session();

  // Enter immediately, leave only after an extra 128 MiB has been recovered.
  at(6144, 1025, 0);
  at(6144, 1024, 1);
  at(6144, 1152, 1);
  at(6144, 1153, 0);
  at(6144, 513, 1);
  at(6144, 512, 2);
  at(6144, 640, 2);
  at(6144, 641, 1);
  at(6144, 256, 3);
  at(6144, 384, 3);
  at(6144, 385, 2);
  for (unsigned i = 0; i < 10; ++i) at(6144, 0, 3); // confirmed exhaustion
  at(6144, 0, 1); // stale ceiling despite repeated zero readings
  at(4096, 170, 3);
  at(4095, 1, 0);
  at(8193, 3200, 0);
  assert(g_deck_pressure_sample.limit == 0);
  at(6144, 0, 1);
  vm.limit_bytes_remaining = UINT64_MAX;
  now_ns += 100000000ull;
  expect(6144, 1);
  revision = TASK_VM_INFO_REV3_COUNT;
  at(6144, 100, 1);
  revision = TASK_VM_INFO_REV0_COUNT;
  now_ns += 100000000ull;
  expect(0, 0);
  revision = TASK_VM_INFO_COUNT;
  result = KERN_FAILURE;
  now_ns += 100000000ull;
  expect(0, 0);
  result = KERN_SUCCESS;

  // Explicit settings take effect even mid-sample, including a forced zero.
  at(6144, 244, 3);
  setenv("MADEIRA_MEM_PRESSURE_OVERRIDE", "", 1);
  setenv("MADEIRA_MEM_PRESSURE_L2_MB", "not-a-number", 1);
  expect(5900, 3);
  unsetenv("MADEIRA_MEM_PRESSURE_L2_MB");
  for (unsigned i = 0; i < 4; ++i) {
    char value[] = {(char)('0' + i), 0};
    setenv("MADEIRA_MEM_PRESSURE_OVERRIDE", value, 1);
    expect(5900, i);
  }
  unsetenv("MADEIRA_MEM_PRESSURE_OVERRIDE");
  setenv("MADEIRA_MEM_PRESSURE_L1_MB", "6000", 1);
  expect(5900, 0);
  unsetenv("MADEIRA_MEM_PRESSURE_L1_MB");
  setenv("MADEIRA_MEM_PRESSURE_L2_MB", "5800", 1);
  expect(5900, 2);
  unsetenv("MADEIRA_MEM_PRESSURE_L2_MB");
  setenv("MADEIRA_MEM_PRESSURE_L3_MB", "5900", 1);
  expect(5900, 1);
  unsetenv("MADEIRA_MEM_PRESSURE_L3_MB");
  expect(5900, 3);

  // Archive workers and op 40 share one coherent sample every 100 ms.
  vm.phys_footprint = 4000 * MIB;
  vm.limit_bytes_remaining = 2144 * MIB;
  now_ns += 99999999ull;
  expect(5900, 3);
  atomic_store(&reads, 0);
  ++now_ns;
  dispatch_apply(4096, DISPATCH_APPLY_AUTO, ^(size_t i) {
    if (i & 1) expect(4000, 0);
    else assert(deck_arch_pressure_level(NULL) == 0);
  });
  assert(atomic_load(&reads) == 1);

  // No sample, hysteresis or opt-in may survive into another game.
  at(6144, 128, 3);
  assert(unlink("game.cfg") == 0);
  begin_session();
  expect(6016, 1);
  atomic_store(&reads, 0);
  dispatch_apply(4096, DISPATCH_APPLY_AUTO, ^(size_t i) {
    (void)i;
    expect(6016, 1);
  });
  assert(atomic_load(&reads) == 4096);
  assert(unlink("bcd.cfg") == 0 && chdir("/") == 0 && rmdir(root) == 0);
  puts("PASS op 40 fixed, adaptive, fallbacks, overrides, session reset and 4096 reads / 1 sample");
  return 0;
}
