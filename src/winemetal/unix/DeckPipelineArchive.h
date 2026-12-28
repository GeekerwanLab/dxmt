// SPDX-License-Identifier: GPL-3.0-only
/* Dual-generation persistent Metal pipeline archive (Metal 4 chunked MTL4Archive
 * with serializer/compiler rotation + Metal 3 MTLBinaryArchive fallback) and
 * MadeiraCtl ops 40..43 for unified D3D12 + DXMT D3D11/D3D9 pipeline caching.
 *
 * All definitions are static / C structs (no Objective-C @interface classes)
 * so embedding into winemetal_unix.c exports zero extra symbols. */
#ifndef DECK_PIPELINE_ARCHIVE_H
#define DECK_PIPELINE_ARCHIVE_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

#include <dirent.h>
#include <errno.h>
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#if defined(__IPHONE_26_0) || defined(__MAC_26_0)
#define DECK_ARCH_HAS_MTL4_SDK 1
#else
#define DECK_ARCH_HAS_MTL4_SDK 0
#endif

#if __has_feature(objc_arc)
#define DECK_ARCH_RETAIN_TO_VOID(obj) ((obj) ? (void *)CFBridgingRetain((obj)) : NULL)
#define DECK_ARCH_LOAD_ID(ptr) ((ptr) ? (__bridge id)(ptr) : nil)
#define DECK_ARCH_RELEASE_VOID(ptr) \
  do {                              \
    if (ptr) {                      \
      CFRelease((CFTypeRef)(ptr));  \
      (ptr) = NULL;                 \
    }                               \
  } while (0)
#define DECK_ARCH_CONSUME_ID(ptr) ((ptr) ? CFBridgingRelease((CFTypeRef)(ptr)) : nil)
#define DECK_ARCH_OBJ_RETAIN(obj) (obj)
#define DECK_ARCH_OBJ_RELEASE(obj) ((void)(obj))
#else
#define DECK_ARCH_RETAIN_TO_VOID(obj) ((obj) ? (void *)[(id)(obj) retain] : NULL)
#define DECK_ARCH_LOAD_ID(ptr) ((id)(ptr))
#define DECK_ARCH_RELEASE_VOID(ptr) \
  do {                              \
    if (ptr) {                      \
      [(id)(ptr) release];          \
      (ptr) = NULL;                 \
    }                               \
  } while (0)
#define DECK_ARCH_CONSUME_ID(ptr) ((id)(ptr))
#define DECK_ARCH_OBJ_RETAIN(obj) [(id)(obj) retain]
#define DECK_ARCH_OBJ_RELEASE(obj) \
  do {                             \
    if (obj) [(id)(obj) release];  \
  } while (0)
#endif

#define DECK_ARCH_DEFAULT_CHUNK 128u
#define DECK_ARCH_DEFAULT_MAX_MB 1024u
#define DECK_ARCH_DEFAULT_ROTATE 4096u
#define DECK_ARCH_M4_DEFAULT_INFLIGHT 2u
#define DECK_ARCH_M3_SLOTS 4u
#define DECK_ARCH_IDLE_FLUSH_NS 10000000000ull
#define DECK_ARCH_BLOOM_WORDS 128u /* 1024 B = 8192 bits, k=4 hashes */
#define DECK_ARCH_BLOOM_MAGIC 0x4D4C4234u
#define DECK_ARCH_BLOOM_VER 1u

struct deck_arch_bloom_disk {
  uint32_t magic;
  uint32_t version;
  uint32_t words;
  uint32_t count;
  uint64_t bits[DECK_ARCH_BLOOM_WORDS];
};

struct deck_arch_m4_chunk_meta {
  int bloom_complete;
  uint64_t bloom[DECK_ARCH_BLOOM_WORDS];
};

struct deck_arch_m4_snap {
  void *archives_ref; /* retained NSArray<id<MTL4Archive>> */
  uint32_t count;
  struct deck_arch_m4_chunk_meta *meta;
  _Atomic uint64_t refcount;
};

/* Per-generation refcounted compiler/serializer slot so capture_lock is held
 * only for pointer swap/acquire (~ns), never across 50-500 ms PSO compilation. */
struct deck_arch_m4_comp_slot {
  void *ser_ref;  /* id<MTL4PipelineDataSetSerializer>, NULL for compile-only */
  void *comp_ref; /* id<MTL4Compiler> */
  int is_capturing;
  _Atomic uint64_t active_compiles;
  _Atomic uint64_t captured_count;
  _Atomic int detached;
  pthread_mutex_t wait_lock;
  pthread_cond_t wait_cond;
  _Atomic uint64_t bloom[DECK_ARCH_BLOOM_WORDS];
};

struct deck_archive_stats {
  uint64_t mode;       /* 0 = inactive, 3 = Metal 3, 4 = Metal 4 */
  uint64_t chunks;     /* loaded read-only archive chunks */
  uint64_t hits;       /* archive lookup hits */
  uint64_t misses;     /* archive lookup misses (compiled) */
  uint64_t rotations;  /* MTL4Compiler rotations / chunk flushes */
  uint64_t evictions;  /* pruned, corrupt, or cap-dropped chunks */
  uint64_t disk_bytes; /* persisted archive bytes on disk */
  uint64_t pending;    /* pipelines captured and waiting for flush */
};

struct deck_arch_m3_slot {
  os_unfair_lock lock;
  void *open_ref;
  unsigned n;
  uint64_t last_ns;
};

struct deck_pipeline_archive {
  char base_dir[1024];
  char sub_dir[1280];

  _Atomic int named;      /* 0 none, 1 writing, 2 ready */
  _Atomic int dir_source; /* 0 none, 1 auto/dxmt, 2 explicit/d3d12 */
  _Atomic int loaded;     /* 0 unloaded, 1 loading, 2 loaded */
  _Atomic int mode;       /* 0 inactive, 3 Metal 3, 4 Metal 4 */
  _Atomic int closing;
  _Atomic int disk_cap_reached;
  _Atomic int warmup_scheduled; /* 0 = not yet, 1 = scheduled/done */
  _Atomic uint64_t warmup_inflight;

  pthread_mutex_t init_lock;
  pthread_rwlock_t capture_lock;
  pthread_mutex_t state_lock;
  pthread_mutex_t flush_lock;
  pthread_mutex_t warmup_lock;
  pthread_cond_t warmup_cond;

  void *device_ref;

  /* Metal 4 chunked archive state (stored as void * to stay clean on iOS 18 min target) */
  void *m4_archives_ref;
  void *m4_snapshot_ref;    /* non-owning mirror of m4_snap_ptr->archives_ref under state_lock */
  void *m4_serializer_ref;  /* non-owning mirror of m4_cap_slot->ser_ref under capture_lock */
  void *m4_capture_comp_ref;/* non-owning mirror of m4_cap_slot->comp_ref under capture_lock */
  void *m4_compile_comp_ref;/* non-owning mirror of m4_comp_slot->comp_ref under capture_lock */
  struct deck_arch_m4_snap *m4_snap_ptr;
  struct deck_arch_m4_comp_slot *m4_cap_slot;
  struct deck_arch_m4_comp_slot *m4_comp_slot;
  _Atomic uint32_t m4_mru_chunk;
  _Atomic uint64_t m4_bloom_skips;
  void *m4_flush_q_ref;
  pthread_mutex_t m4_inflight_lock;
  pthread_cond_t m4_inflight_cond;
  uint32_t m4_inflight;
  uint32_t m4_max_inflight;
  _Atomic uint32_t m4_inflight_atomic;
  _Atomic uint64_t m4_inflight_pipes;
  _Atomic uint64_t m4_async_flushes;
  _Atomic uint64_t m4_backpressure_waits;
  _Atomic uint64_t m4_compile_misses;
  _Atomic uint64_t m4_last_pressure_rot;

  /* Metal 3 fallback state */
  void *m3_list_ref;
  void *m3_q_ref;
  void *m3_open_ref;
  unsigned m3_open_n;
  uint64_t m3_last_add_ns;
  struct deck_arch_m3_slot m3_slots[DECK_ARCH_M3_SLOTS];

  /* Per-instance cancellable idle flush timer */
  void *timer_q_ref;
  void *idle_timer_ref;
  _Atomic uint64_t last_capture_ns;
  _Atomic int timer_armed;

  /* Runtime configuration */
  uint32_t chunk_limit;
  uint64_t max_bytes;
  uint32_t rotate_every;
  int inline_m3;
  int force_m3;

  /* Counters & telemetry */
  _Atomic uint64_t pending_count;
  _Atomic uint64_t next_chunk_idx;
  _Atomic uint64_t flushed_bytes;
  _Atomic uint64_t hits;
  _Atomic uint64_t misses;
  _Atomic uint64_t rotations;
  _Atomic uint64_t evictions;
  _Atomic uint64_t hit_ns;
  _Atomic uint64_t miss_ns;
  _Atomic uint64_t lookup_ns;
  _Atomic uint64_t m3_added;
  _Atomic uint64_t m3_add_failed;
  _Atomic uint64_t m3_inline;
  _Atomic uint64_t last_log_total;
};

static const char kDeckArchFnMetaKey = 0;
static _Atomic uint64_t g_deck_arch_fn_lib_expired = 0;

static inline uint64_t deck_arch_fn_lib_expired_count(void) {
  return atomic_load_explicit(&g_deck_arch_fn_lib_expired, memory_order_relaxed);
}

static inline uint64_t deck_arch_now_ns(void) {
  return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static uint64_t deck_arch_env_u64(const char *name, uint64_t def, uint64_t min_v, uint64_t max_v) {
  const char *s = getenv(name);
  char *end = NULL;
  unsigned long long v;
  if (!s || !*s || *s == '-') return def;
  errno = 0;
  v = strtoull(s, &end, 10);
  if (errno || end == s || *end) return def;
  if (v == 0 && min_v == 0) return 0;
  if (v < min_v) return min_v;
  if (v > max_v) return max_v;
  return (uint64_t)v;
}

static int deck_arch_env_bool(const char *name, int def) {
  const char *s = getenv(name);
  if (!s || !*s) return def;
  return strcmp(s, "0") != 0;
}

/* TASK_VM_INFO rev4 returns the same headroom as os_proc_available_memory()
 * alongside the footprint. Keep an absent field distinct from zero headroom. */
static uint64_t deck_arch_read_footprint(uint64_t *remaining) {
  task_vm_info_data_t info;
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (remaining) *remaining = UINT64_MAX;
  if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS ||
      count < TASK_VM_INFO_REV1_COUNT)
    return 0;
  if (remaining && count >= TASK_VM_INFO_REV4_COUNT) *remaining = info.limit_bytes_remaining;
  return (uint64_t)info.phys_footprint;
}

static uint64_t deck_arch_phys_footprint_bytes(void) {
  return deck_arch_read_footprint(NULL);
}

/* Memory pressure tiers (default thresholds in MiB: 5500 / 6200 / 6800).
 * Supports env overrides for deterministic unit tests. */
static uint32_t deck_arch_fixed_pressure(uint64_t mb) {
  const char *ov = getenv("MADEIRA_MEM_PRESSURE_OVERRIDE");
  if (ov && *ov && ov[0] >= '0' && ov[0] <= '3' && ov[1] == '\0')
    return (uint32_t)(ov[0] - '0');
  {
    uint64_t l1 = deck_arch_env_u64("MADEIRA_MEM_PRESSURE_L1_MB", 5500, 1, 1048576);
    uint64_t l2 = deck_arch_env_u64("MADEIRA_MEM_PRESSURE_L2_MB", 6200, 1, 1048576);
    uint64_t l3 = deck_arch_env_u64("MADEIRA_MEM_PRESSURE_L3_MB", 6800, 1, 1048576);
    if (mb > l3) return 3u;
    if (mb > l2) return 2u;
    if (mb > l1) return 1u;
  }
  return 0u;
}

/* One snapshot for archive workers and op 40. The notification tier is still
 * merged by the caller on every op 40, even between samples. */
struct deck_arch_pressure_sample {
  uint64_t ns, confirmed_ns, mb, limit;
  uint32_t tier;
};
static os_unfair_lock g_deck_pressure_lock = OS_UNFAIR_LOCK_INIT;
static _Atomic int g_deck_pressure_enabled;
static struct deck_arch_pressure_sample g_deck_pressure_sample;

/* The host publishes the new game's choice only after both config paths
 * are ready. A late archive worker must not cache the previous game's file. */
static void deck_arch_pressure_begin(int enabled) {
  os_unfair_lock_lock(&g_deck_pressure_lock);
  g_deck_pressure_sample = (struct deck_arch_pressure_sample){0};
  atomic_store_explicit(&g_deck_pressure_enabled, !!enabled, memory_order_release);
  os_unfair_lock_unlock(&g_deck_pressure_lock);
}

/* Opt-in for constrained processes. Only tighten the existing tiers when
 * the reported limit is plausible. Zero alone cannot distinguish a missing
 * limit from exhaustion. Keep a recent confirmed ceiling at exhaustion. */
static uint64_t deck_arch_pressure_limit(uint64_t foot, uint64_t left, uint64_t now,
                                         struct deck_arch_pressure_sample prev) {
  const uint64_t max = 8192ull << 20;
  if (!foot || foot > max || left > max - foot) return 0;
  if (!left)
    return prev.limit && foot >= prev.limit && now - prev.confirmed_ns <= 1000000000ull ? prev.limit : 0;
  return foot + left >= (4096ull << 20) ? foot + left : 0;
}

static uint32_t deck_arch_live_pressure(uint64_t *out_phys_mb) {
  uint64_t mb = deck_arch_phys_footprint_bytes() >> 20;
  if (out_phys_mb) *out_phys_mb = mb;
  return deck_arch_fixed_pressure(mb);
}

static uint32_t deck_arch_pressure_level(uint64_t *out_phys_mb) {
  if (atomic_load_explicit(&g_deck_pressure_enabled, memory_order_acquire) == 0)
    return deck_arch_live_pressure(out_phys_mb);

  const char *ov = getenv("MADEIRA_MEM_PRESSURE_OVERRIDE");
  int manual = (ov && ov[0] >= '0' && ov[0] <= '3' && ov[1] == '\0') ||
               deck_arch_env_u64("MADEIRA_MEM_PRESSURE_L1_MB", 0, 1, 1048576) ||
               deck_arch_env_u64("MADEIRA_MEM_PRESSURE_L2_MB", 0, 1, 1048576) ||
               deck_arch_env_u64("MADEIRA_MEM_PRESSURE_L3_MB", 0, 1, 1048576);
  os_unfair_lock_lock(&g_deck_pressure_lock);
  int enabled = atomic_load_explicit(&g_deck_pressure_enabled, memory_order_relaxed);
  if (!enabled || manual) {
    g_deck_pressure_sample = (struct deck_arch_pressure_sample){0};
    os_unfair_lock_unlock(&g_deck_pressure_lock);
    return deck_arch_live_pressure(out_phys_mb);
  }

  uint64_t now = deck_arch_now_ns();
  struct deck_arch_pressure_sample prev = g_deck_pressure_sample, cur = prev;
  uint64_t left = 0;
  if (!prev.ns || now - prev.ns >= 100000000ull) {
    uint64_t foot = deck_arch_read_footprint(&left);
    cur.ns = now;
    cur.mb = foot >> 20;
    cur.limit = deck_arch_pressure_limit(foot, left, now, prev);
    if (cur.limit && left) cur.confirmed_ns = now;
    cur.tier = deck_arch_fixed_pressure(cur.mb);
    /* Enter at 1/6, 1/12 and 1/24 of the limit remaining. Recover
     * 128 MiB more before backing off to avoid repeated pool trims. */
    while (cur.limit && cur.tier < 3) {
      uint64_t threshold = cur.limit / (6u << cur.tier);
      if (prev.limit && prev.tier > cur.tier) threshold += 128ull << 20;
      if (left > threshold) break;
      ++cur.tier;
    }
    g_deck_pressure_sample = cur;
  }
  os_unfair_lock_unlock(&g_deck_pressure_lock);

  if (!prev.ns || cur.tier != prev.tier || !!cur.limit != !!prev.limit)
    fprintf(stderr, "[wmt] adaptive-gpu-pressure fp=%llu left=%llu limit=%llu MiB tier=%u%s\n",
            cur.mb, cur.limit ? left >> 20 : 0ull, cur.limit >> 20, cur.tier, cur.limit ? "" : " fixed");
  if (out_phys_mb) *out_phys_mb = cur.mb;
  return cur.tier;
}

/* Mirrors dxmt/src/winemetal/unix/cache.c madeira_cache_salt() so Metal 4 and
 * Metal 3 archives stay isolated across float/shader-conversion experiments. */
static uint64_t deck_arch_cache_salt(void) {
  const char *a = getenv("MADEIRA_PS_CLAMP");
  const char *b = getenv("MADEIRA_PRECISE_MINMAX");
  int clamp = a ? atoi(a) : 0;
  int salt;
  static const char *const gow[4] = {
      "MADEIRA_TGSM_SYNC",
      "MADEIRA_SAMPLE_L_BIAS",
      "MADEIRA_PRECISE_MATH",
      "MADEIRA_BOUNDS_EXTRA",
  };
  if (clamp < 0 || clamp > 2) clamp = 0;
  salt = clamp * 10 + (b && b[0] == '1');
  for (int i = 0; i < 4; i++) {
    const char *v = getenv(gow[i]);
    if (v && v[0] == '1') salt += 1000 << i;
  }
  return (uint64_t)salt * 1000000ull;
}

static uint32_t deck_arch_gpu_family(id<MTLDevice> dev) {
  uint32_t fam = 0;
  if (!dev) return 0;
#if defined(__IPHONE_27_0) || defined(__MAC_27_0)
  if (!fam && [dev supportsFamily:(MTLGPUFamily)1011]) fam = 11;
#endif
#if defined(__IPHONE_26_0) || defined(__MAC_26_0)
  if (!fam && [dev supportsFamily:(MTLGPUFamily)1010]) fam = 10;
#endif
  if (!fam && [dev supportsFamily:MTLGPUFamilyApple9]) fam = 9;
  if (!fam && [dev supportsFamily:MTLGPUFamilyApple8]) fam = 8;
  if (!fam && [dev supportsFamily:MTLGPUFamilyApple7]) fam = 7;
  if (!fam && [dev supportsFamily:MTLGPUFamilyApple6]) fam = 6;
  if (!fam && [dev supportsFamily:MTLGPUFamilyApple5]) fam = 5;
  if ([dev supportsFamily:MTLGPUFamilyMetal3]) fam |= 0x100u;
#if DECK_ARCH_HAS_MTL4_SDK
  if (@available(iOS 26.0, macOS 26.0, *)) {
    if ([dev supportsFamily:MTLGPUFamilyMetal4]) fam |= 0x200u;
  }
#endif
  return fam;
}

static uint32_t deck_arch_fnv32(const char *s) {
  uint32_t h = 2166136261u;
  if (!s) return h;
  while (*s) {
    h ^= (uint8_t)(*s++);
    h *= 16777619u;
  }
  return h;
}

static void deck_arch_os_build(char *buf, size_t cap) {
  size_t sz = cap > 0 ? cap - 1 : 0;
  if (!buf || cap < 2) return;
  if (sysctlbyname("kern.osversion", buf, &sz, NULL, 0) != 0 || sz == 0) {
    snprintf(buf, cap, "unknown");
    return;
  }
  buf[sz < cap ? sz : cap - 1] = '\0';
  for (size_t i = 0; buf[i]; i++) {
    char c = buf[i];
    int ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
             (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
    if (!ok) buf[i] = '_';
  }
}

/* Attach (library, name[, constantValues]) to an id<MTLFunction> so Metal 4
 * can construct MTL4LibraryFunctionDescriptor / MTL4SpecializedFunctionDescriptor
 * directly from existing WineMetal function handles without extra ObjC classes. */
static void deck_arch_tag_function(id<MTLFunction> fn, id<MTLLibrary> lib,
                                   NSString *name, MTLFunctionConstantValues *values) {
  if (!fn || !lib || !name) return;
  @autoreleasepool {
    /* A Metal library can cache its functions. Do not create the cycle
     * library -> function -> associated metadata -> library. The weak
     * table owns no library and is never mutated after publication. */
    NSHashTable *source = [NSHashTable weakObjectsHashTable];
    [source addObject:lib];
    NSString *name_copy = [name copy];
    NSArray *meta = nil;
    if (values) {
      MTLFunctionConstantValues *val_copy = [values copy];
      meta = [[NSArray alloc] initWithObjects:source, name_copy, val_copy, nil];
      DECK_ARCH_OBJ_RELEASE(val_copy);
    } else {
      meta = [[NSArray alloc] initWithObjects:source, name_copy, nil];
    }
    DECK_ARCH_OBJ_RELEASE(name_copy);
    if (meta) {
      objc_setAssociatedObject(fn, &kDeckArchFnMetaKey, meta, OBJC_ASSOCIATION_RETAIN);
      DECK_ARCH_OBJ_RELEASE(meta);
    }
  }
}

#if DECK_ARCH_HAS_MTL4_SDK
static API_AVAILABLE(ios(26.0), macos(26.0))
MTL4FunctionDescriptor *deck_arch_make_mtl4_fn_retained(id<MTLFunction> fn) {
  NSArray *meta;
  MTL4LibraryFunctionDescriptor *lf;
  if (!fn) return nil;
  meta = (NSArray *)objc_getAssociatedObject(fn, &kDeckArchFnMetaKey);
  if (!meta || meta.count < 2) return nil;
  /* Take one strong snapshot inside a local autorelease pool so MRC callers
   * on Wine threads never leak an autoreleased MTLLibrary. The original
   * MTLFunction remains usable on the direct pipeline path if expired. */
  @autoreleasepool {
    id<MTLLibrary> library = [(NSHashTable *)meta[0] anyObject];
    if (!library) {
      atomic_fetch_add_explicit(&g_deck_arch_fn_lib_expired, 1ull, memory_order_relaxed);
      return nil;
    }
    lf = [[MTL4LibraryFunctionDescriptor alloc] init];
    lf.library = library;
    lf.name = (NSString *)meta[1];
  }
  if (meta.count >= 3) {
    MTL4SpecializedFunctionDescriptor *sf = [[MTL4SpecializedFunctionDescriptor alloc] init];
    sf.functionDescriptor = lf;
    sf.constantValues = (MTLFunctionConstantValues *)meta[2];
    DECK_ARCH_OBJ_RELEASE(lf);
    return sf;
  }
  return lf;
}
#endif

static int deck_arch_device_supports_mtl4(id<MTLDevice> dev) {
#if DECK_ARCH_HAS_MTL4_SDK
  if (!dev) return 0;
  if (@available(iOS 26.0, macOS 26.0, *)) {
    return [dev respondsToSelector:@selector(newCompilerWithDescriptor:error:)] &&
           [dev respondsToSelector:@selector(newArchiveWithURL:error:)] &&
           [dev respondsToSelector:@selector(newPipelineDataSetSerializerWithDescriptor:)];
  }
#else
  (void)dev;
#endif
  return 0;
}

static void deck_arch_init(struct deck_pipeline_archive *inst) {
  memset(inst, 0, sizeof *inst);
  pthread_mutex_init(&inst->init_lock, NULL);
  pthread_rwlock_init(&inst->capture_lock, NULL);
  pthread_mutex_init(&inst->state_lock, NULL);
  pthread_mutex_init(&inst->flush_lock, NULL);
  pthread_mutex_init(&inst->warmup_lock, NULL);
  pthread_cond_init(&inst->warmup_cond, NULL);
  pthread_mutex_init(&inst->m4_inflight_lock, NULL);
  pthread_cond_init(&inst->m4_inflight_cond, NULL);
  for (unsigned i = 0; i < DECK_ARCH_M3_SLOTS; i++)
    inst->m3_slots[i].lock = OS_UNFAIR_LOCK_INIT;
}

static int deck_arch_set_dir_with_source(struct deck_pipeline_archive *inst, const char *dir, int source) {
  int expect = 0;
  if (!inst || !dir || !*dir || strlen(dir) >= sizeof inst->base_dir) return 0;
  if (atomic_compare_exchange_strong(&inst->named, &expect, 1)) {
    strcpy(inst->base_dir, dir);
    atomic_store_explicit(&inst->dir_source, source, memory_order_relaxed);
    mkdir(inst->base_dir, 0755);
    atomic_store_explicit(&inst->named, 2, memory_order_release);
    return 1;
  }
  /* Wait briefly if another thread is finishing initial naming. */
  while (atomic_load_explicit(&inst->named, memory_order_acquire) == 1)
    sched_yield();
  /* Allow explicit D3D12 op 11 to supersede an unloaded DXMT auto-init directory. */
  if (source == 2 && atomic_load_explicit(&inst->dir_source, memory_order_acquire) == 1 &&
      atomic_load_explicit(&inst->loaded, memory_order_acquire) == 0) {
    pthread_mutex_lock(&inst->init_lock);
    if (atomic_load_explicit(&inst->loaded, memory_order_acquire) == 0 &&
        atomic_load_explicit(&inst->dir_source, memory_order_acquire) == 1) {
      strcpy(inst->base_dir, dir);
      mkdir(inst->base_dir, 0755);
      atomic_store_explicit(&inst->dir_source, 2, memory_order_release);
      pthread_mutex_unlock(&inst->init_lock);
      return 1;
    }
    pthread_mutex_unlock(&inst->init_lock);
  }
  return !strcmp(inst->base_dir, dir) || atomic_load_explicit(&inst->dir_source, memory_order_acquire) == source;
}

static int deck_arch_set_dir(struct deck_pipeline_archive *inst, const char *dir) {
  return deck_arch_set_dir_with_source(inst, dir, 2);
}

static int deck_arch_auto_init_dxmt(struct deck_pipeline_archive *inst, const char *tag) {
  if (!inst) return 0;
  if (!deck_arch_env_bool("MADEIRA_DXMT_PSO_ARCHIVE", 1)) return 0;
  if (atomic_load_explicit(&inst->named, memory_order_acquire) == 2) return 1;
  @autoreleasepool {
    char clean_tag[64];
    char dir[1024];
    const char *override_dir = getenv("MADEIRA_PSO_ARCHIVE_DIR");
    const char *docs = getenv("MADEIRA_DOCS_DIR");
    NSString *caches = nil;
    size_t ti = 0;
    if (tag && *tag) {
      for (const char *p = tag; *p && ti + 1 < sizeof clean_tag; p++) {
        char c = *p;
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_')
          clean_tag[ti++] = c;
      }
    }
    if (ti == 0) {
      strcpy(clean_tag, "dxmt");
    } else {
      clean_tag[ti] = '\0';
    }
    if (override_dir && *override_dir) {
      snprintf(dir, sizeof dir, "%s/%s", override_dir, clean_tag);
    } else {
      caches = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES).firstObject;
      if (caches && caches.length > 0) {
        snprintf(dir, sizeof dir, "%s/GLaDiOS-PipelineArchive/%s", caches.UTF8String, clean_tag);
      } else if (docs && *docs) {
        snprintf(dir, sizeof dir, "%s/GLaDiOS-PipelineArchive/%s", docs, clean_tag);
      } else {
        NSString *tmp = NSTemporaryDirectory();
        snprintf(dir, sizeof dir, "%s/GLaDiOS-PipelineArchive/%s",
                 tmp ? tmp.UTF8String : "/tmp", clean_tag);
      }
    }
    [[NSFileManager defaultManager] createDirectoryAtPath:[NSString stringWithUTF8String:dir]
                              withIntermediateDirectories:YES
                                               attributes:nil
                                                    error:NULL];
    return deck_arch_set_dir_with_source(inst, dir, 1);
  }
}

struct deck_arch_file_ent {
  unsigned k;
  uint64_t size;
};

static int deck_arch_file_cmp(const void *x, const void *y) {
  unsigned a = ((const struct deck_arch_file_ent *)x)->k;
  unsigned b = ((const struct deck_arch_file_ent *)y)->k;
  return a < b ? -1 : (a > b ? 1 : 0);
}

static void deck_arch_make_subdir(struct deck_pipeline_archive *inst, id<MTLDevice> dev, int gen) {
  char osb[64];
  uint32_t fam = deck_arch_gpu_family(dev);
  uint32_t nh = deck_arch_fnv32(dev && dev.name ? dev.name.UTF8String : "");
  uint64_t salt = deck_arch_cache_salt();
  deck_arch_os_build(osb, sizeof osb);
  snprintf(inst->sub_dir, sizeof inst->sub_dir, "%s/mtl%d-v1-f%u-%08x-os%s-s%llu",
           inst->base_dir, gen, (unsigned)fam, (unsigned)nh, osb, (unsigned long long)salt);
}

static void deck_arch_flush(struct deck_pipeline_archive *inst, int force);

static void deck_arch_m4_noop_barrier(void *ctx) {
  (void)ctx;
}

static void deck_arch_arm_idle_timer(struct deck_pipeline_archive *inst) {
  dispatch_queue_t tq;
  if (!inst || !inst->timer_q_ref || atomic_load_explicit(&inst->closing, memory_order_acquire))
    return;
  atomic_store_explicit(&inst->last_capture_ns, deck_arch_now_ns(), memory_order_relaxed);
  int expected = 0;
  if (!atomic_compare_exchange_strong(&inst->timer_armed, &expected, 1))
    return;
  tq = (dispatch_queue_t)DECK_ARCH_LOAD_ID(inst->timer_q_ref);
  dispatch_async(tq, ^{
    dispatch_source_t tm = (dispatch_source_t)DECK_ARCH_LOAD_ID(inst->idle_timer_ref);
    if (atomic_load_explicit(&inst->closing, memory_order_acquire) || !tm) {
      atomic_store_explicit(&inst->timer_armed, 0, memory_order_relaxed);
      return;
    }
    dispatch_source_set_timer(tm,
                              dispatch_time(DISPATCH_TIME_NOW, (int64_t)DECK_ARCH_IDLE_FLUSH_NS),
                              DISPATCH_TIME_FOREVER, 500ull * NSEC_PER_MSEC);
  });
}

/* ======================== Metal 4 Implementation ======================== */

#if DECK_ARCH_HAS_MTL4_SDK

static inline uint64_t deck_arch_mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

static inline uint64_t deck_arch_hash_u64(uint64_t h, uint64_t v) {
  return deck_arch_mix64(h ^ v);
}

static inline uint64_t deck_arch_hash_cstr(uint64_t h, const char *s) {
  if (!s) return deck_arch_hash_u64(h, 0);
  uint64_t fnv = 14695981039346656037ull;
  while (*s) {
    fnv ^= (uint8_t)(*s++);
    fnv *= 1099511628211ull;
  }
  return deck_arch_hash_u64(h, fnv);
}

static inline void deck_arch_bloom_add_atomic(_Atomic uint64_t *bits, uint64_t key) {
  const uint64_t mask_bits = (uint64_t)(DECK_ARCH_BLOOM_WORDS * 64u - 1u);
  uint64_t h1 = deck_arch_mix64(key);
  uint64_t h2 = deck_arch_mix64(key ^ 0xd6e8feb86659fd93ull) | 1ull;
  for (uint32_t k = 0; k < 4u; k++) {
    uint64_t bit = (h1 + (uint64_t)k * h2) & mask_bits;
    atomic_fetch_or_explicit(&bits[bit >> 6], 1ull << (bit & 63u), memory_order_relaxed);
  }
}

static inline int deck_arch_bloom_test(const uint64_t *bits, uint64_t key) {
  const uint64_t mask_bits = (uint64_t)(DECK_ARCH_BLOOM_WORDS * 64u - 1u);
  uint64_t h1 = deck_arch_mix64(key);
  uint64_t h2 = deck_arch_mix64(key ^ 0xd6e8feb86659fd93ull) | 1ull;
  for (uint32_t k = 0; k < 4u; k++) {
    uint64_t bit = (h1 + (uint64_t)k * h2) & mask_bits;
    if ((bits[bit >> 6] & (1ull << (bit & 63u))) == 0) return 0;
  }
  return 1;
}

static void deck_arch_bloom_path_from_archive(const char *arch_path, char *out, size_t cap) {
  size_t len = strlen(arch_path);
  const char *suf = ".mtl4archive";
  size_t slen = strlen(suf);
  if (len > slen && strcmp(arch_path + len - slen, suf) == 0) {
    size_t base = len - slen;
    if (base + 7 < cap) {
      memcpy(out, arch_path, base);
      memcpy(out + base, ".bloom", 7);
      return;
    }
  }
  snprintf(out, cap, "%s.bloom", arch_path);
}

static int deck_arch_bloom_load_file(const char *bloom_path, uint64_t out_bits[DECK_ARCH_BLOOM_WORDS]) {
  FILE *f = fopen(bloom_path, "rb");
  if (!f) return 0;
  struct deck_arch_bloom_disk disk;
  size_t nr = fread(&disk, 1, sizeof disk, f);
  fclose(f);
  if (nr != sizeof disk || disk.magic != DECK_ARCH_BLOOM_MAGIC ||
      disk.version != DECK_ARCH_BLOOM_VER || disk.words != DECK_ARCH_BLOOM_WORDS)
    return 0;
  memcpy(out_bits, disk.bits, sizeof disk.bits);
  return 1;
}

static void deck_arch_bloom_save_file(const char *bloom_path,
                                      const uint64_t bits[DECK_ARCH_BLOOM_WORDS],
                                      uint64_t count) {
  char tmp_path[1600];
  snprintf(tmp_path, sizeof tmp_path, "%s.tmp", bloom_path);
  struct deck_arch_bloom_disk disk;
  disk.magic = DECK_ARCH_BLOOM_MAGIC;
  disk.version = DECK_ARCH_BLOOM_VER;
  disk.words = DECK_ARCH_BLOOM_WORDS;
  disk.count = count > 0xffffffffu ? 0xffffffffu : (uint32_t)count;
  memcpy(disk.bits, bits, sizeof disk.bits);
  FILE *f = fopen(tmp_path, "wb");
  if (!f) return;
  size_t nw = fwrite(&disk, 1, sizeof disk, f);
  int ok = (nw == sizeof disk) && (fclose(f) == 0);
  if (!ok) {
    unlink(tmp_path);
    return;
  }
  if (rename(tmp_path, bloom_path) != 0) unlink(tmp_path);
}

/* Pure deterministic descriptor hash (NO pointers, NO ObjC -hash) so Bloom
 * sidecars remain strictly false-negative-free across process restarts. */
static API_AVAILABLE(ios(26.0), macos(26.0))
uint64_t deck_arch_hash_m4_fn(uint64_t h, MTL4FunctionDescriptor *fn) {
  if (!fn) return deck_arch_hash_u64(h, 0);
  if ([fn isKindOfClass:[MTL4SpecializedFunctionDescriptor class]]) {
    MTL4SpecializedFunctionDescriptor *sf = (MTL4SpecializedFunctionDescriptor *)fn;
    h = deck_arch_hash_u64(h, 0x53504543ull);
    return deck_arch_hash_m4_fn(h, sf.functionDescriptor);
  }
  if ([fn isKindOfClass:[MTL4LibraryFunctionDescriptor class]]) {
    MTL4LibraryFunctionDescriptor *lf = (MTL4LibraryFunctionDescriptor *)fn;
    h = deck_arch_hash_u64(h, 0x4c494246ull);
    return deck_arch_hash_cstr(h, lf.name ? lf.name.UTF8String : NULL);
  }
  return deck_arch_hash_u64(h, 0x4f544845ull);
}

static API_AVAILABLE(ios(26.0), macos(26.0))
uint64_t deck_arch_m4_key_compute(MTL4ComputePipelineDescriptor *d) {
  uint64_t h = deck_arch_hash_u64(0x434f4d505f50534full, 1ull);
  h = deck_arch_hash_m4_fn(h, d.computeFunctionDescriptor);
  h = deck_arch_hash_u64(h, (uint64_t)d.threadGroupSizeIsMultipleOfThreadExecutionWidth);
  h = deck_arch_hash_u64(h, (uint64_t)d.maxTotalThreadsPerThreadgroup);
  return h;
}

static API_AVAILABLE(ios(26.0), macos(26.0))
uint64_t deck_arch_m4_key_render(MTL4RenderPipelineDescriptor *d) {
  uint64_t h = deck_arch_hash_u64(0x52454e445f50534full, 2ull);
  h = deck_arch_hash_m4_fn(h, d.vertexFunctionDescriptor);
  h = deck_arch_hash_m4_fn(h, d.fragmentFunctionDescriptor);
  h = deck_arch_hash_u64(h, (uint64_t)d.rasterSampleCount);
  h = deck_arch_hash_u64(h, (uint64_t)d.alphaToCoverageState);
  h = deck_arch_hash_u64(h, (uint64_t)d.alphaToOneState);
  h = deck_arch_hash_u64(h, (uint64_t)d.rasterizationEnabled);
  h = deck_arch_hash_u64(h, (uint64_t)d.inputPrimitiveTopology);
  for (unsigned i = 0; i < 8u; i++) {
    MTL4RenderPipelineColorAttachmentDescriptor *ca = d.colorAttachments[i];
    if (!ca) continue;
    uint64_t pf = (uint64_t)ca.pixelFormat;
    h = deck_arch_hash_u64(h, pf);
    if (pf != (uint64_t)MTLPixelFormatInvalid) {
      uint64_t packed = ((uint64_t)ca.blendingState) |
                        (((uint64_t)ca.writeMask) << 4) |
                        (((uint64_t)ca.rgbBlendOperation) << 12) |
                        (((uint64_t)ca.alphaBlendOperation) << 20) |
                        (((uint64_t)ca.sourceRGBBlendFactor) << 28) |
                        (((uint64_t)ca.sourceAlphaBlendFactor) << 36) |
                        (((uint64_t)ca.destinationRGBBlendFactor) << 44) |
                        (((uint64_t)ca.destinationAlphaBlendFactor) << 52);
      h = deck_arch_hash_u64(h, packed);
    }
  }
  return h;
}

static struct deck_arch_m4_snap *deck_arch_m4_snap_create(NSArray *arr,
                                                          const struct deck_arch_m4_chunk_meta *meta,
                                                          uint32_t count) {
  struct deck_arch_m4_snap *sn = (struct deck_arch_m4_snap *)calloc(1, sizeof *sn);
  if (!sn) return NULL;
  if (count > 0) {
    sn->meta = (struct deck_arch_m4_chunk_meta *)calloc(count, sizeof *sn->meta);
    if (!sn->meta) {
      free(sn);
      return NULL;
    }
    if (meta) memcpy(sn->meta, meta, (size_t)count * sizeof *sn->meta);
  }
  sn->archives_ref = DECK_ARCH_RETAIN_TO_VOID(arr);
  sn->count = count;
  atomic_init(&sn->refcount, 1ull);
  return sn;
}

static void deck_arch_m4_snap_release(struct deck_arch_m4_snap *sn) {
  if (!sn) return;
  if (atomic_fetch_sub_explicit(&sn->refcount, 1ull, memory_order_acq_rel) == 1ull) {
    DECK_ARCH_RELEASE_VOID(sn->archives_ref);
    free(sn->meta);
    free(sn);
  }
}

static struct deck_arch_m4_snap *deck_arch_m4_snap_acquire(struct deck_pipeline_archive *inst) {
  pthread_mutex_lock(&inst->state_lock);
  struct deck_arch_m4_snap *sn = inst->m4_snap_ptr;
  if (sn) atomic_fetch_add_explicit(&sn->refcount, 1ull, memory_order_relaxed);
  pthread_mutex_unlock(&inst->state_lock);
  return sn;
}

static struct deck_arch_m4_comp_slot *deck_arch_m4_comp_slot_create(void *ser_ref, void *comp_ref,
                                                                    int is_capturing) {
  if (!comp_ref) return NULL;
  struct deck_arch_m4_comp_slot *s = (struct deck_arch_m4_comp_slot *)calloc(1, sizeof *s);
  if (!s) return NULL;
  s->ser_ref = ser_ref;
  s->comp_ref = comp_ref;
  s->is_capturing = is_capturing;
  atomic_init(&s->active_compiles, 0ull);
  atomic_init(&s->captured_count, 0ull);
  atomic_init(&s->detached, 0);
  pthread_mutex_init(&s->wait_lock, NULL);
  pthread_cond_init(&s->wait_cond, NULL);
  for (uint32_t i = 0; i < DECK_ARCH_BLOOM_WORDS; i++)
    atomic_init(&s->bloom[i], 0ull);
  return s;
}

static void deck_arch_m4_comp_slot_wait_drain(struct deck_arch_m4_comp_slot *s) {
  if (!s) return;
  pthread_mutex_lock(&s->wait_lock);
  while (atomic_load_explicit(&s->active_compiles, memory_order_acquire) > 0ull)
    pthread_cond_wait(&s->wait_cond, &s->wait_lock);
  pthread_mutex_unlock(&s->wait_lock);
}

static void deck_arch_m4_comp_slot_destroy_now(struct deck_arch_m4_comp_slot *s) {
  if (!s) return;
  DECK_ARCH_RELEASE_VOID(s->ser_ref);
  DECK_ARCH_RELEASE_VOID(s->comp_ref);
  pthread_cond_destroy(&s->wait_cond);
  pthread_mutex_destroy(&s->wait_lock);
  free(s);
}

static void deck_arch_m4_comp_slot_wait_and_destroy(struct deck_arch_m4_comp_slot *s) {
  if (!s) return;
  deck_arch_m4_comp_slot_wait_drain(s);
  deck_arch_m4_comp_slot_destroy_now(s);
}

static void deck_arch_m4_comp_slot_release(struct deck_arch_m4_comp_slot *s) {
  if (!s) return;
  pthread_mutex_lock(&s->wait_lock);
  uint64_t prev = atomic_fetch_sub_explicit(&s->active_compiles, 1ull, memory_order_acq_rel);
  if (prev == 1ull && atomic_load_explicit(&s->detached, memory_order_acquire))
    pthread_cond_broadcast(&s->wait_cond);
  pthread_mutex_unlock(&s->wait_lock);
}

static void deck_arch_m4_sync_mirrors_locked(struct deck_pipeline_archive *inst) {
  inst->m4_serializer_ref = inst->m4_cap_slot ? inst->m4_cap_slot->ser_ref : NULL;
  inst->m4_capture_comp_ref = inst->m4_cap_slot ? inst->m4_cap_slot->comp_ref : NULL;
  inst->m4_compile_comp_ref = inst->m4_comp_slot ? inst->m4_comp_slot->comp_ref : NULL;
}

static API_AVAILABLE(ios(26.0), macos(26.0))
id<MTL4Archive> deck_arch_m4_phase1_lookup(struct deck_pipeline_archive *inst,
                                           struct deck_arch_m4_snap *sn,
                                           uint64_t key,
                                           int is_compute,
                                           id desc,
                                           id *out_pso) {
  if (!sn || sn->count == 0 || !sn->archives_ref) return nil;
  NSArray *arr = (NSArray *)DECK_ARCH_LOAD_ID(sn->archives_ref);
  uint32_t cnt = sn->count;
  uint32_t mru = atomic_load_explicit(&inst->m4_mru_chunk, memory_order_relaxed);
  int tried_mru = 0;

  if (mru < cnt) {
    tried_mru = 1;
    if (!sn->meta[mru].bloom_complete || deck_arch_bloom_test(sn->meta[mru].bloom, key)) {
      id<MTL4Archive> arch = (id<MTL4Archive>)arr[mru];
      id hit = is_compute ? (id)[arch newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)desc error:NULL]
                          : (id)[arch newRenderPipelineStateWithDescriptor:(MTL4RenderPipelineDescriptor *)desc error:NULL];
      if (hit) {
        *out_pso = hit;
        return arch;
      }
    } else {
      atomic_fetch_add_explicit(&inst->m4_bloom_skips, 1ull, memory_order_relaxed);
    }
  }

  for (int i = (int)cnt - 1; i >= 0; i--) {
    if (tried_mru && (uint32_t)i == mru) continue;
    if (sn->meta[i].bloom_complete && !deck_arch_bloom_test(sn->meta[i].bloom, key)) {
      atomic_fetch_add_explicit(&inst->m4_bloom_skips, 1ull, memory_order_relaxed);
      continue;
    }
    id<MTL4Archive> arch = (id<MTL4Archive>)arr[i];
    id hit = is_compute ? (id)[arch newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)desc error:NULL]
                        : (id)[arch newRenderPipelineStateWithDescriptor:(MTL4RenderPipelineDescriptor *)desc error:NULL];
    if (hit) {
      atomic_store_explicit(&inst->m4_mru_chunk, (uint32_t)i, memory_order_relaxed);
      *out_pso = hit;
      return arch;
    }
  }
  return nil;
}

static API_AVAILABLE(ios(26.0), macos(26.0))
int deck_arch_m4_make_capture_pair(id<MTLDevice> dev, uint64_t idx,
                                   void **out_ser, void **out_comp) {
  MTL4PipelineDataSetSerializerDescriptor *sdesc = [[MTL4PipelineDataSetSerializerDescriptor alloc] init];
  sdesc.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
  id<MTL4PipelineDataSetSerializer> ser = [dev newPipelineDataSetSerializerWithDescriptor:sdesc];
  DECK_ARCH_OBJ_RELEASE(sdesc);
  if (!ser) return 0;

  MTL4CompilerDescriptor *cdesc = [[MTL4CompilerDescriptor alloc] init];
  cdesc.label = [NSString stringWithFormat:@"deck-arch-cap-%llu", (unsigned long long)idx];
  cdesc.pipelineDataSetSerializer = ser;
  NSError *err = nil;
  id<MTL4Compiler> comp = [dev newCompilerWithDescriptor:cdesc error:&err];
  DECK_ARCH_OBJ_RELEASE(cdesc);
  if (!comp) {
    DECK_ARCH_OBJ_RELEASE(ser);
    return 0;
  }
  *out_ser = DECK_ARCH_RETAIN_TO_VOID(ser);
  *out_comp = DECK_ARCH_RETAIN_TO_VOID(comp);
  DECK_ARCH_OBJ_RELEASE(ser);
  DECK_ARCH_OBJ_RELEASE(comp);
  return 1;
}

static API_AVAILABLE(ios(26.0), macos(26.0))
void *deck_arch_m4_make_compile_only(id<MTLDevice> dev, uint64_t gen) {
  MTL4CompilerDescriptor *cdesc = [[MTL4CompilerDescriptor alloc] init];
  cdesc.label = [NSString stringWithFormat:@"deck-arch-comp-%llu", (unsigned long long)gen];
  NSError *err = nil;
  id<MTL4Compiler> comp = [dev newCompilerWithDescriptor:cdesc error:&err];
  DECK_ARCH_OBJ_RELEASE(cdesc);
  if (!comp) return NULL;
  void *ref = DECK_ARCH_RETAIN_TO_VOID(comp);
  DECK_ARCH_OBJ_RELEASE(comp);
  return ref;
}

struct deck_arch_m4_chunk_load_res {
  void *arch_ref;
  uint64_t size;
  int ok;
  int bloom_complete;
  uint64_t bloom[DECK_ARCH_BLOOM_WORDS];
};

struct deck_arch_m4_load_ctx {
  const char *sub_dir;
  void *dev_ref; /* retained id<MTLDevice> for ARC/MRC safety */
  const struct deck_arch_file_ent *files;
  struct deck_arch_m4_chunk_load_res *results;
  unsigned nfiles;
  _Atomic unsigned next_idx;
};

static API_AVAILABLE(ios(26.0), macos(26.0))
void deck_arch_m4_load_one_chunk(const struct deck_arch_m4_load_ctx *ctx, unsigned i) {
  char path[1536], bpath[1600];
  snprintf(path, sizeof path, "%s/chunk-%04u.mtl4archive", ctx->sub_dir, ctx->files[i].k);
  if (access(path, R_OK) != 0)
    snprintf(path, sizeof path, "%s/chunk-%u.mtl4archive", ctx->sub_dir, ctx->files[i].k);
  deck_arch_bloom_path_from_archive(path, bpath, sizeof bpath);
  @autoreleasepool {
    id<MTLDevice> dev = (id<MTLDevice>)DECK_ARCH_LOAD_ID(ctx->dev_ref);
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    NSError *lerr = nil;
    id<MTL4Archive> arch = [dev newArchiveWithURL:url error:&lerr];
    if (arch) {
      ctx->results[i].arch_ref = DECK_ARCH_RETAIN_TO_VOID(arch);
      ctx->results[i].size = ctx->files[i].size;
      ctx->results[i].bloom_complete = deck_arch_bloom_load_file(bpath, ctx->results[i].bloom);
      ctx->results[i].ok = 1;
      DECK_ARCH_OBJ_RELEASE(arch);
    } else {
      unlink(path);
      unlink(bpath);
      ctx->results[i].ok = 0;
    }
  }
}

static void deck_arch_m4_load_worker_trampoline(void *ptr) {
  struct deck_arch_m4_load_ctx *ctx = (struct deck_arch_m4_load_ctx *)ptr;
  if (!ctx) return;
  if (@available(iOS 26.0, macOS 26.0, *)) {
    for (;;) {
      unsigned i = atomic_fetch_add_explicit(&ctx->next_idx, 1u, memory_order_relaxed);
      if (i >= ctx->nfiles) break;
      deck_arch_m4_load_one_chunk(ctx, i);
    }
  }
}

static API_AVAILABLE(ios(26.0), macos(26.0))
int deck_arch_m4_load_locked(struct deck_pipeline_archive *inst, id<MTLDevice> dev) {
  @autoreleasepool {
    deck_arch_make_subdir(inst, dev, 4);
    NSString *ns_dir = [NSString stringWithUTF8String:inst->sub_dir];
    NSFileManager *fm = [NSFileManager defaultManager];
    NSError *err = nil;
    if (![fm createDirectoryAtPath:ns_dir withIntermediateDirectories:YES attributes:nil error:&err])
      return 0;

    NSMutableArray *archives = [[NSMutableArray alloc] init];
    struct deck_arch_file_ent *files = NULL;
    unsigned nfiles = 0, room = 0, next_idx = 0;
    DIR *d = opendir(inst->sub_dir);
    if (d) {
      struct dirent *e;
      while ((e = readdir(d))) {
        char path[1536];
        unsigned k = 0;
        int used = 0;
        if (!strncmp(e->d_name, "chunk-", 6) && strstr(e->d_name, ".tmp.mtl4archive")) {
          snprintf(path, sizeof path, "%s/%s", inst->sub_dir, e->d_name);
          unlink(path);
          atomic_fetch_add_explicit(&inst->evictions, 1, memory_order_relaxed);
          continue;
        }
        if (sscanf(e->d_name, "chunk-%u%n", &k, &used) != 1 || !used) continue;
        if (strcmp(e->d_name + used, ".mtl4archive") != 0) continue;
        snprintf(path, sizeof path, "%s/%s", inst->sub_dir, e->d_name);
        struct stat st;
        if (stat(path, &st) != 0 || st.st_size <= 0) {
          unlink(path);
          atomic_fetch_add_explicit(&inst->evictions, 1, memory_order_relaxed);
          continue;
        }
        if (k + 1 > next_idx) next_idx = k + 1;
        if (nfiles == room) {
          unsigned nroom = room ? room * 2 : 32;
          struct deck_arch_file_ent *grown =
              (struct deck_arch_file_ent *)realloc(files, nroom * sizeof *files);
          if (!grown) break;
          files = grown;
          room = nroom;
        }
        files[nfiles].k = k;
        files[nfiles++].size = (uint64_t)st.st_size;
      }
      closedir(d);
    }

    if (nfiles > 1) qsort(files, nfiles, sizeof *files, deck_arch_file_cmp);
    uint32_t load_conc = (uint32_t)deck_arch_env_u64("MADEIRA_ARCH_LOAD_CONC", 2, 1, 4);
    uint64_t bytes = 0;
    unsigned bad = 0;
    struct deck_arch_m4_chunk_meta *meta = NULL;
    uint32_t nmeta = 0, meta_cap = 0;
    struct deck_arch_m4_chunk_load_res *results =
        (load_conc > 1u && nfiles >= 2u)
            ? (struct deck_arch_m4_chunk_load_res *)calloc(nfiles, sizeof *results)
            : NULL;
    if (results) {
      struct deck_arch_m4_load_ctx lctx;
      memset(&lctx, 0, sizeof lctx);
      lctx.sub_dir = inst->sub_dir;
      lctx.dev_ref = DECK_ARCH_RETAIN_TO_VOID(dev);
      lctx.files = files;
      lctx.results = results;
      lctx.nfiles = nfiles;
      atomic_init(&lctx.next_idx, 0u);
      unsigned eff_conc = load_conc < nfiles ? load_conc : nfiles;
      dispatch_group_t grp = dispatch_group_create();
      dispatch_queue_t lq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
      for (unsigned w = 0; w < eff_conc; w++) {
        dispatch_group_async_f(grp, lq, &lctx, deck_arch_m4_load_worker_trampoline);
      }
      dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
      DECK_ARCH_OBJ_RELEASE(grp);
      DECK_ARCH_RELEASE_VOID(lctx.dev_ref);
      for (unsigned i = 0; i < nfiles; i++) {
        if (results[i].ok && results[i].arch_ref) {
          if (nmeta == meta_cap) {
            uint32_t ncap = meta_cap ? meta_cap * 2u : 32u;
            struct deck_arch_m4_chunk_meta *grown =
                (struct deck_arch_m4_chunk_meta *)realloc(meta, (size_t)ncap * sizeof *meta);
            if (grown) {
              meta = grown;
              meta_cap = ncap;
            }
          }
          if (nmeta < meta_cap) {
            meta[nmeta].bloom_complete = results[i].bloom_complete;
            memcpy(meta[nmeta].bloom, results[i].bloom, sizeof meta[nmeta].bloom);
            nmeta++;
          }
          [archives addObject:DECK_ARCH_LOAD_ID(results[i].arch_ref)];
          DECK_ARCH_RELEASE_VOID(results[i].arch_ref);
          bytes += results[i].size;
        } else {
          DECK_ARCH_RELEASE_VOID(results[i].arch_ref);
          bad++;
          atomic_fetch_add_explicit(&inst->evictions, 1, memory_order_relaxed);
        }
      }
      free(results);
    } else {
      for (unsigned i = 0; i < nfiles; i++) {
        char path[1536], bpath[1600];
        snprintf(path, sizeof path, "%s/chunk-%04u.mtl4archive", inst->sub_dir, files[i].k);
        if (access(path, R_OK) != 0)
          snprintf(path, sizeof path, "%s/chunk-%u.mtl4archive", inst->sub_dir, files[i].k);
        deck_arch_bloom_path_from_archive(path, bpath, sizeof bpath);
        @autoreleasepool {
          NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
          NSError *lerr = nil;
          id<MTL4Archive> arch = [dev newArchiveWithURL:url error:&lerr];
          if (arch) {
            if (nmeta == meta_cap) {
              uint32_t ncap = meta_cap ? meta_cap * 2u : 32u;
              struct deck_arch_m4_chunk_meta *grown =
                  (struct deck_arch_m4_chunk_meta *)realloc(meta, (size_t)ncap * sizeof *meta);
              if (grown) {
                meta = grown;
                meta_cap = ncap;
              }
            }
            if (nmeta < meta_cap) {
              memset(&meta[nmeta], 0, sizeof meta[nmeta]);
              meta[nmeta].bloom_complete = deck_arch_bloom_load_file(bpath, meta[nmeta].bloom);
              nmeta++;
            }
            [archives addObject:arch];
            DECK_ARCH_OBJ_RELEASE(arch);
            bytes += files[i].size;
          } else {
            unlink(path);
            unlink(bpath);
            bad++;
            atomic_fetch_add_explicit(&inst->evictions, 1, memory_order_relaxed);
          }
        }
      }
    }
    free(files);

    atomic_store_explicit(&inst->flushed_bytes, bytes, memory_order_relaxed);
    atomic_store_explicit(&inst->next_chunk_idx, next_idx, memory_order_relaxed);

    void *ser_ref = NULL, *cap_comp_ref = NULL, *comp_only_ref = NULL;
    struct deck_arch_m4_comp_slot *cap_slot = NULL, *comp_slot = NULL;
    if (bytes < inst->max_bytes && inst->chunk_limit > 0) {
      if (!deck_arch_m4_make_capture_pair(dev, next_idx, &ser_ref, &cap_comp_ref)) {
        free(meta);
        DECK_ARCH_OBJ_RELEASE(archives);
        return 0;
      }
      cap_slot = deck_arch_m4_comp_slot_create(ser_ref, cap_comp_ref, 1);
      if (!cap_slot) {
        DECK_ARCH_RELEASE_VOID(ser_ref);
        DECK_ARCH_RELEASE_VOID(cap_comp_ref);
        free(meta);
        DECK_ARCH_OBJ_RELEASE(archives);
        return 0;
      }
    } else {
      atomic_store_explicit(&inst->disk_cap_reached, 1, memory_order_relaxed);
      comp_only_ref = deck_arch_m4_make_compile_only(dev, 0);
      if (!comp_only_ref) {
        free(meta);
        DECK_ARCH_OBJ_RELEASE(archives);
        return 0;
      }
      comp_slot = deck_arch_m4_comp_slot_create(NULL, comp_only_ref, 0);
      if (!comp_slot) {
        DECK_ARCH_RELEASE_VOID(comp_only_ref);
        free(meta);
        DECK_ARCH_OBJ_RELEASE(archives);
        return 0;
      }
    }

    dispatch_queue_t fq = dispatch_queue_create("madeira.pso-archive.m4-flush",
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
    if (!fq) {
      deck_arch_m4_comp_slot_destroy_now(cap_slot);
      deck_arch_m4_comp_slot_destroy_now(comp_slot);
      free(meta);
      DECK_ARCH_OBJ_RELEASE(archives);
      return 0;
    }

    NSArray *snap = [archives copy];
    struct deck_arch_m4_snap *sn = deck_arch_m4_snap_create(
        snap, (nmeta == (uint32_t)[snap count]) ? meta : NULL, (uint32_t)[snap count]);
    free(meta);
    if (!sn) {
      DECK_ARCH_OBJ_RELEASE(fq);
      DECK_ARCH_OBJ_RELEASE(snap);
      deck_arch_m4_comp_slot_destroy_now(cap_slot);
      deck_arch_m4_comp_slot_destroy_now(comp_slot);
      DECK_ARCH_OBJ_RELEASE(archives);
      return 0;
    }
    inst->m4_archives_ref = DECK_ARCH_RETAIN_TO_VOID(archives);
    inst->m4_snap_ptr = sn;
    inst->m4_snapshot_ref = sn->archives_ref;
    inst->m4_cap_slot = cap_slot;
    inst->m4_comp_slot = comp_slot;
    deck_arch_m4_sync_mirrors_locked(inst);
    inst->m4_flush_q_ref = DECK_ARCH_RETAIN_TO_VOID(fq);
    DECK_ARCH_OBJ_RELEASE(fq);
    DECK_ARCH_OBJ_RELEASE(snap);
    DECK_ARCH_OBJ_RELEASE(archives);

    fprintf(stderr,
            "[pso-archive/m4] loaded %lu chunk(s) (%.2f / %.1f MB, %u corrupt removed) in %s "
            "(chunk=%u rotate=%u async_inflight=%u load_conc=%u)\n",
            (unsigned long)[(NSArray *)DECK_ARCH_LOAD_ID(inst->m4_snapshot_ref) count],
            bytes / (1024.0 * 1024.0), inst->max_bytes / (1024.0 * 1024.0), bad, inst->sub_dir,
            inst->chunk_limit, inst->rotate_every, inst->m4_max_inflight, (unsigned)load_conc);
    return 1;
  }
}

static API_AVAILABLE(ios(26.0), macos(26.0))
void deck_arch_m4_rotate_compile_compiler(struct deck_pipeline_archive *inst) {
  id<MTLDevice> dev = (id<MTLDevice>)DECK_ARCH_LOAD_ID(inst->device_ref);
  if (!dev || atomic_load_explicit(&inst->closing, memory_order_acquire)) return;
  @autoreleasepool {
    uint64_t gen = atomic_fetch_add_explicit(&inst->rotations, 1, memory_order_relaxed) + 1;
    void *fresh = deck_arch_m4_make_compile_only(dev, gen);
    if (!fresh) return;
    struct deck_arch_m4_comp_slot *fresh_slot = deck_arch_m4_comp_slot_create(NULL, fresh, 0);
    if (!fresh_slot) {
      DECK_ARCH_RELEASE_VOID(fresh);
      return;
    }
    struct deck_arch_m4_comp_slot *old_slot = NULL;
    pthread_rwlock_wrlock(&inst->capture_lock);
    old_slot = inst->m4_comp_slot;
    if (old_slot) atomic_store_explicit(&old_slot->detached, 1, memory_order_release);
    inst->m4_comp_slot = fresh_slot;
    deck_arch_m4_sync_mirrors_locked(inst);
    pthread_rwlock_unlock(&inst->capture_lock);
    deck_arch_m4_comp_slot_wait_and_destroy(old_slot);
    malloc_zone_pressure_relief(NULL, 0);
  }
}

struct deck_arch_m4_flush_job {
  struct deck_pipeline_archive *inst;
  struct deck_arch_m4_comp_slot *slot;
  uint64_t count;
  uint64_t chunk_idx;
  int counted_inflight;
};

static void deck_arch_m4_finish_inflight(struct deck_pipeline_archive *inst, uint64_t count) {
  if (!inst) return;
  pthread_mutex_lock(&inst->m4_inflight_lock);
  if (inst->m4_inflight > 0) inst->m4_inflight--;
  atomic_store_explicit(&inst->m4_inflight_atomic, inst->m4_inflight, memory_order_release);
  if (count > 0)
    atomic_fetch_sub_explicit(&inst->m4_inflight_pipes, count, memory_order_acq_rel);
  pthread_cond_broadcast(&inst->m4_inflight_cond);
  pthread_mutex_unlock(&inst->m4_inflight_lock);
}

static API_AVAILABLE(ios(26.0), macos(26.0))
void deck_arch_m4_stop_capture_for_cap(struct deck_pipeline_archive *inst,
                                       id<MTLDevice> dev, uint64_t gen_hint) {
  atomic_store_explicit(&inst->disk_cap_reached, 1, memory_order_release);
  struct deck_arch_m4_comp_slot *drop_cap = NULL;
  struct deck_arch_m4_comp_slot *fallback_slot = NULL;
  void *fallback_comp = (dev && !atomic_load_explicit(&inst->closing, memory_order_acquire))
                            ? deck_arch_m4_make_compile_only(dev, gen_hint)
                            : NULL;
  if (fallback_comp) {
    fallback_slot = deck_arch_m4_comp_slot_create(NULL, fallback_comp, 0);
    if (!fallback_slot) DECK_ARCH_RELEASE_VOID(fallback_comp);
  }
  pthread_rwlock_wrlock(&inst->capture_lock);
  drop_cap = inst->m4_cap_slot;
  if (drop_cap) atomic_store_explicit(&drop_cap->detached, 1, memory_order_release);
  inst->m4_cap_slot = NULL;
  atomic_store_explicit(&inst->pending_count, 0, memory_order_release);
  if (!inst->m4_comp_slot && fallback_slot) {
    inst->m4_comp_slot = fallback_slot;
    fallback_slot = NULL;
  }
  deck_arch_m4_sync_mirrors_locked(inst);
  pthread_rwlock_unlock(&inst->capture_lock);
  deck_arch_m4_comp_slot_wait_and_destroy(drop_cap);
  deck_arch_m4_comp_slot_destroy_now(fallback_slot);
  malloc_zone_pressure_relief(NULL, 0);
}

/* Executes on inst->m4_flush_q (serial QOS_CLASS_UTILITY) without holding flush_lock
 * or capture_lock during disk I/O. Takes ownership of job->slot. */
static API_AVAILABLE(ios(26.0), macos(26.0))
void deck_arch_m4_run_flush_job(struct deck_arch_m4_flush_job *job) {
  struct deck_pipeline_archive *inst = job->inst;
  struct deck_arch_m4_comp_slot *slot = job->slot;
  uint64_t accounted_pend = job->count;
  uint64_t chunk_idx = job->chunk_idx;
  job->slot = NULL;

  /* Wait for any in-flight lock-free PSO compiles on this detached slot BEFORE
   * touching its serializer, bloom filter, or releasing its compiler. */
  deck_arch_m4_comp_slot_wait_drain(slot);

  uint64_t pend = slot ? atomic_load_explicit(&slot->captured_count, memory_order_acquire) : 0;
  uint64_t bloom_copy[DECK_ARCH_BLOOM_WORDS];
  if (slot) {
    for (uint32_t bi = 0; bi < DECK_ARCH_BLOOM_WORDS; bi++)
      bloom_copy[bi] = atomic_load_explicit(&slot->bloom[bi], memory_order_relaxed);
  } else {
    memset(bloom_copy, 0, sizeof bloom_copy);
  }

  @autoreleasepool {
    id<MTLDevice> dev = (id<MTLDevice>)DECK_ARCH_LOAD_ID(inst->device_ref);
    if (!slot || !slot->ser_ref || pend == 0 || !dev) {
      deck_arch_m4_comp_slot_destroy_now(slot);
      malloc_zone_pressure_relief(NULL, 0);
    } else if (atomic_load_explicit(&inst->disk_cap_reached, memory_order_acquire) ||
               atomic_load_explicit(&inst->flushed_bytes, memory_order_acquire) >= inst->max_bytes) {
      /* Disk budget already reached by an earlier in-flight chunk: drop without disk I/O. */
      deck_arch_m4_comp_slot_destroy_now(slot);
      atomic_fetch_add_explicit(&inst->rotations, 1, memory_order_relaxed);
      atomic_fetch_add_explicit(&inst->evictions, 1, memory_order_relaxed);
      deck_arch_m4_stop_capture_for_cap(inst, dev, chunk_idx + 1);
    } else {
      char tmp_path[1536], final_path[1536], bloom_path[1600];
      snprintf(tmp_path, sizeof tmp_path, "%s/chunk-%04llu.tmp.mtl4archive",
               inst->sub_dir, (unsigned long long)chunk_idx);
      snprintf(final_path, sizeof final_path, "%s/chunk-%04llu.mtl4archive",
               inst->sub_dir, (unsigned long long)chunk_idx);
      deck_arch_bloom_path_from_archive(final_path, bloom_path, sizeof bloom_path);

      BOOL ok = NO;
      @autoreleasepool {
        NSURL *tmp_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp_path]];
        NSError *ser_err = nil;
        ok = [(id<MTL4PipelineDataSetSerializer>)DECK_ARCH_LOAD_ID(slot->ser_ref)
            serializeAsArchiveAndFlushToURL:tmp_url
                                      error:&ser_err];
      }

      /* Release serializer + capturing compiler IMMEDIATELY before reopening read-only. */
      deck_arch_m4_comp_slot_destroy_now(slot);
      malloc_zone_pressure_relief(NULL, 0);
      atomic_fetch_add_explicit(&inst->rotations, 1, memory_order_relaxed);

      struct stat st;
      if (ok && (stat(tmp_path, &st) != 0 || st.st_size <= 0)) ok = NO;
      uint64_t bytes_now = atomic_load_explicit(&inst->flushed_bytes, memory_order_acquire);
      if (ok && ((uint64_t)st.st_size > inst->max_bytes ||
                 bytes_now > inst->max_bytes - (uint64_t)st.st_size)) {
        /* Exceeds disk budget: discard this chunk, stop capturing, preserve readable chunks. */
        unlink(tmp_path);
        atomic_fetch_add_explicit(&inst->evictions, 1, memory_order_relaxed);
        deck_arch_m4_stop_capture_for_cap(inst, dev, chunk_idx + 1);
      } else if (ok && rename(tmp_path, final_path) == 0) {
        deck_arch_bloom_save_file(bloom_path, bloom_copy, pend);
        uint64_t fsize = (uint64_t)st.st_size;
        uint64_t total_bytes =
            atomic_fetch_add_explicit(&inst->flushed_bytes, fsize, memory_order_acq_rel) + fsize;
        if (!atomic_load_explicit(&inst->closing, memory_order_acquire)) {
          @autoreleasepool {
            NSURL *final_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:final_path]];
            NSError *lerr = nil;
            id<MTL4Archive> arch = [dev newArchiveWithURL:final_url error:&lerr];
            if (arch) {
              struct deck_arch_m4_snap *old_sn = NULL;
              pthread_mutex_lock(&inst->state_lock);
              NSMutableArray *arr = (NSMutableArray *)DECK_ARCH_LOAD_ID(inst->m4_archives_ref);
              if (arr) {
                [arr addObject:arch];
                NSArray *fresh_snap = [arr copy];
                uint32_t new_cnt = (uint32_t)[fresh_snap count];
                struct deck_arch_m4_chunk_meta *nmeta =
                    (struct deck_arch_m4_chunk_meta *)calloc(new_cnt, sizeof *nmeta);
                if (nmeta) {
                  uint32_t old_cnt = inst->m4_snap_ptr ? inst->m4_snap_ptr->count : 0;
                  if (old_cnt > 0 && inst->m4_snap_ptr->meta) {
                    uint32_t cpy = old_cnt < new_cnt ? old_cnt : new_cnt;
                    memcpy(nmeta, inst->m4_snap_ptr->meta, (size_t)cpy * sizeof *nmeta);
                  }
                  nmeta[new_cnt - 1u].bloom_complete = 1;
                  memcpy(nmeta[new_cnt - 1u].bloom, bloom_copy, sizeof bloom_copy);
                  struct deck_arch_m4_snap *fresh_sn = deck_arch_m4_snap_create(fresh_snap, nmeta, new_cnt);
                  free(nmeta);
                  if (fresh_sn) {
                    old_sn = inst->m4_snap_ptr;
                    inst->m4_snap_ptr = fresh_sn;
                    inst->m4_snapshot_ref = fresh_sn->archives_ref;
                  }
                }
                DECK_ARCH_OBJ_RELEASE(fresh_snap);
              }
              pthread_mutex_unlock(&inst->state_lock);
              deck_arch_m4_snap_release(old_sn);
              DECK_ARCH_OBJ_RELEASE(arch);
            }
          }
        }
        if (total_bytes >= inst->max_bytes) {
          deck_arch_m4_stop_capture_for_cap(inst, dev, chunk_idx + 2);
        }
        malloc_zone_pressure_relief(NULL, 0);
      } else {
        unlink(tmp_path);
      }
    }
  }

  if (job->counted_inflight) {
    deck_arch_m4_finish_inflight(inst, accounted_pend);
  }
}

static void deck_arch_m4_flush_worker_trampoline(void *ctx) {
  struct deck_arch_m4_flush_job *job = (struct deck_arch_m4_flush_job *)ctx;
  if (!job) return;
  if (@available(iOS 26.0, macOS 26.0, *)) {
    deck_arch_m4_run_flush_job(job);
  } else {
    deck_arch_m4_comp_slot_wait_and_destroy(job->slot);
    if (job->counted_inflight)
      deck_arch_m4_finish_inflight(job->inst, job->count);
  }
  free(job);
}

static API_AVAILABLE(ios(26.0), macos(26.0))
void deck_arch_m4_flush_ex(struct deck_pipeline_archive *inst, uint64_t min_pending, int sync_drain) {
  if (!inst || atomic_load_explicit(&inst->mode, memory_order_acquire) != 4) return;
  uint64_t threshold = min_pending ? min_pending : 1ull;
  if (!sync_drain && atomic_load_explicit(&inst->pending_count, memory_order_acquire) < threshold)
    return;

  if (sync_drain) {
    pthread_mutex_lock(&inst->flush_lock);
  } else if (pthread_mutex_trylock(&inst->flush_lock) != 0) {
    return;
  }

  @autoreleasepool {
    id<MTLDevice> dev = (id<MTLDevice>)DECK_ARCH_LOAD_ID(inst->device_ref);
    uint64_t pend = atomic_load_explicit(&inst->pending_count, memory_order_acquire);
    uint32_t pressure = deck_arch_pressure_level(NULL);
    int cap_hit = atomic_load_explicit(&inst->disk_cap_reached, memory_order_acquire) ||
                  atomic_load_explicit(&inst->flushed_bytes, memory_order_acquire) >= inst->max_bytes;
    int is_closing = atomic_load_explicit(&inst->closing, memory_order_acquire);

    if (pend >= threshold && dev && !is_closing) {
      /* Backpressure: bound in-flight async flush slots (default 2, tightened to 1 under
       * memory pressure >= 1) to protect Jetsam. Never holds capture_lock while waiting. */
      uint32_t max_in = inst->m4_max_inflight ? inst->m4_max_inflight : DECK_ARCH_M4_DEFAULT_INFLIGHT;
      if (pressure >= 1 && max_in > 1) max_in = 1;
      pthread_mutex_lock(&inst->m4_inflight_lock);
      while (inst->m4_inflight >= max_in &&
             !atomic_load_explicit(&inst->closing, memory_order_acquire)) {
        atomic_fetch_add_explicit(&inst->m4_backpressure_waits, 1, memory_order_relaxed);
        pthread_cond_wait(&inst->m4_inflight_cond, &inst->m4_inflight_lock);
      }
      pthread_mutex_unlock(&inst->m4_inflight_lock);

      pend = atomic_load_explicit(&inst->pending_count, memory_order_acquire);
      is_closing = atomic_load_explicit(&inst->closing, memory_order_acquire);
      cap_hit = atomic_load_explicit(&inst->disk_cap_reached, memory_order_acquire) ||
                atomic_load_explicit(&inst->flushed_bytes, memory_order_acquire) >= inst->max_bytes;
      pressure = deck_arch_pressure_level(NULL);

      if (pend >= threshold && !is_closing) {
        /* Pre-create next compiler slot outside capture_lock so the write lock stays tiny. */
        void *new_ser = NULL, *new_cap_comp = NULL, *new_comp_only = NULL;
        struct deck_arch_m4_comp_slot *new_cap_slot = NULL, *new_comp_slot = NULL;
        uint64_t next_hint = atomic_load_explicit(&inst->next_chunk_idx, memory_order_relaxed) + 1;
        if (!cap_hit && inst->chunk_limit > 0 && pressure < 3) {
          if (deck_arch_m4_make_capture_pair(dev, next_hint, &new_ser, &new_cap_comp)) {
            new_cap_slot = deck_arch_m4_comp_slot_create(new_ser, new_cap_comp, 1);
            if (!new_cap_slot) {
              DECK_ARCH_RELEASE_VOID(new_ser);
              DECK_ARCH_RELEASE_VOID(new_cap_comp);
            }
          }
        }
        if (!new_cap_slot) {
          new_comp_only = deck_arch_m4_make_compile_only(dev, next_hint);
          if (new_comp_only) {
            new_comp_slot = deck_arch_m4_comp_slot_create(NULL, new_comp_only, 0);
            if (!new_comp_slot) DECK_ARCH_RELEASE_VOID(new_comp_only);
          }
        }

        struct deck_arch_m4_comp_slot *old_slot = NULL;
        uint64_t detached_pend = 0;
        uint64_t chunk_idx = 0;
        pthread_rwlock_wrlock(&inst->capture_lock);
        uint64_t cur_pend = atomic_load_explicit(&inst->pending_count, memory_order_acquire);
        if (cur_pend >= threshold && inst->m4_cap_slot) {
          detached_pend = atomic_exchange_explicit(&inst->pending_count, 0, memory_order_acq_rel);
          old_slot = inst->m4_cap_slot;
          atomic_store_explicit(&old_slot->detached, 1, memory_order_release);
          inst->m4_cap_slot = NULL;
          if (detached_pend > 0)
            chunk_idx = atomic_fetch_add_explicit(&inst->next_chunk_idx, 1, memory_order_relaxed);
          if (!atomic_load_explicit(&inst->closing, memory_order_acquire) &&
              !atomic_load_explicit(&inst->disk_cap_reached, memory_order_acquire) &&
              pressure < 3 && new_cap_slot) {
            inst->m4_cap_slot = new_cap_slot;
            new_cap_slot = NULL;
          } else if (!inst->m4_comp_slot && new_comp_slot) {
            inst->m4_comp_slot = new_comp_slot;
            new_comp_slot = NULL;
          }
          deck_arch_m4_sync_mirrors_locked(inst);
        }
        pthread_rwlock_unlock(&inst->capture_lock);

        deck_arch_m4_comp_slot_destroy_now(new_cap_slot);
        deck_arch_m4_comp_slot_destroy_now(new_comp_slot);

        if (old_slot && detached_pend > 0) {
          dispatch_queue_t fq = (dispatch_queue_t)DECK_ARCH_LOAD_ID(inst->m4_flush_q_ref);
          struct deck_arch_m4_flush_job *job =
              fq ? (struct deck_arch_m4_flush_job *)calloc(1, sizeof *job) : NULL;
          if (job) {
            job->inst = inst;
            job->slot = old_slot;
            job->count = detached_pend;
            job->chunk_idx = chunk_idx;
            job->counted_inflight = 1;
            pthread_mutex_lock(&inst->m4_inflight_lock);
            inst->m4_inflight++;
            atomic_store_explicit(&inst->m4_inflight_atomic, inst->m4_inflight, memory_order_release);
            atomic_fetch_add_explicit(&inst->m4_inflight_pipes, detached_pend, memory_order_acq_rel);
            pthread_mutex_unlock(&inst->m4_inflight_lock);
            atomic_fetch_add_explicit(&inst->m4_async_flushes, 1, memory_order_relaxed);
            dispatch_async_f(fq, job, deck_arch_m4_flush_worker_trampoline);
          } else {
            struct deck_arch_m4_flush_job local_job;
            local_job.inst = inst;
            local_job.slot = old_slot;
            local_job.count = detached_pend;
            local_job.chunk_idx = chunk_idx;
            local_job.counted_inflight = 0;
            deck_arch_m4_run_flush_job(&local_job);
          }
        } else {
          deck_arch_m4_comp_slot_wait_and_destroy(old_slot);
        }
      }
    }

    if (sync_drain) {
      dispatch_queue_t fq = (dispatch_queue_t)DECK_ARCH_LOAD_ID(inst->m4_flush_q_ref);
      if (fq) dispatch_sync_f(fq, NULL, deck_arch_m4_noop_barrier);
      malloc_zone_pressure_relief(NULL, 0);
    }
  }

  pthread_mutex_unlock(&inst->flush_lock);
}

static API_AVAILABLE(ios(26.0), macos(26.0))
void deck_arch_m4_flush(struct deck_pipeline_archive *inst, int force) {
  uint64_t min_pend = force ? 1ull : (inst && inst->chunk_limit ? (uint64_t)inst->chunk_limit : 1ull);
  deck_arch_m4_flush_ex(inst, min_pend, force ? 1 : 0);
}

static __attribute__((unused)) API_AVAILABLE(ios(26.0), macos(26.0))
void *deck_arch_m4_copy_snapshot(struct deck_pipeline_archive *inst) {
  pthread_mutex_lock(&inst->state_lock);
  void *snap = DECK_ARCH_RETAIN_TO_VOID(DECK_ARCH_LOAD_ID(inst->m4_snapshot_ref));
  pthread_mutex_unlock(&inst->state_lock);
  return snap;
}

static API_AVAILABLE(ios(26.0), macos(26.0))
void deck_arch_m4_post_miss(struct deck_pipeline_archive *inst, int captured, uint64_t pend) {
  uint64_t m = atomic_fetch_add_explicit(&inst->misses, 1, memory_order_relaxed) + 1;
  uint32_t pressure = deck_arch_pressure_level(NULL);
  if (captured && !atomic_load_explicit(&inst->disk_cap_reached, memory_order_acquire)) {
    int hit_chunk = (inst->chunk_limit > 0 && pend >= inst->chunk_limit);
    int hit_rotate = (inst->rotate_every > 0 && (m % inst->rotate_every) == 0);
    int hit_p2 = (pressure >= 2 && pend >= 16);
    int hit_p3 = (pressure >= 3 && pend >= 1);
    if (hit_chunk || hit_rotate || hit_p2 || hit_p3) {
      uint64_t min_p = (hit_p3 || hit_rotate) ? 1ull
                       : (hit_p2 ? 16ull : (uint64_t)inst->chunk_limit);
      deck_arch_m4_flush_ex(inst, min_p, 0);
    } else {
      deck_arch_arm_idle_timer(inst);
    }
  } else {
    uint64_t cm = atomic_fetch_add_explicit(&inst->m4_compile_misses, 1, memory_order_relaxed) + 1;
    uint64_t last_pr = atomic_load_explicit(&inst->m4_last_pressure_rot, memory_order_relaxed);
    int need_rot = (inst->rotate_every > 0 && (cm % inst->rotate_every) == 0) ||
                   (pressure >= 2 && (cm - last_pr) >= 16);
    if (need_rot) {
      if (pressure >= 2)
        atomic_store_explicit(&inst->m4_last_pressure_rot, cm, memory_order_relaxed);
      deck_arch_m4_rotate_compile_compiler(inst);
    }
  }
}

static API_AVAILABLE(ios(26.0), macos(26.0))
struct deck_arch_m4_comp_slot *deck_arch_m4_acquire_comp_slot(struct deck_pipeline_archive *inst) {
  pthread_rwlock_rdlock(&inst->capture_lock);
  if (atomic_load_explicit(&inst->closing, memory_order_acquire)) {
    pthread_rwlock_unlock(&inst->capture_lock);
    return NULL;
  }
  if (!inst->m4_cap_slot && !inst->m4_comp_slot) {
    void *dev_ref = inst->device_ref
                        ? DECK_ARCH_RETAIN_TO_VOID(DECK_ARCH_LOAD_ID(inst->device_ref))
                        : NULL;
    pthread_rwlock_unlock(&inst->capture_lock);
    void *fresh = (dev_ref && !atomic_load_explicit(&inst->closing, memory_order_acquire))
                      ? deck_arch_m4_make_compile_only((id<MTLDevice>)DECK_ARCH_LOAD_ID(dev_ref), 0)
                      : NULL;
    DECK_ARCH_RELEASE_VOID(dev_ref);
    struct deck_arch_m4_comp_slot *fresh_slot =
        fresh ? deck_arch_m4_comp_slot_create(NULL, fresh, 0) : NULL;
    if (fresh && !fresh_slot) DECK_ARCH_RELEASE_VOID(fresh);
    pthread_rwlock_wrlock(&inst->capture_lock);
    if (!atomic_load_explicit(&inst->closing, memory_order_acquire) &&
        !inst->m4_comp_slot && fresh_slot) {
      inst->m4_comp_slot = fresh_slot;
      fresh_slot = NULL;
      deck_arch_m4_sync_mirrors_locked(inst);
    }
    pthread_rwlock_unlock(&inst->capture_lock);
    deck_arch_m4_comp_slot_destroy_now(fresh_slot);
    pthread_rwlock_rdlock(&inst->capture_lock);
    if (atomic_load_explicit(&inst->closing, memory_order_acquire)) {
      pthread_rwlock_unlock(&inst->capture_lock);
      return NULL;
    }
  }
  struct deck_arch_m4_comp_slot *slot = inst->m4_cap_slot ? inst->m4_cap_slot : inst->m4_comp_slot;
  if (slot) atomic_fetch_add_explicit(&slot->active_compiles, 1ull, memory_order_acq_rel);
  pthread_rwlock_unlock(&inst->capture_lock);
  return slot;
}

static API_AVAILABLE(ios(26.0), macos(26.0))
id<MTLComputePipelineState> deck_arch_m4_build_compute(struct deck_pipeline_archive *inst,
                                                       MTL4ComputePipelineDescriptor *m4desc,
                                                       NSError **err_out) {
  uint64_t t0 = deck_arch_now_ns();
  uint64_t key = deck_arch_m4_key_compute(m4desc);
  struct deck_arch_m4_snap *sn = deck_arch_m4_snap_acquire(inst);

  /* Phase 1: zero-compile MRU + reverse-order lookup with Bloom filtering. */
  id hit_obj = nil;
  if (deck_arch_m4_phase1_lookup(inst, sn, key, 1, m4desc, &hit_obj)) {
    atomic_fetch_add_explicit(&inst->hits, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&inst->hit_ns, deck_arch_now_ns() - t0, memory_order_relaxed);
    deck_arch_m4_snap_release(sn);
    return (id<MTLComputePipelineState>)hit_obj;
  }
  uint64_t t_look = deck_arch_now_ns();
  atomic_fetch_add_explicit(&inst->lookup_ns, t_look - t0, memory_order_relaxed);
  deck_arch_m4_snap_release(sn);

  /* Phase 2: lock-free compile via retained/refcounted compiler slot.
   * capture_lock is NOT held during the 50-500 ms Metal compilation. */
  id<MTLComputePipelineState> pso = nil;
  int captured = 0;
  uint64_t pend = 0;
  struct deck_arch_m4_comp_slot *slot = deck_arch_m4_acquire_comp_slot(inst);
  if (slot) {
    id<MTL4Compiler> target = (id<MTL4Compiler>)DECK_ARCH_LOAD_ID(slot->comp_ref);
    if (target) {
      pso = [target newComputePipelineStateWithDescriptor:m4desc
                                      compilerTaskOptions:nil
                                                    error:err_out];
    }
    if (pso && slot->is_capturing) {
      deck_arch_bloom_add_atomic(slot->bloom, key);
      atomic_fetch_add_explicit(&slot->captured_count, 1ull, memory_order_acq_rel);
      pthread_rwlock_rdlock(&inst->capture_lock);
      if (inst->m4_cap_slot == slot) {
        captured = 1;
        pend = atomic_fetch_add_explicit(&inst->pending_count, 1, memory_order_acq_rel) + 1;
      }
      pthread_rwlock_unlock(&inst->capture_lock);
    }
    deck_arch_m4_comp_slot_release(slot);
  }

  if (pso) {
    atomic_fetch_add_explicit(&inst->miss_ns, deck_arch_now_ns() - t_look, memory_order_relaxed);
    deck_arch_m4_post_miss(inst, captured, pend);
  }
  return pso;
}

static API_AVAILABLE(ios(26.0), macos(26.0))
id<MTLRenderPipelineState> deck_arch_m4_build_render(struct deck_pipeline_archive *inst,
                                                     MTL4RenderPipelineDescriptor *m4desc,
                                                     NSError **err_out) {
  uint64_t t0 = deck_arch_now_ns();
  uint64_t key = deck_arch_m4_key_render(m4desc);
  struct deck_arch_m4_snap *sn = deck_arch_m4_snap_acquire(inst);

  /* Phase 1: zero-compile MRU + reverse-order lookup with Bloom filtering. */
  id hit_obj = nil;
  if (deck_arch_m4_phase1_lookup(inst, sn, key, 0, m4desc, &hit_obj)) {
    atomic_fetch_add_explicit(&inst->hits, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&inst->hit_ns, deck_arch_now_ns() - t0, memory_order_relaxed);
    deck_arch_m4_snap_release(sn);
    return (id<MTLRenderPipelineState>)hit_obj;
  }
  uint64_t t_look = deck_arch_now_ns();
  atomic_fetch_add_explicit(&inst->lookup_ns, t_look - t0, memory_order_relaxed);
  deck_arch_m4_snap_release(sn);

  /* Phase 2: lock-free compile via retained/refcounted compiler slot. */
  id<MTLRenderPipelineState> pso = nil;
  int captured = 0;
  uint64_t pend = 0;
  struct deck_arch_m4_comp_slot *slot = deck_arch_m4_acquire_comp_slot(inst);
  if (slot) {
    id<MTL4Compiler> target = (id<MTL4Compiler>)DECK_ARCH_LOAD_ID(slot->comp_ref);
    if (target) {
      pso = [target newRenderPipelineStateWithDescriptor:m4desc
                                     compilerTaskOptions:nil
                                                   error:err_out];
    }
    if (pso && slot->is_capturing) {
      deck_arch_bloom_add_atomic(slot->bloom, key);
      atomic_fetch_add_explicit(&slot->captured_count, 1ull, memory_order_acq_rel);
      pthread_rwlock_rdlock(&inst->capture_lock);
      if (inst->m4_cap_slot == slot) {
        captured = 1;
        pend = atomic_fetch_add_explicit(&inst->pending_count, 1, memory_order_acq_rel) + 1;
      }
      pthread_rwlock_unlock(&inst->capture_lock);
    }
    deck_arch_m4_comp_slot_release(slot);
  }

  if (pso) {
    atomic_fetch_add_explicit(&inst->miss_ns, deck_arch_now_ns() - t_look, memory_order_relaxed);
    deck_arch_m4_post_miss(inst, captured, pend);
  }
  return pso;
}

static API_AVAILABLE(ios(26.0), macos(26.0))
MTL4ComputePipelineDescriptor *deck_arch_m4_from_compute(MTLComputePipelineDescriptor *src) {
  if (!src || !src.computeFunction) return nil;
  MTL4FunctionDescriptor *fn = deck_arch_make_mtl4_fn_retained(src.computeFunction);
  if (!fn) return nil;
  MTL4ComputePipelineDescriptor *dst = [[MTL4ComputePipelineDescriptor alloc] init];
  dst.computeFunctionDescriptor = fn;
  DECK_ARCH_OBJ_RELEASE(fn);
  dst.threadGroupSizeIsMultipleOfThreadExecutionWidth = src.threadGroupSizeIsMultipleOfThreadExecutionWidth;
  if (src.maxTotalThreadsPerThreadgroup > 0)
    dst.maxTotalThreadsPerThreadgroup = src.maxTotalThreadsPerThreadgroup;
  return dst;
}

static API_AVAILABLE(ios(26.0), macos(26.0))
MTL4RenderPipelineDescriptor *deck_arch_m4_from_render(MTLRenderPipelineDescriptor *src,
                                                       int logic_op_enabled) {
  if (!src || !src.vertexFunction || logic_op_enabled) return nil;
  if (src.vertexFunction.patchType != MTLPatchTypeNone ||
      src.tessellationPartitionMode != MTLTessellationPartitionModePow2 ||
      src.tessellationFactorStepFunction != MTLTessellationFactorStepFunctionConstant)
    return nil;

  MTL4FunctionDescriptor *vs = deck_arch_make_mtl4_fn_retained(src.vertexFunction);
  if (!vs) return nil;
  MTL4FunctionDescriptor *fs = nil;
  if (src.fragmentFunction) {
    fs = deck_arch_make_mtl4_fn_retained(src.fragmentFunction);
    if (!fs) {
      DECK_ARCH_OBJ_RELEASE(vs);
      return nil;
    }
  }

  MTL4RenderPipelineDescriptor *dst = [[MTL4RenderPipelineDescriptor alloc] init];
  dst.vertexFunctionDescriptor = vs;
  dst.fragmentFunctionDescriptor = fs;
  DECK_ARCH_OBJ_RELEASE(vs);
  DECK_ARCH_OBJ_RELEASE(fs);

  if (src.vertexDescriptor) dst.vertexDescriptor = src.vertexDescriptor;
  dst.rasterSampleCount = src.rasterSampleCount ? src.rasterSampleCount : 1;
  dst.alphaToCoverageState = src.alphaToCoverageEnabled ? MTL4AlphaToCoverageStateEnabled
                                                        : MTL4AlphaToCoverageStateDisabled;
  dst.alphaToOneState = src.alphaToOneEnabled ? MTL4AlphaToOneStateEnabled
                                              : MTL4AlphaToOneStateDisabled;
  dst.rasterizationEnabled = src.rasterizationEnabled;
  dst.inputPrimitiveTopology = src.inputPrimitiveTopology;

  for (unsigned i = 0; i < 8; i++) {
    MTLRenderPipelineColorAttachmentDescriptor *sc = src.colorAttachments[i];
    MTL4RenderPipelineColorAttachmentDescriptor *dc = dst.colorAttachments[i];
    dc.pixelFormat = sc.pixelFormat;
    if (sc.pixelFormat != MTLPixelFormatInvalid) {
      dc.blendingState = sc.blendingEnabled ? MTL4BlendStateEnabled : MTL4BlendStateDisabled;
      dc.writeMask = sc.writeMask;
      dc.rgbBlendOperation = sc.rgbBlendOperation;
      dc.alphaBlendOperation = sc.alphaBlendOperation;
      dc.sourceRGBBlendFactor = sc.sourceRGBBlendFactor;
      dc.sourceAlphaBlendFactor = sc.sourceAlphaBlendFactor;
      dc.destinationRGBBlendFactor = sc.destinationRGBBlendFactor;
      dc.destinationAlphaBlendFactor = sc.destinationAlphaBlendFactor;
    }
  }
  return dst;
}

#endif /* DECK_ARCH_HAS_MTL4_SDK */

/* ======================== Metal 3 Fallback Implementation ======================== */

static id<MTLBinaryArchive> deck_arch_m3_open_file(id<MTLDevice> dev, const char *path, NSError **err) {
  MTLBinaryArchiveDescriptor *desc = [[MTLBinaryArchiveDescriptor alloc] init];
  desc.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
  id<MTLBinaryArchive> a = [dev newBinaryArchiveWithDescriptor:desc error:err];
  DECK_ARCH_OBJ_RELEASE(desc);
  return a;
}

static int deck_arch_m3_full(struct deck_pipeline_archive *inst) {
  return atomic_load_explicit(&inst->disk_cap_reached, memory_order_acquire) ||
         atomic_load_explicit(&inst->flushed_bytes, memory_order_acquire) >= inst->max_bytes;
}

static void deck_arch_m3_load_locked(struct deck_pipeline_archive *inst, id<MTLDevice> dev) {
  @autoreleasepool {
    deck_arch_make_subdir(inst, dev, 3);
    [[NSFileManager defaultManager] createDirectoryAtPath:[NSString stringWithUTF8String:inst->sub_dir]
                              withIntermediateDirectories:YES
                                               attributes:nil
                                                    error:NULL];
    NSMutableArray *list = [[NSMutableArray alloc] init];
    struct deck_arch_file_ent *files = NULL;
    unsigned nfiles = 0, room = 0, next_idx = 0, bad = 0;
    DIR *d = opendir(inst->sub_dir);
    if (d) {
      struct dirent *e;
      while ((e = readdir(d))) {
        char path[1536];
        unsigned k = 0;
        int used = 0;
        struct stat st;
        if (sscanf(e->d_name, "chunk-%u%n", &k, &used) != 1 || !used) continue;
        snprintf(path, sizeof path, "%s/%s", inst->sub_dir, e->d_name);
        if (strcmp(e->d_name + used, ".metalar") != 0) {
          unlink(path);
          atomic_fetch_add_explicit(&inst->evictions, 1, memory_order_relaxed);
          continue;
        }
        if (k + 1 > next_idx) next_idx = k + 1;
        if (stat(path, &st) != 0 || st.st_size <= 0) continue;
        if (nfiles == room) {
          unsigned nroom = room ? room * 2 : 32;
          struct deck_arch_file_ent *grown =
              (struct deck_arch_file_ent *)realloc(files, nroom * sizeof *files);
          if (!grown) break;
          files = grown;
          room = nroom;
        }
        files[nfiles].k = k;
        files[nfiles++].size = (uint64_t)st.st_size;
      }
      closedir(d);
    }
    if (nfiles > 1) qsort(files, nfiles, sizeof *files, deck_arch_file_cmp);
    uint64_t bytes = 0;
    for (unsigned i = 0; i < nfiles; i++) {
      char path[1536];
      snprintf(path, sizeof path, "%s/chunk-%04u.metalar", inst->sub_dir, files[i].k);
      if (access(path, R_OK) != 0)
        snprintf(path, sizeof path, "%s/chunk-%u.metalar", inst->sub_dir, files[i].k);
      @autoreleasepool {
        NSError *err = nil;
        id<MTLBinaryArchive> a = deck_arch_m3_open_file(dev, path, &err);
        if (a && !err) {
          [list addObject:a];
          bytes += files[i].size;
        } else {
          unlink(path);
          bad++;
          atomic_fetch_add_explicit(&inst->evictions, 1, memory_order_relaxed);
        }
        DECK_ARCH_OBJ_RELEASE(a);
      }
    }
    free(files);
    atomic_store_explicit(&inst->flushed_bytes, bytes, memory_order_relaxed);
    atomic_store_explicit(&inst->next_chunk_idx, next_idx, memory_order_relaxed);
    if (bytes >= inst->max_bytes)
      atomic_store_explicit(&inst->disk_cap_reached, 1, memory_order_relaxed);
    dispatch_queue_t mq = dispatch_queue_create("madeira.pso-archive.m3",
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
    inst->m3_q_ref = DECK_ARCH_RETAIN_TO_VOID(mq);
    DECK_ARCH_OBJ_RELEASE(mq);
    NSArray *snap = [list copy];
    inst->m3_list_ref = DECK_ARCH_RETAIN_TO_VOID(snap);
    DECK_ARCH_OBJ_RELEASE(snap);
    DECK_ARCH_OBJ_RELEASE(list);
    fprintf(stderr,
            "[pso-archive/m3] loaded %lu chunk(s) (%.2f / %.1f MB, %u corrupt removed) in %s\n",
            (unsigned long)[(NSArray *)DECK_ARCH_LOAD_ID(inst->m3_list_ref) count],
            bytes / (1024.0 * 1024.0), inst->max_bytes / (1024.0 * 1024.0), bad, inst->sub_dir);
  }
}

/* Runs on inst->m3_q. Caller transfers ownership of open_ref. */
static void deck_arch_m3_save_archive_on_q(struct deck_pipeline_archive *inst, void *open_ref, unsigned n) {
  if (!open_ref || !n) {
    DECK_ARCH_RELEASE_VOID(open_ref);
    return;
  }
  @autoreleasepool {
    id<MTLDevice> dev = (id<MTLDevice>)DECK_ARCH_LOAD_ID(inst->device_ref);
    id<MTLBinaryArchive> open = (id<MTLBinaryArchive>)DECK_ARCH_LOAD_ID(open_ref);
    uint64_t k = atomic_fetch_add_explicit(&inst->next_chunk_idx, 1, memory_order_relaxed);
    char tmp[1536], path[1536];
    NSError *err = nil;
    struct stat st;
    snprintf(tmp, sizeof tmp, "%s/chunk-%04llu.tmp", inst->sub_dir, (unsigned long long)k);
    snprintf(path, sizeof path, "%s/chunk-%04llu.metalar", inst->sub_dir, (unsigned long long)k);
    BOOL ok = [open serializeToURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp]] error:&err];
    DECK_ARCH_RELEASE_VOID(open_ref);
    malloc_zone_pressure_relief(NULL, 0);
    atomic_fetch_add_explicit(&inst->rotations, 1, memory_order_relaxed);

    if (!ok || err || stat(tmp, &st) != 0 || st.st_size <= 0) {
      unlink(tmp);
      return;
    }
    uint64_t bytes_now = atomic_load_explicit(&inst->flushed_bytes, memory_order_acquire);
    if ((uint64_t)st.st_size > inst->max_bytes || bytes_now > inst->max_bytes - (uint64_t)st.st_size) {
      unlink(tmp);
      atomic_store_explicit(&inst->disk_cap_reached, 1, memory_order_release);
      atomic_fetch_add_explicit(&inst->evictions, 1, memory_order_relaxed);
      return;
    }
    if (rename(tmp, path) != 0) {
      unlink(tmp);
      return;
    }
    uint64_t total =
        atomic_fetch_add_explicit(&inst->flushed_bytes, (uint64_t)st.st_size, memory_order_acq_rel) +
        (uint64_t)st.st_size;
    if (total >= inst->max_bytes)
      atomic_store_explicit(&inst->disk_cap_reached, 1, memory_order_release);
    if (dev && !atomic_load_explicit(&inst->closing, memory_order_acquire)) {
      err = nil;
      id<MTLBinaryArchive> a = deck_arch_m3_open_file(dev, path, &err);
      if (a && !err) {
        void *old_list = NULL;
        pthread_mutex_lock(&inst->state_lock);
        NSArray *cur = (NSArray *)DECK_ARCH_LOAD_ID(inst->m3_list_ref);
        NSArray *updated = cur ? [cur arrayByAddingObject:a] : [NSArray arrayWithObject:a];
        old_list = inst->m3_list_ref;
        inst->m3_list_ref = DECK_ARCH_RETAIN_TO_VOID(updated);
        pthread_mutex_unlock(&inst->state_lock);
        DECK_ARCH_RELEASE_VOID(old_list);
      }
      DECK_ARCH_OBJ_RELEASE(a);
    }
  }
}

static void deck_arch_m3_flush(struct deck_pipeline_archive *inst, int force) {
  if (!inst || atomic_load_explicit(&inst->mode, memory_order_acquire) != 3 || !inst->m3_q_ref) return;
  dispatch_queue_t mq = (dispatch_queue_t)DECK_ARCH_LOAD_ID(inst->m3_q_ref);
  for (unsigned i = 0; i < DECK_ARCH_M3_SLOTS; i++) {
    struct deck_arch_m3_slot *s = &inst->m3_slots[i];
    void *handed = NULL;
    unsigned n = 0;
    if (force) {
      os_unfair_lock_lock(&s->lock);
    } else if (!os_unfair_lock_trylock(&s->lock)) {
      continue;
    }
    if (s->open_ref && s->n > 0) {
      handed = s->open_ref;
      n = s->n;
      s->open_ref = NULL;
      s->n = 0;
      atomic_fetch_sub_explicit(&inst->pending_count, (uint64_t)n, memory_order_relaxed);
    }
    os_unfair_lock_unlock(&s->lock);
    if (handed) {
      if (force) {
        dispatch_sync(mq, ^{ deck_arch_m3_save_archive_on_q(inst, handed, n); });
      } else {
        dispatch_async(mq, ^{ deck_arch_m3_save_archive_on_q(inst, handed, n); });
      }
    }
  }
  if (force) {
    dispatch_sync(mq, ^{
      if (inst->m3_open_ref && inst->m3_open_n > 0) {
        void *handed = inst->m3_open_ref;
        unsigned n = inst->m3_open_n;
        inst->m3_open_ref = NULL;
        inst->m3_open_n = 0;
        atomic_fetch_sub_explicit(&inst->pending_count, (uint64_t)n, memory_order_relaxed);
        deck_arch_m3_save_archive_on_q(inst, handed, n);
      }
      malloc_zone_pressure_relief(NULL, 0);
    });
  } else {
    dispatch_async(mq, ^{
      if (inst->m3_open_ref && inst->m3_open_n > 0) {
        void *handed = inst->m3_open_ref;
        unsigned n = inst->m3_open_n;
        inst->m3_open_ref = NULL;
        inst->m3_open_n = 0;
        atomic_fetch_sub_explicit(&inst->pending_count, (uint64_t)n, memory_order_relaxed);
        deck_arch_m3_save_archive_on_q(inst, handed, n);
      }
    });
  }
}

static void deck_arch_m3_queue_add(struct deck_pipeline_archive *inst, id descriptor, int kind) {
  if (!inst->m3_q_ref || deck_arch_m3_full(inst) || atomic_load_explicit(&inst->closing, memory_order_acquire))
    return;
  if (deck_arch_pressure_level(NULL) >= 3) return;
  dispatch_queue_t mq = (dispatch_queue_t)DECK_ARCH_LOAD_ID(inst->m3_q_ref);
  id copy = [descriptor copy];
  if (kind) ((MTLComputePipelineDescriptor *)copy).binaryArchives = nil;
  else ((MTLRenderPipelineDescriptor *)copy).binaryArchives = nil;
  void *copy_ref = DECK_ARCH_RETAIN_TO_VOID(copy);
  DECK_ARCH_OBJ_RELEASE(copy);
  dispatch_async(mq, ^{
    @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)DECK_ARCH_LOAD_ID(inst->device_ref);
      id desc_obj = DECK_ARCH_LOAD_ID(copy_ref);
      NSError *err = nil;
      BOOL ok = NO;
      if (!inst->m3_open_ref && !deck_arch_m3_full(inst) && dev) {
        MTLBinaryArchiveDescriptor *ad = [[MTLBinaryArchiveDescriptor alloc] init];
        id<MTLBinaryArchive> a = [dev newBinaryArchiveWithDescriptor:ad error:&err];
        DECK_ARCH_OBJ_RELEASE(ad);
        if (a) {
          inst->m3_open_ref = DECK_ARCH_RETAIN_TO_VOID(a);
          DECK_ARCH_OBJ_RELEASE(a);
        }
        err = nil;
      }
      if (inst->m3_open_ref && desc_obj) {
        id<MTLBinaryArchive> open = (id<MTLBinaryArchive>)DECK_ARCH_LOAD_ID(inst->m3_open_ref);
        ok = kind ? [open addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor *)desc_obj error:&err]
                  : [open addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor *)desc_obj error:&err];
      }
      void *local_copy = copy_ref;
      DECK_ARCH_RELEASE_VOID(local_copy);
      inst->m3_last_add_ns = deck_arch_now_ns();
      if (ok && !err) {
        atomic_fetch_add_explicit(&inst->m3_added, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&inst->pending_count, 1, memory_order_relaxed);
        inst->m3_open_n++;
        uint32_t pr = deck_arch_pressure_level(NULL);
        if (inst->m3_open_n >= inst->chunk_limit || (pr >= 2 && inst->m3_open_n >= 16)) {
          void *handed = inst->m3_open_ref;
          unsigned n = inst->m3_open_n;
          inst->m3_open_ref = NULL;
          inst->m3_open_n = 0;
          atomic_fetch_sub_explicit(&inst->pending_count, (uint64_t)n, memory_order_relaxed);
          deck_arch_m3_save_archive_on_q(inst, handed, n);
        } else {
          deck_arch_arm_idle_timer(inst);
        }
      } else {
        atomic_fetch_add_explicit(&inst->m3_add_failed, 1, memory_order_relaxed);
      }
    }
  });
}

static id deck_arch_m3_build(struct deck_pipeline_archive *inst, id<MTLDevice> dev,
                             id descriptor, int kind, MTLPipelineOption options, NSError **err_out) {
  uint64_t t0 = deck_arch_now_ns();
  pthread_mutex_lock(&inst->state_lock);
  void *list_ref = DECK_ARCH_RETAIN_TO_VOID(DECK_ARCH_LOAD_ID(inst->m3_list_ref));
  pthread_mutex_unlock(&inst->state_lock);
  NSArray *list = (NSArray *)DECK_ARCH_LOAD_ID(list_ref);

  id pso = nil;
  NSError *err = nil;
  if (list && list.count > 0) {
    if (kind) {
      MTLComputePipelineDescriptor *cd = (MTLComputePipelineDescriptor *)descriptor;
      cd.binaryArchives = list;
      pso = [dev newComputePipelineStateWithDescriptor:cd
                                               options:(MTLPipelineOption)(options | MTLPipelineOptionFailOnBinaryArchiveMiss)
                                            reflection:nil
                                                 error:&err];
      cd.binaryArchives = nil;
    } else {
      MTLRenderPipelineDescriptor *rd = (MTLRenderPipelineDescriptor *)descriptor;
      rd.binaryArchives = list;
      pso = [dev newRenderPipelineStateWithDescriptor:rd
                                              options:(MTLPipelineOption)(options | MTLPipelineOptionFailOnBinaryArchiveMiss)
                                           reflection:nil
                                                error:&err];
      rd.binaryArchives = nil;
    }
    if (pso) {
      atomic_fetch_add_explicit(&inst->hits, 1, memory_order_relaxed);
      atomic_fetch_add_explicit(&inst->hit_ns, deck_arch_now_ns() - t0, memory_order_relaxed);
      DECK_ARCH_RELEASE_VOID(list_ref);
      return pso;
    }
    err = nil;
  }
  DECK_ARCH_RELEASE_VOID(list_ref);

  uint32_t pr = deck_arch_pressure_level(NULL);
  /* Inline add via bounded slots (avoids double compile). */
  if (inst->inline_m3 && inst->m3_q_ref && !deck_arch_m3_full(inst) && pr < 3 && inst->chunk_limit > 0) {
    struct deck_arch_m3_slot *s = NULL;
    for (unsigned i = 0; i < DECK_ARCH_M3_SLOTS && !s; i++) {
      if (os_unfair_lock_trylock(&inst->m3_slots[i].lock)) s = &inst->m3_slots[i];
    }
    if (s) {
      NSError *ae = nil;
      if (!s->open_ref) {
        MTLBinaryArchiveDescriptor *ad = [[MTLBinaryArchiveDescriptor alloc] init];
        id<MTLBinaryArchive> a = [dev newBinaryArchiveWithDescriptor:ad error:&ae];
        DECK_ARCH_OBJ_RELEASE(ad);
        if (a) {
          s->open_ref = DECK_ARCH_RETAIN_TO_VOID(a);
          DECK_ARCH_OBJ_RELEASE(a);
        }
        ae = nil;
      }
      id<MTLBinaryArchive> open = (id<MTLBinaryArchive>)DECK_ARCH_LOAD_ID(s->open_ref);
      BOOL ok = open && (kind ? [open addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor *)descriptor error:&ae]
                              : [open addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor error:&ae]);
      void *handed = NULL;
      unsigned handed_n = 0;
      if (ok && !ae) {
        NSArray *one = [NSArray arrayWithObject:open];
        if (kind) {
          MTLComputePipelineDescriptor *cd = (MTLComputePipelineDescriptor *)descriptor;
          cd.binaryArchives = one;
          pso = [dev newComputePipelineStateWithDescriptor:cd options:options reflection:nil error:err_out];
          cd.binaryArchives = nil;
        } else {
          MTLRenderPipelineDescriptor *rd = (MTLRenderPipelineDescriptor *)descriptor;
          rd.binaryArchives = one;
          pso = [dev newRenderPipelineStateWithDescriptor:rd options:options reflection:nil error:err_out];
          rd.binaryArchives = nil;
        }
        if (pso) {
          s->last_ns = deck_arch_now_ns();
          s->n++;
          atomic_fetch_add_explicit(&inst->pending_count, 1, memory_order_relaxed);
          atomic_fetch_add_explicit(&inst->misses, 1, memory_order_relaxed);
          atomic_fetch_add_explicit(&inst->m3_inline, 1, memory_order_relaxed);
          if (s->n >= inst->chunk_limit || (pr >= 2 && s->n >= 16)) {
            handed = s->open_ref;
            handed_n = s->n;
            s->open_ref = NULL;
            s->n = 0;
            atomic_fetch_sub_explicit(&inst->pending_count, (uint64_t)handed_n, memory_order_relaxed);
          }
        }
      }
      os_unfair_lock_unlock(&s->lock);
      if (handed) {
        dispatch_queue_t mq = (dispatch_queue_t)DECK_ARCH_LOAD_ID(inst->m3_q_ref);
        dispatch_async(mq, ^{ deck_arch_m3_save_archive_on_q(inst, handed, handed_n); });
      } else if (pso) {
        deck_arch_arm_idle_timer(inst);
      }
      if (pso) return pso;
    }
  }

  /* Direct compile + async archive add fallback. */
  err = nil;
  pso = kind ? (id)[dev newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                                      options:options
                                                   reflection:nil
                                                        error:&err]
             : (id)[dev newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                     options:options
                                                  reflection:nil
                                                       error:&err];
  if (err_out) *err_out = err;
  if (pso && !err) {
    atomic_fetch_add_explicit(&inst->misses, 1, memory_order_relaxed);
    deck_arch_m3_queue_add(inst, descriptor, kind);
  }
  return pso;
}

/* ======================== Unified Public Entry Points ======================== */

static void deck_arch_ensure_loaded(struct deck_pipeline_archive *inst, id<MTLDevice> dev) {
  if (!inst || !dev) return;
  if (atomic_load_explicit(&inst->named, memory_order_acquire) != 2) return;
  if (atomic_load_explicit(&inst->loaded, memory_order_acquire) == 2) return;

  pthread_mutex_lock(&inst->init_lock);
  if (atomic_load_explicit(&inst->loaded, memory_order_acquire) == 2 ||
      atomic_load_explicit(&inst->closing, memory_order_acquire)) {
    pthread_mutex_unlock(&inst->init_lock);
    return;
  }

  inst->device_ref = DECK_ARCH_RETAIN_TO_VOID(dev);
  inst->chunk_limit = (uint32_t)deck_arch_env_u64("MADEIRA_ARCH_CHUNK", DECK_ARCH_DEFAULT_CHUNK, 0, 16384);
  uint64_t max_bytes_ov = deck_arch_env_u64("MADEIRA_PSO_ARCHIVE_MAX_BYTES", 0, 0, 64ull << 30);
  if (max_bytes_ov > 0) {
    inst->max_bytes = max_bytes_ov;
  } else {
    uint64_t max_mb = deck_arch_env_u64("MADEIRA_PSO_ARCHIVE_MB", DECK_ARCH_DEFAULT_MAX_MB, 1, 65536);
    inst->max_bytes = max_mb << 20;
  }
  inst->rotate_every = (uint32_t)deck_arch_env_u64("MADEIRA_ARCH_COMPILER_ROTATE",
                                                   DECK_ARCH_DEFAULT_ROTATE, 0, 1048576);
  inst->m4_max_inflight = (uint32_t)deck_arch_env_u64("MADEIRA_ARCH_MAX_INFLIGHT",
                                                      DECK_ARCH_M4_DEFAULT_INFLIGHT, 1, 4);
  inst->inline_m3 = deck_arch_env_bool("MADEIRA_PSO_ARCHIVE_INLINE", 1);

  /* Create cancellable idle flush timer (disarmed until first capture). */
  dispatch_queue_t tq = dispatch_queue_create("madeira.pso-archive.timer",
      dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
  if (tq) {
    inst->timer_q_ref = DECK_ARCH_RETAIN_TO_VOID(tq);
    dispatch_source_t tm = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, tq);
    if (tm) {
      dispatch_source_set_timer(tm, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER, 0);
      dispatch_source_set_event_handler(tm, ^{
        atomic_store_explicit(&inst->timer_armed, 0, memory_order_relaxed);
        if (atomic_load_explicit(&inst->closing, memory_order_acquire)) return;
        uint64_t last = atomic_load_explicit(&inst->last_capture_ns, memory_order_relaxed);
        uint64_t now = deck_arch_now_ns();
        if (now >= last && (now - last) >= (DECK_ARCH_IDLE_FLUSH_NS - 500000000ull)) {
          if (atomic_load_explicit(&inst->pending_count, memory_order_acquire) > 0) {
#if DECK_ARCH_HAS_MTL4_SDK
            if (atomic_load_explicit(&inst->mode, memory_order_acquire) == 4) {
              if (@available(iOS 26.0, macOS 26.0, *)) {
                deck_arch_m4_flush_ex(inst, 1, 0);
              }
            } else {
              deck_arch_flush(inst, 0);
            }
#else
            deck_arch_flush(inst, 0);
#endif
          }
        } else if (atomic_load_explicit(&inst->pending_count, memory_order_acquire) > 0) {
          deck_arch_arm_idle_timer(inst);
        }
      });
      inst->idle_timer_ref = DECK_ARCH_RETAIN_TO_VOID(tm);
      dispatch_resume(tm);
      DECK_ARCH_OBJ_RELEASE(tm);
    }
    DECK_ARCH_OBJ_RELEASE(tq);
  }

  int want_m4 = !inst->force_m3 && deck_arch_env_bool("MADEIRA_PSO_ARCHIVE_MTL4", 1);
  int m4_ok = 0;
#if DECK_ARCH_HAS_MTL4_SDK
  if (want_m4 && deck_arch_device_supports_mtl4(dev)) {
    if (@available(iOS 26.0, macOS 26.0, *)) {
      m4_ok = deck_arch_m4_load_locked(inst, dev);
    }
  }
#else
  (void)want_m4;
#endif
  if (m4_ok) {
    atomic_store_explicit(&inst->mode, 4, memory_order_release);
  } else {
    deck_arch_m3_load_locked(inst, dev);
    atomic_store_explicit(&inst->mode, 3, memory_order_release);
  }
  atomic_store_explicit(&inst->loaded, 2, memory_order_release);
  pthread_mutex_unlock(&inst->init_lock);
}

static void deck_arch_flush(struct deck_pipeline_archive *inst, int force);

struct deck_arch_warmup_job {
  struct deck_pipeline_archive *inst;
  void *dev_ref;
};

static void deck_arch_warmup_worker_trampoline(void *ctx) {
  struct deck_arch_warmup_job *job = (struct deck_arch_warmup_job *)ctx;
  if (!job) return;
  struct deck_pipeline_archive *inst = job->inst;
  void *dev_ref = job->dev_ref;
  free(job);
  @autoreleasepool {
    id<MTLDevice> dev = (id<MTLDevice>)DECK_ARCH_LOAD_ID(dev_ref);
    if (dev && !atomic_load_explicit(&inst->closing, memory_order_acquire))
      deck_arch_ensure_loaded(inst, dev);
  }
  DECK_ARCH_RELEASE_VOID(dev_ref);
  pthread_mutex_lock(&inst->warmup_lock);
  if (atomic_fetch_sub_explicit(&inst->warmup_inflight, 1ull, memory_order_acq_rel) == 1ull)
    pthread_cond_broadcast(&inst->warmup_cond);
  pthread_mutex_unlock(&inst->warmup_lock);
}

/* One-shot asynchronous cold-start archive preload when an explicit D3D12
 * archive directory (dir_source == 2) and an MTLDevice are both available.
 * Safe against concurrent destroy via warmup_inflight drain. */
static int deck_arch_maybe_async_warmup(struct deck_pipeline_archive *inst, id<MTLDevice> dev) {
  if (!inst || !dev) return 0;
  if (!deck_arch_env_bool("MADEIRA_ARCH_ASYNC_WARMUP", 1)) return 0;
  if (atomic_load_explicit(&inst->closing, memory_order_acquire)) return 0;
  if (atomic_load_explicit(&inst->named, memory_order_acquire) != 2) return 0;
  if (atomic_load_explicit(&inst->dir_source, memory_order_acquire) != 2) return 0;
  if (atomic_load_explicit(&inst->loaded, memory_order_acquire) != 0) return 0;
  int expect = 0;
  if (!atomic_compare_exchange_strong_explicit(&inst->warmup_scheduled, &expect, 1,
                                               memory_order_acq_rel, memory_order_relaxed))
    return 0;

  void *dev_ref = DECK_ARCH_RETAIN_TO_VOID(dev);
  struct deck_arch_warmup_job *job = (struct deck_arch_warmup_job *)calloc(1, sizeof *job);
  if (!job) {
    DECK_ARCH_RELEASE_VOID(dev_ref);
    return 0;
  }
  pthread_mutex_lock(&inst->warmup_lock);
  if (atomic_load_explicit(&inst->closing, memory_order_acquire)) {
    pthread_mutex_unlock(&inst->warmup_lock);
    free(job);
    DECK_ARCH_RELEASE_VOID(dev_ref);
    return 0;
  }
  atomic_fetch_add_explicit(&inst->warmup_inflight, 1ull, memory_order_acq_rel);
  pthread_mutex_unlock(&inst->warmup_lock);

  job->inst = inst;
  job->dev_ref = dev_ref;
  dispatch_async_f(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   job, deck_arch_warmup_worker_trampoline);
  return 1;
}

static void deck_arch_flush(struct deck_pipeline_archive *inst, int force) {
  if (!inst) return;
  int m = atomic_load_explicit(&inst->mode, memory_order_acquire);
#if DECK_ARCH_HAS_MTL4_SDK
  if (m == 4) {
    if (@available(iOS 26.0, macOS 26.0, *)) {
      deck_arch_m4_flush(inst, force);
      return;
    }
  }
#endif
  if (m == 3) {
    deck_arch_m3_flush(inst, force);
    return;
  }
  if (force) malloc_zone_pressure_relief(NULL, 0);
}

static void deck_arch_get_stats(struct deck_pipeline_archive *inst, struct deck_archive_stats *out) {
  if (!out) return;
  memset(out, 0, sizeof *out);
  if (!inst) return;
  int m = atomic_load_explicit(&inst->mode, memory_order_acquire);
  out->mode = (uint64_t)m;
  pthread_mutex_lock(&inst->state_lock);
  if (m == 4 && inst->m4_snapshot_ref)
    out->chunks = (uint64_t)[(NSArray *)DECK_ARCH_LOAD_ID(inst->m4_snapshot_ref) count];
  else if (m == 3 && inst->m3_list_ref)
    out->chunks = (uint64_t)[(NSArray *)DECK_ARCH_LOAD_ID(inst->m3_list_ref) count];
  pthread_mutex_unlock(&inst->state_lock);
  out->hits = atomic_load_explicit(&inst->hits, memory_order_relaxed);
  out->misses = atomic_load_explicit(&inst->misses, memory_order_relaxed);
  out->rotations = atomic_load_explicit(&inst->rotations, memory_order_relaxed);
  out->evictions = atomic_load_explicit(&inst->evictions, memory_order_relaxed);
  out->disk_bytes = atomic_load_explicit(&inst->flushed_bytes, memory_order_relaxed);
  out->pending = atomic_load_explicit(&inst->pending_count, memory_order_relaxed) +
                 atomic_load_explicit(&inst->m4_inflight_pipes, memory_order_relaxed);
}

static id<MTLComputePipelineState>
deck_arch_new_compute_pso(struct deck_pipeline_archive *inst, id<MTLDevice> dev,
                          MTLComputePipelineDescriptor *descriptor,
                          MTLPipelineOption options, NSError **err_out) {
  if (!dev || !descriptor) return nil;
  if (inst && atomic_load_explicit(&inst->named, memory_order_acquire) == 2 &&
      !atomic_load_explicit(&inst->closing, memory_order_acquire)) {
    deck_arch_ensure_loaded(inst, dev);
    int m = atomic_load_explicit(&inst->mode, memory_order_acquire);
    if (m == 4 && DECK_ARCH_LOAD_ID(inst->device_ref) == dev) {
#if DECK_ARCH_HAS_MTL4_SDK
      if (@available(iOS 26.0, macOS 26.0, *)) {
        MTL4ComputePipelineDescriptor *m4desc = deck_arch_m4_from_compute(descriptor);
        if (m4desc) {
          NSError *m4err = nil;
          id<MTLComputePipelineState> pso = deck_arch_m4_build_compute(inst, m4desc, &m4err);
          DECK_ARCH_OBJ_RELEASE(m4desc);
          if (pso) {
            if (err_out) *err_out = nil;
            return pso;
          }
          /* Transparently fall back to direct Metal 3 creation if Metal 4 refused descriptor. */
        }
      }
#endif
    } else if (m == 3 && DECK_ARCH_LOAD_ID(inst->device_ref) == dev) {
      return (id<MTLComputePipelineState>)deck_arch_m3_build(inst, dev, descriptor, 1, options, err_out);
    }
  }
  return [dev newComputePipelineStateWithDescriptor:descriptor options:options reflection:nil error:err_out];
}

static id<MTLRenderPipelineState>
deck_arch_new_render_pso(struct deck_pipeline_archive *inst, id<MTLDevice> dev,
                         MTLRenderPipelineDescriptor *descriptor,
                         MTLPipelineOption options, int logic_op_enabled, NSError **err_out) {
  if (!dev || !descriptor) return nil;
  if (inst && atomic_load_explicit(&inst->named, memory_order_acquire) == 2 &&
      !atomic_load_explicit(&inst->closing, memory_order_acquire)) {
    deck_arch_ensure_loaded(inst, dev);
    int m = atomic_load_explicit(&inst->mode, memory_order_acquire);
    if (m == 4 && DECK_ARCH_LOAD_ID(inst->device_ref) == dev) {
#if DECK_ARCH_HAS_MTL4_SDK
      if (@available(iOS 26.0, macOS 26.0, *)) {
        MTL4RenderPipelineDescriptor *m4desc = deck_arch_m4_from_render(descriptor, logic_op_enabled);
        if (m4desc) {
          NSError *m4err = nil;
          id<MTLRenderPipelineState> pso = deck_arch_m4_build_render(inst, m4desc, &m4err);
          DECK_ARCH_OBJ_RELEASE(m4desc);
          if (pso) {
            if (err_out) *err_out = nil;
            return pso;
          }
          /* Transparently fall back to direct Metal 3 creation on exotic descriptors. */
        }
      }
#else
      (void)logic_op_enabled;
#endif
    } else if (m == 3 && DECK_ARCH_LOAD_ID(inst->device_ref) == dev) {
      return (id<MTLRenderPipelineState>)deck_arch_m3_build(inst, dev, descriptor, 0, options, err_out);
    }
  }
  return [dev newRenderPipelineStateWithDescriptor:descriptor options:options reflection:nil error:err_out];
}

static void deck_arch_destroy(struct deck_pipeline_archive *inst, int flush_before_close) {
  if (!inst) return;
  if (flush_before_close) deck_arch_flush(inst, 1);
  atomic_store_explicit(&inst->closing, 1, memory_order_release);

  pthread_mutex_lock(&inst->warmup_lock);
  while (atomic_load_explicit(&inst->warmup_inflight, memory_order_acquire) > 0ull)
    pthread_cond_wait(&inst->warmup_cond, &inst->warmup_lock);
  pthread_mutex_unlock(&inst->warmup_lock);

  pthread_mutex_lock(&inst->m4_inflight_lock);
  pthread_cond_broadcast(&inst->m4_inflight_cond);
  pthread_mutex_unlock(&inst->m4_inflight_lock);

  if (inst->idle_timer_ref) {
    dispatch_source_t tm = (dispatch_source_t)DECK_ARCH_LOAD_ID(inst->idle_timer_ref);
    dispatch_source_cancel(tm);
    if (inst->timer_q_ref) {
      dispatch_queue_t tq = (dispatch_queue_t)DECK_ARCH_LOAD_ID(inst->timer_q_ref);
      dispatch_sync(tq, ^{});
    }
    DECK_ARCH_RELEASE_VOID(inst->idle_timer_ref);
  }
  DECK_ARCH_RELEASE_VOID(inst->timer_q_ref);
  if (inst->m4_flush_q_ref) {
    dispatch_queue_t fq = (dispatch_queue_t)DECK_ARCH_LOAD_ID(inst->m4_flush_q_ref);
    dispatch_sync_f(fq, NULL, deck_arch_m4_noop_barrier);
    DECK_ARCH_RELEASE_VOID(inst->m4_flush_q_ref);
  }
  if (inst->m3_q_ref) {
    dispatch_queue_t mq = (dispatch_queue_t)DECK_ARCH_LOAD_ID(inst->m3_q_ref);
    dispatch_sync(mq, ^{
      DECK_ARCH_RELEASE_VOID(inst->m3_open_ref);
      inst->m3_open_n = 0;
    });
    DECK_ARCH_RELEASE_VOID(inst->m3_q_ref);
  }
  for (unsigned i = 0; i < DECK_ARCH_M3_SLOTS; i++) {
    os_unfair_lock_lock(&inst->m3_slots[i].lock);
    void *r = inst->m3_slots[i].open_ref;
    inst->m3_slots[i].open_ref = NULL;
    inst->m3_slots[i].n = 0;
    os_unfair_lock_unlock(&inst->m3_slots[i].lock);
    DECK_ARCH_RELEASE_VOID(r);
  }

  pthread_rwlock_wrlock(&inst->capture_lock);
#if DECK_ARCH_HAS_MTL4_SDK
  struct deck_arch_m4_comp_slot *cap_s = inst->m4_cap_slot;
  struct deck_arch_m4_comp_slot *comp_s = inst->m4_comp_slot;
  if (cap_s) atomic_store_explicit(&cap_s->detached, 1, memory_order_release);
  if (comp_s) atomic_store_explicit(&comp_s->detached, 1, memory_order_release);
  inst->m4_cap_slot = NULL;
  inst->m4_comp_slot = NULL;
  deck_arch_m4_sync_mirrors_locked(inst);
#else
  void *s = inst->m4_serializer_ref;
  void *cc = inst->m4_capture_comp_ref;
  void *co = inst->m4_compile_comp_ref;
  inst->m4_serializer_ref = NULL;
  inst->m4_capture_comp_ref = NULL;
  inst->m4_compile_comp_ref = NULL;
#endif
  pthread_rwlock_unlock(&inst->capture_lock);
#if DECK_ARCH_HAS_MTL4_SDK
  deck_arch_m4_comp_slot_wait_and_destroy(cap_s);
  deck_arch_m4_comp_slot_wait_and_destroy(comp_s);
#else
  DECK_ARCH_RELEASE_VOID(s);
  DECK_ARCH_RELEASE_VOID(cc);
  DECK_ARCH_RELEASE_VOID(co);
#endif

  pthread_mutex_lock(&inst->state_lock);
#if DECK_ARCH_HAS_MTL4_SDK
  struct deck_arch_m4_snap *sn = inst->m4_snap_ptr;
  inst->m4_snap_ptr = NULL;
  inst->m4_snapshot_ref = NULL;
#else
  void *snap = inst->m4_snapshot_ref;
  inst->m4_snapshot_ref = NULL;
#endif
  void *arr = inst->m4_archives_ref;
  void *m3l = inst->m3_list_ref;
  inst->m4_archives_ref = NULL;
  inst->m3_list_ref = NULL;
  pthread_mutex_unlock(&inst->state_lock);
#if DECK_ARCH_HAS_MTL4_SDK
  deck_arch_m4_snap_release(sn);
#else
  DECK_ARCH_RELEASE_VOID(snap);
#endif
  DECK_ARCH_RELEASE_VOID(arr);
  DECK_ARCH_RELEASE_VOID(m3l);
  DECK_ARCH_RELEASE_VOID(inst->device_ref);

  pthread_mutex_destroy(&inst->init_lock);
  pthread_rwlock_destroy(&inst->capture_lock);
  pthread_mutex_destroy(&inst->state_lock);
  pthread_mutex_destroy(&inst->flush_lock);
  pthread_cond_destroy(&inst->warmup_cond);
  pthread_mutex_destroy(&inst->warmup_lock);
  pthread_cond_destroy(&inst->m4_inflight_cond);
  pthread_mutex_destroy(&inst->m4_inflight_lock);
}

/* ======================== Global Singleton & MadeiraCtl Ops 40..43 ======================== */

static struct deck_pipeline_archive g_deck_arch;
static dispatch_once_t g_deck_arch_once;

static void deck_arch_global_atexit(void) {
  @autoreleasepool {
    deck_arch_flush(&g_deck_arch, 1);
  }
}

static struct deck_pipeline_archive *deck_arch_global(void) {
  dispatch_once(&g_deck_arch_once, ^{
    deck_arch_init(&g_deck_arch);
    atexit(deck_arch_global_atexit);
  });
  return &g_deck_arch;
}

static int deck_arch_global_set_dir(const char *dir) {
  return deck_arch_set_dir(deck_arch_global(), dir);
}

static int deck_arch_global_auto_init_dxmt(const char *tag) {
  return deck_arch_auto_init_dxmt(deck_arch_global(), tag);
}

static void deck_arch_global_auto_init_if_needed(void) {
  struct deck_pipeline_archive *a = deck_arch_global();
  if (atomic_load_explicit(&a->named, memory_order_acquire) == 0)
    deck_arch_auto_init_dxmt(a, NULL);
}

/* Handle MadeiraCtl op 40..43.
 *   op 40: phys_footprint (MiB -> ptr) + pressure tier 0..3 (-> len); opt-in 100 ms cache; ret=1
 *   op 41: force flush pending archive chunks + malloc_zone_pressure_relief; len=chunks, ret=1
 *   op 42: auto-initialize persistent archive directory for DXMT (ptr=0,len=0 or explicit dir); ret=1/0
 *   op 43: query runtime status & stats (writes struct deck_archive_stats if ptr && len>=64,
 *          and always fills ret=mode, len=(chunks<<32)|(hits&0xffffffff), name=summary) */
static uint32_t deck_arch_ctl_op40(uint64_t *io_ptr, uint64_t *io_len) {
  uint64_t mb = 0;
  uint32_t lvl = deck_arch_pressure_level(&mb);
  if (io_ptr) *io_ptr = mb;
  if (io_len) *io_len = (uint64_t)lvl;
  return (mb > 0 || getenv("MADEIRA_MEM_PRESSURE_OVERRIDE") != NULL) ? 1u : 0u;
}

static uint32_t deck_arch_ctl_op41(uint64_t *io_len) {
  struct deck_pipeline_archive *a = deck_arch_global();
  struct deck_archive_stats st;
  deck_arch_flush(a, 1);
  malloc_zone_pressure_relief(NULL, 0);
  deck_arch_get_stats(a, &st);
  if (io_len) *io_len = st.chunks;
  return 1u;
}

static uint32_t deck_arch_ctl_op42(uint64_t ptr, const char *name) {
  if (ptr) return (uint32_t)deck_arch_global_set_dir((const char *)(uintptr_t)ptr);
  return (uint32_t)deck_arch_global_auto_init_dxmt(name && name[0] ? name : NULL);
}

static uint32_t deck_arch_ctl_op43(uint64_t ptr, uint64_t *io_len, char *name_buf, size_t name_cap) {
  struct deck_pipeline_archive *a = deck_arch_global();
  struct deck_archive_stats st;
  deck_arch_get_stats(a, &st);
  if (ptr && io_len && *io_len >= sizeof(st))
    memcpy((void *)(uintptr_t)ptr, &st, sizeof(st));
  if (io_len) *io_len = (st.chunks << 32) | (st.hits & 0xffffffffull);
  if (name_buf && name_cap > 0) {
    snprintf(name_buf, name_cap, "m%llu chunks=%llu hits=%llu misses=%llu rot=%llu evict=%llu mb=%llu expired=%llu",
             (unsigned long long)st.mode, (unsigned long long)st.chunks,
             (unsigned long long)st.hits, (unsigned long long)st.misses,
             (unsigned long long)st.rotations, (unsigned long long)st.evictions,
             (unsigned long long)(st.disk_bytes >> 20),
             (unsigned long long)deck_arch_fn_lib_expired_count());
  }
  if (st.mode) return (uint32_t)st.mode;
  return atomic_load_explicit(&a->named, memory_order_acquire) == 2 ? 1u : 0u;
}

#endif /* DECK_PIPELINE_ARCHIVE_H */
