/* SPDX-License-Identifier: GPL-3.0-only
 * GLaDiOS Metal 4 execution & synchronization backend (iOS 26/27 & macOS 26/27).
 *
 * Pure static/inline Objective-C implementation with zero new exported symbols
 * (no ObjC @interface classes, all helpers static). Compatible with both MRC
 * (WineMetal unixlib) and ARC (standalone tests), guarded by
 * @available(iOS 26.0, macOS 26.0, *) with transparent fallback to Metal 3 on
 * iOS 18-25 or when MADEIRA_MTL4=0.
 *
 * Key architecture:
 *  - Pooled 16-slot MTL4CommandAllocator + MTL4CommandBuffer ring tracked via
 *    an internal MTLSharedEvent timeline (zero per-frame CB allocation/GC).
 *  - Per-slot reusable MTL4ArgumentTable trio (vertex/fragment/compute,
 *    31 buffers / 128 textures / 16 samplers) + 256 KB inline setBytes ring.
 *  - Unified Metal 4 stage barriers:
 *      * barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:
 *      * barrierAfterQueueStages:beforeStages:visibilityOptions:
 *      * barrierAfterStages:beforeQueueStages:visibilityOptions:
 *    coalescing consecutive compute/blit work into one MTL4ComputeCommandEncoder
 *    without encoder splits or per-encoder MTLFence stalls.
 *  - Unified Compute+Blit encoding via MTL4ComputeCommandEncoder.
 *  - Two-phase batch execution (pre-flight validation -> commit) guaranteeing
 *    zero side effects on unsupported operations and clean Metal 3 fallback.
 */
#ifndef DECK_METAL4_BACKEND_H
#define DECK_METAL4_BACKEND_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#if defined(DECK_MTL4_ENABLE_METALFX)
#import <MetalFX/MetalFX.h>
#endif
#include <TargetConditionals.h>
#include <mach/mach_time.h>
#include <objc/runtime.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define DECK_MTL4_UNUSED __attribute__((unused))

/* ---- ARC / MRC ownership helpers ---------------------------------------- */
#if __has_feature(objc_arc)
#define DECK_MTL4_ARC 1
#define DECK_MTL4_STORE_RETAIN(obj) ((obj) ? (__bridge_retained void *)(obj) : NULL)
#define DECK_MTL4_BORROW(ptr)       ((__bridge __unsafe_unretained id)(ptr))
#define DECK_MTL4_RELEASE_PTR(ptr)  do { if (ptr) { (void)(__bridge_transfer id)(ptr); (ptr) = NULL; } } while (0)
#define DECK_MTL4_HANDLE_OBJ(h)     ((__bridge __unsafe_unretained id)(void *)(uintptr_t)(h))
#define DECK_MTL4_OBJ_HANDLE(o)     ((uint64_t)(uintptr_t)(__bridge void *)(o))
#define DECK_MTL4_LOCAL_RELEASE(o)  do { (void)(o); } while (0)
#define DECK_MTL4_UNRETAINED        __unsafe_unretained
#else
#define DECK_MTL4_ARC 0
#define DECK_MTL4_STORE_RETAIN(obj) ((obj) ? (void *)[(obj) retain] : NULL)
#define DECK_MTL4_BORROW(ptr)       ((id)(ptr))
#define DECK_MTL4_RELEASE_PTR(ptr)  do { if (ptr) { [(id)(ptr) release]; (ptr) = NULL; } } while (0)
#define DECK_MTL4_HANDLE_OBJ(h)     ((id)(uintptr_t)(h))
#define DECK_MTL4_OBJ_HANDLE(o)     ((uint64_t)(uintptr_t)(o))
#define DECK_MTL4_LOCAL_RELEASE(o)  do { [(o) release]; } while (0)
#define DECK_MTL4_UNRETAINED
#endif

/* ---- Constants & MadeiraCtl opcodes (50..62 reserved for Metal 4 backend) */
enum {
    DECK_MTL4_CTL_QUERY_CAPS        = 50,
    DECK_MTL4_CTL_QUEUE_CREATE      = 51,
    DECK_MTL4_CTL_QUEUE_DESTROY     = 52,
    DECK_MTL4_CTL_QUEUE_RESIDENCY   = 53,
    DECK_MTL4_CTL_EXECUTE_BATCH     = 54,
    DECK_MTL4_CTL_WAIT_IDLE         = 55,
    DECK_MTL4_CTL_GET_STATS         = 56,
    DECK_MTL4_CTL_SET_CONFIG        = 57,
    DECK_MTL4_CTL_ENCODE_WMT_BATCH  = 58,
    DECK_MTL4_CTL_RESET_STATS       = 59,
    DECK_MTL4_CTL_FX_TEMPORAL       = 60,
    DECK_MTL4_CTL_PREPARE_WMT_BATCH = 61,
    DECK_MTL4_CTL_COMMIT_PREPARED   = 62,
    DECK_MTL4_CTL_GET_FEEDBACK      = 63,
};

#define DECK_MTL4_ALLOCATOR_SLOTS    16u
#define DECK_MTL4_MAX_ARG_BUFFERS    31u
#define DECK_MTL4_MAX_ARG_TEXTURES   128u
#define DECK_MTL4_MAX_ARG_SAMPLERS   16u
#define DECK_MTL4_SCRATCH_DEFAULT    (256u * 1024u)
#define DECK_MTL4_SCRATCH_MAX        (4u * 1024u * 1024u)
#define DECK_MTL4_AUTO_RES_SLOTS     2048u
#define DECK_MTL4_AUTO_RES_MASK      (DECK_MTL4_AUTO_RES_SLOTS - 1u)
#define DECK_MTL4_MAX_EXT_RESSETS    30u
#define DECK_MTL4_HCACHE_SLOTS       512u
#define DECK_MTL4_HCACHE_MASK        (DECK_MTL4_HCACHE_SLOTS - 1u)
#define DECK_MTL4_BB_POOL_SIZE       4u
#define DECK_MTL4_BB_DEFAULT_CAP     (64u * 1024u)
#define DECK_MTL4_BB_SHRINK_CAP      (512u * 1024u)
#define DECK_MTL4_MAX_PREPARED       16u
#define DECK_MTL4_COMMIT_FLAG_CANCEL 1u

/* Mode values */
enum DeckMTL4Mode {
    DECK_MTL4_MODE_OFF  = 0,
    DECK_MTL4_MODE_ON   = 1,
    DECK_MTL4_MODE_AUTO = 2,
};

/* Feature capability bitmask */
enum DeckMTL4FeatureBits {
    DECK_MTL4_FEAT_COMMAND_QUEUE        = 1u << 0,
    DECK_MTL4_FEAT_ALLOCATOR_RING       = 1u << 1,
    DECK_MTL4_FEAT_ARGUMENT_TABLE       = 1u << 2,
    DECK_MTL4_FEAT_UNIFIED_BARRIER      = 1u << 3,
    DECK_MTL4_FEAT_UNIFIED_COMPUTE_BLIT = 1u << 4,
    DECK_MTL4_FEAT_SHARED_EVENT_SYNC    = 1u << 5,
    DECK_MTL4_FEAT_COMMIT_FEEDBACK      = 1u << 6,
    DECK_MTL4_FEAT_INDIRECT_DRAW        = 1u << 7,
    DECK_MTL4_FEAT_VISIBILITY_QUERY     = 1u << 8,
    DECK_MTL4_FEAT_MSAA_RESOLVE         = 1u << 9,
    DECK_MTL4_FEAT_SEGMENTED_HANDOFF    = 1u << 10,
    DECK_MTL4_FEAT_SINGLE_PASS_OPT      = 1u << 11,
    DECK_MTL4_FEAT_PARALLEL_RENDER      = 1u << 12,
};

/* Portable GPU stage mask (mapped to Metal 4 MTLStages at runtime) */
enum DeckMTL4StageMask {
    DECK_MTL4_STAGE_NONE     = 0u,
    DECK_MTL4_STAGE_VERTEX   = 1u << 0,
    DECK_MTL4_STAGE_FRAGMENT = 1u << 1,
    DECK_MTL4_STAGE_TILE     = 1u << 2,
    DECK_MTL4_STAGE_OBJECT   = 1u << 3,
    DECK_MTL4_STAGE_MESH     = 1u << 4,
    DECK_MTL4_STAGE_DISPATCH = 1u << 5,
    DECK_MTL4_STAGE_BLIT     = 1u << 6,
    DECK_MTL4_STAGE_ACCEL    = 1u << 7,
    DECK_MTL4_STAGE_ALL      = 0x7fffffffu,
};

/* Portable memory visibility options */
enum DeckMTL4Visibility {
    DECK_MTL4_VIS_NONE           = 0u,
    DECK_MTL4_VIS_DEVICE         = 1u << 0,
    DECK_MTL4_VIS_RESOURCE_ALIAS = 1u << 1,
};

/* Barrier direction / scope */
enum DeckMTL4BarrierKind {
    DECK_MTL4_BARRIER_INTRA_ENCODER  = 0u, /* barrierAfterEncoderStages:beforeEncoderStages: */
    DECK_MTL4_BARRIER_QUEUE_CONSUMER = 1u, /* barrierAfterQueueStages:beforeStages: */
    DECK_MTL4_BARRIER_QUEUE_PRODUCER = 2u, /* barrierAfterStages:beforeQueueStages: */
};

/* Argument table shader stage selector */
enum DeckMTL4ShaderStage {
    DECK_MTL4_SHADER_VERTEX   = 0u,
    DECK_MTL4_SHADER_FRAGMENT = 1u,
    DECK_MTL4_SHADER_COMPUTE  = 2u,
};

/* Batch execution flags */
enum DeckMTL4BatchFlags {
    DECK_MTL4_BATCH_FLAG_NONE           = 0u,
    DECK_MTL4_BATCH_FLAG_AUTO_RESIDENCY = 1u << 0, /* auto-add bound handle resources to internal residency set */
    DECK_MTL4_BATCH_FLAG_MEASURE_GPU    = 1u << 1, /* attach MTL4CommitOptions feedback handler for GPUStart/End */
    DECK_MTL4_BATCH_FLAG_WAIT_COMPLETE  = 1u << 2, /* wait for GPU completion before returning */
    DECK_MTL4_BATCH_FLAG_FORCE_FALLBACK = 1u << 3, /* force fallback path (for testing / fault isolation) */
    DECK_MTL4_BATCH_FLAG_COALESCE_CS    = 1u << 4, /* keep compute encoder open across adjacent compute/blit ops */
    DECK_MTL4_BATCH_FLAG_ROUND_ROBIN    = 1u << 5, /* force strict round-robin across all allocator slots */
    DECK_MTL4_BATCH_FLAG_PREVALIDATED   = 1u << 6, /* stream pre-validated by trusted caller (skip redundant probes) */
    DECK_MTL4_BATCH_FLAG_NO_DEDUP       = 1u << 7, /* disable hot-loop state & argument-table deduplication */
    DECK_MTL4_BATCH_FLAG_NO_PARALLEL    = 1u << 8, /* force single-threaded encoding even for large render passes */
};

/* Fallback reason codes (0 = executed on Metal 4 successfully) */
enum DeckMTL4FallbackReason {
    DECK_MTL4_FB_NONE              = 0u,
    DECK_MTL4_FB_DISABLED          = 1u,
    DECK_MTL4_FB_UNAVAILABLE       = 2u,
    DECK_MTL4_FB_FORCED            = 3u,
    DECK_MTL4_FB_INVALID_ARGS      = 4u,
    DECK_MTL4_FB_UNSUPPORTED_OP    = 5u,
    DECK_MTL4_FB_BIND_OUT_OF_RANGE = 6u,
    DECK_MTL4_FB_SCRATCH_OVERFLOW  = 7u,
    DECK_MTL4_FB_STORE_UNKNOWN     = 8u,
    DECK_MTL4_FB_INVALID_RESOURCE  = 9u,
    DECK_MTL4_FB_ENCODER_FAILED    = 10u,
    DECK_MTL4_FB_ALLOCATOR_TIMEOUT = 11u,
};

/* Flat binary batch opcodes */
enum DeckMTL4Op {
    DECK_MTL4_OP_NOP = 0,

    /* Render pass lifecycle & state */
    DECK_MTL4_OP_BEGIN_RENDER_PASS          = 1,
    DECK_MTL4_OP_END_RENDER_PASS            = 2,
    DECK_MTL4_OP_RENDER_SET_PSO             = 3,
    DECK_MTL4_OP_RENDER_SET_VIEWPORT        = 4,
    DECK_MTL4_OP_RENDER_SET_VIEWPORTS       = 5,
    DECK_MTL4_OP_RENDER_SET_SCISSOR         = 6,
    DECK_MTL4_OP_RENDER_SET_SCISSORS        = 7,
    DECK_MTL4_OP_RENDER_SET_RASTERIZER      = 8,
    DECK_MTL4_OP_RENDER_SET_DSSO            = 9,
    DECK_MTL4_OP_RENDER_SET_BLEND_COLOR     = 10,
    DECK_MTL4_OP_RENDER_SET_VISIBILITY      = 11,
    DECK_MTL4_OP_RENDER_SET_BUFFER          = 12,
    DECK_MTL4_OP_RENDER_SET_BUFFER_OFFSET   = 13,
    DECK_MTL4_OP_RENDER_SET_BYTES           = 14,
    DECK_MTL4_OP_RENDER_SET_TEXTURE         = 15,
    DECK_MTL4_OP_RENDER_SET_SAMPLER         = 16,
    DECK_MTL4_OP_RENDER_DRAW                = 17,
    DECK_MTL4_OP_RENDER_DRAW_INDEXED        = 18,
    DECK_MTL4_OP_RENDER_DRAW_INDIRECT       = 19,
    DECK_MTL4_OP_RENDER_DRAW_INDEXED_IND    = 20,
    DECK_MTL4_OP_RENDER_BARRIER             = 21,
    DECK_MTL4_OP_RENDER_FENCE               = 22,
    DECK_MTL4_OP_RENDER_SET_STORE_ACTION    = 23,

    /* Compute & unified Blit/Copy pass */
    DECK_MTL4_OP_BEGIN_COMPUTE_PASS         = 30,
    DECK_MTL4_OP_END_COMPUTE_PASS           = 31,
    DECK_MTL4_OP_COMPUTE_SET_PSO            = 32,
    DECK_MTL4_OP_COMPUTE_SET_BUFFER         = 33,
    DECK_MTL4_OP_COMPUTE_SET_BUFFER_OFFSET  = 34,
    DECK_MTL4_OP_COMPUTE_SET_BYTES          = 35,
    DECK_MTL4_OP_COMPUTE_SET_TEXTURE        = 36,
    DECK_MTL4_OP_COMPUTE_SET_SAMPLER        = 37,
    DECK_MTL4_OP_COMPUTE_DISPATCH           = 38,
    DECK_MTL4_OP_COMPUTE_DISPATCH_THREADS   = 39,
    DECK_MTL4_OP_COMPUTE_DISPATCH_INDIRECT  = 40,
    DECK_MTL4_OP_COMPUTE_BARRIER            = 41,
    DECK_MTL4_OP_COMPUTE_FENCE              = 42,

    /* Unified copy/blit commands (encoded on MTL4ComputeCommandEncoder) */
    DECK_MTL4_OP_COPY_BUFFER_TO_BUFFER      = 50,
    DECK_MTL4_OP_COPY_BUFFER_TO_TEXTURE     = 51,
    DECK_MTL4_OP_COPY_TEXTURE_TO_BUFFER     = 52,
    DECK_MTL4_OP_COPY_TEXTURE_TO_TEXTURE    = 53,
    DECK_MTL4_OP_FILL_BUFFER                = 54,
    DECK_MTL4_OP_GENERATE_MIPMAPS           = 55,
    DECK_MTL4_OP_OPTIMIZE_TEXTURE           = 56,

    /* Segmented external handoff (Metal 4 -> SharedEvent -> external Metal 3/FX -> Metal 4) */
    DECK_MTL4_OP_SYNC_CALLBACK              = 60,

    /* Native Metal 4 MetalFX temporal upscale (zero command-buffer split) */
    DECK_MTL4_OP_FX_TEMPORAL                = 61,

    /* Explicit fallback sentinel */
    DECK_MTL4_OP_FALLBACK_MARKER            = 99,
};

/* ---- POD ABI structures (shared between PE and Unix via MadeiraCtl) ----- */
typedef struct DeckMTL4Caps {
    uint64_t device_handle;
    uint32_t available;
    uint32_t enabled;
    uint32_t effective_mode;
    uint32_t allocator_pool_size;
    uint32_t max_arg_buffers;
    uint32_t max_arg_textures;
    uint32_t max_arg_samplers;
    uint32_t feature_flags;
    uint32_t scratch_bytes_per_slot;
    uint32_t reserved;
} DeckMTL4Caps;

typedef struct DeckMTL4Stats {
    uint64_t batches_submitted;
    uint64_t batches_fallback;
    uint64_t render_encoders;
    uint64_t compute_encoders;
    uint64_t compute_encoders_coalesced;
    uint64_t draw_calls;
    uint64_t compute_dispatches;
    uint64_t copy_ops;
    uint64_t intra_encoder_barriers;
    uint64_t queue_barriers;
    uint64_t arg_table_binds;
    uint64_t inline_bytes_written;
    uint64_t allocator_resets;
    uint64_t allocator_waits;
    uint64_t residency_auto_adds;
    uint64_t total_cpu_encode_ns;
    uint64_t total_gpu_ns;
    uint64_t last_fallback_reason;
    uint64_t last_unsupported_op;
    uint64_t indirect_draws;
    uint64_t indirect_dispatches;
    uint64_t visibility_queries;
    uint64_t msaa_resolves;
    uint64_t state_dedup_hits;
    uint64_t segmented_handoffs;
} DeckMTL4Stats;

typedef struct DeckMTL4QueueCreateReq {
    uint64_t device_handle;
    uint64_t residency_set_handle;
    uint32_t allocator_count;
    uint32_t scratch_bytes;
    uint64_t out_queue_handle;
} DeckMTL4QueueCreateReq;

typedef struct DeckMTL4ResidencyReq {
    uint64_t queue_handle;
    uint64_t residency_set_handle;
    uint32_t remove;
    uint32_t reserved;
} DeckMTL4ResidencyReq;

typedef struct DeckMTL4BatchReq {
    uint64_t queue_handle;
    uint64_t cmds_ptr;
    uint64_t cmds_bytes;
    uint64_t wait_event_handle;
    uint64_t wait_value;
    uint64_t signal_event_handle;
    uint64_t signal_value;
    uint32_t flags;
    uint32_t out_fallback_reason;
    uint32_t out_unsupported_op;
    uint32_t reserved;
    uint64_t out_completion_serial;
    double   out_gpu_start_s;
    double   out_gpu_end_s;
} DeckMTL4BatchReq;

typedef struct DeckMTL4WaitReq {
    uint64_t queue_handle;
    uint64_t serial;
    uint32_t timeout_ms;
    uint32_t reserved;
} DeckMTL4WaitReq;

typedef struct DeckMTL4StatsReq {
    uint64_t queue_handle;
    uint64_t out_stats_ptr;
    uint64_t out_stats_size;
} DeckMTL4StatsReq;

typedef struct DeckMTL4ConfigReq {
    uint32_t set_mode;      /* 0 = query only, 1 = apply override_mode */
    int32_t  override_mode; /* -1 = env/default, 0 = off, 1 = on, 2 = auto */
    uint32_t out_mode;
    uint32_t reserved;
} DeckMTL4ConfigReq;

/* Asynchronous MTL4CommitFeedback telemetry & 10s fault-ring query (op 63) */
typedef struct DeckMTL4FeedbackQuery {
    uint64_t queue_handle;         /* in: 0 aggregates across all live queues */
    uint64_t lookup_serial;        /* in: optional ext_serial to look up GPU end time */
    uint32_t dump_ring;            /* in: non-zero logs recent 10s submits to stderr */
    uint32_t reserved0;
    uint64_t batches_completed;
    uint64_t batches_gpu_errors;
    uint64_t batches_gpu_timeouts;
    uint64_t batches_gpu_revoked;
    uint64_t batches_gpu_timed;
    uint64_t total_gpu_ns;
    uint64_t last_error_serial;
    int32_t  last_error_code;
    uint32_t faulted;
    uint32_t lookup_found;
    int32_t  lookup_error_code;
    double   lookup_gpu_start_s;
    double   lookup_gpu_end_s;
    uint64_t batches_silent_stalls;
} DeckMTL4FeedbackQuery;

/* WineMetal segment batch descriptor (for MadeiraCtl op 58) */
enum DeckMTL4WmtSegKind {
    DECK_MTL4_WMT_SEG_RENDER      = 0u,
    DECK_MTL4_WMT_SEG_COMPUTE     = 1u,
    DECK_MTL4_WMT_SEG_BLIT        = 2u,
    DECK_MTL4_WMT_SEG_BARRIER     = 3u,
    DECK_MTL4_WMT_SEG_FX_TEMPORAL = 4u,
};
#define DECK_MTL4_SEG_FX_TEMPORAL DECK_MTL4_WMT_SEG_FX_TEMPORAL

/* Native MTL4FXTemporalScaler embedded segment payload (exact 120B ABI shared with D3D12) */
typedef struct DeckMTL4FXTemporalSeg {
    uint64_t color_tex, depth_tex, motion_tex, output_tex, mask_tex, exposure_tex;
    uint32_t color_format, depth_format, motion_format, output_format, mask_format;
    uint32_t input_width, input_height, output_width, output_height;
    uint32_t input_content_width, input_content_height, flags;
    /* flags: bit0=reset, bit1=depth_reversed, bit2=auto_exposure, bit3=output_motion, bit4=jittered */
    float jitter_x, jitter_y, motion_scale_x, motion_scale_y, pre_exposure, reserved_f;
} DeckMTL4FXTemporalSeg;
_Static_assert(sizeof(DeckMTL4FXTemporalSeg) == 120u, "DeckMTL4FXTemporalSeg ABI size mismatch");

enum DeckMTL4FXTemporalFlags {
    DECK_MTL4_FX_FLAG_RESET          = 1u << 0,
    DECK_MTL4_FX_FLAG_DEPTH_REVERSED = 1u << 1,
    DECK_MTL4_FX_FLAG_AUTO_EXPOSURE  = 1u << 2,
    DECK_MTL4_FX_FLAG_OUTPUT_MOTION  = 1u << 3,
    DECK_MTL4_FX_FLAG_JITTERED       = 1u << 4,
};

typedef struct DeckMTL4WmtSegment {
    uint32_t kind;            /* DeckMTL4WmtSegKind */
    uint32_t flags;           /* bit0: barrier before segment, bit1: concurrent compute */
    uint64_t render_pass_ptr; /* const struct WMTRenderPassInfo * (for RENDER) */
    uint64_t cmd_head_ptr;    /* const struct wmtcmd_base * */
} DeckMTL4WmtSegment;

typedef struct DeckMTL4WmtBatchReq {
    uint64_t queue_handle;
    uint64_t segments_ptr;
    uint32_t segment_count;
    uint32_t flags;
    uint64_t wait_event_handle;
    uint64_t wait_value;
    uint64_t signal_event_handle;
    uint64_t signal_value;
    uint32_t out_fallback_reason;
    uint32_t out_unsupported_op;
    uint64_t out_completion_serial;
    double   out_gpu_start_s;
    double   out_gpu_end_s;
} DeckMTL4WmtBatchReq;

/* Two-phase prepare/commit request (MadeiraCtl op 62) */
typedef struct DeckMTL4CommitPreparedReq {
    uint64_t queue_handle;
    uint32_t prepared_token;
    uint32_t flags;               /* bit0: cancel & release CB without committing */
    uint64_t wait_event_handle;
    uint64_t wait_value;
    uint64_t signal_event_handle;
    uint64_t signal_value;
} DeckMTL4CommitPreparedReq;
_Static_assert(sizeof(DeckMTL4CommitPreparedReq) == 48u, "DeckMTL4CommitPreparedReq ABI size mismatch");

/* Native MTL4FX capability probe request (MadeiraCtl op 60) */
typedef struct DeckMTL4FXQueryReq {
    uint64_t device_handle;
    uint32_t action;              /* 0 = query capabilities */
    uint32_t out_available;       /* 1 if Metal 4 FX protocol available in runtime */
    uint32_t out_temporal;        /* 1 if MTL4FXTemporalScaler supported on device */
    uint32_t out_spatial;         /* 1 if MTL4FXSpatialScaler supported on device */
    uint32_t out_compiler;        /* 1 if device responds to newCompilerWithDescriptor:error: */
    uint32_t reserved;
} DeckMTL4FXQueryReq;

/* ---- Binary command stream structures (all 8-byte aligned) -------------- */
typedef struct DeckMTL4CmdHeader {
    uint16_t op;
    uint16_t flags;
    uint32_t size; /* total size in bytes, multiple of 8 */
} DeckMTL4CmdHeader;

typedef struct DeckMTL4ColorAttach {
    uint64_t texture;
    uint64_t resolve_texture;
    uint32_t load_action;
    uint32_t store_action;
    uint16_t level;
    uint16_t slice;
    uint32_t depth_plane;
    uint16_t resolve_level;
    uint16_t resolve_slice;
    uint32_t resolve_depth_plane;
    double   clear_r, clear_g, clear_b, clear_a;
} DeckMTL4ColorAttach;

typedef struct DeckMTL4DepthAttach {
    uint64_t texture;
    uint64_t resolve_texture;
    uint32_t load_action;
    uint32_t store_action;
    uint16_t level;
    uint16_t slice;
    uint32_t depth_plane;
    uint16_t resolve_level;
    uint16_t resolve_slice;
    uint32_t resolve_depth_plane;
    uint32_t resolve_filter; /* MTLMultisampleDepthResolveFilter */
    uint32_t reserved;
    double   clear_depth;
} DeckMTL4DepthAttach;

typedef struct DeckMTL4StencilAttach {
    uint64_t texture;
    uint64_t resolve_texture;
    uint32_t load_action;
    uint32_t store_action;
    uint16_t level;
    uint16_t slice;
    uint32_t depth_plane;
    uint16_t resolve_level;
    uint16_t resolve_slice;
    uint32_t resolve_depth_plane;
    uint32_t resolve_filter; /* MTLMultisampleStencilResolveFilter */
    uint32_t clear_stencil;
} DeckMTL4StencilAttach;

typedef struct DeckMTL4CmdBeginRenderPass {
    DeckMTL4CmdHeader hdr;
    DeckMTL4ColorAttach colors[8];
    DeckMTL4DepthAttach depth;
    DeckMTL4StencilAttach stencil;
    uint32_t render_target_width;
    uint32_t render_target_height;
    uint32_t render_target_array_length;
    uint32_t default_raster_sample_count;
    uint64_t visibility_buffer;
    uint32_t wait_queue_stages;   /* non-zero => barrierAfterQueueStages on open */
    uint32_t wait_before_stages;
    uint32_t wait_visibility;
    uint32_t visibility_result_type; /* 0 = Reset, 1 = Accumulate */
} DeckMTL4CmdBeginRenderPass;

typedef struct DeckMTL4CmdSetStoreAction {
    DeckMTL4CmdHeader hdr;
    uint32_t attachment;   /* 0..7 = color[i], 8 = depth, 9 = stencil */
    uint32_t store_action; /* MTLStoreAction (cannot be Unknown) */
} DeckMTL4CmdSetStoreAction;

typedef int (*DeckMTL4SyncCallbackFn)(void *user_ctx,
                                      void *sync_event_obj,
                                      uint64_t wait_value,
                                      uint64_t signal_value);

typedef struct DeckMTL4CmdSyncCallback {
    DeckMTL4CmdHeader hdr;
    uint64_t fn_ptr;
    uint64_t ctx_ptr;
    uint32_t flags;
    uint32_t reserved;
} DeckMTL4CmdSyncCallback;

typedef struct DeckMTL4CmdFXTemporal {
    DeckMTL4CmdHeader hdr;
    DeckMTL4FXTemporalSeg seg;
} DeckMTL4CmdFXTemporal;
_Static_assert(sizeof(DeckMTL4CmdFXTemporal) == 128u, "DeckMTL4CmdFXTemporal ABI size mismatch");

typedef struct DeckMTL4CmdEndPass {
    DeckMTL4CmdHeader hdr;
    uint32_t prod_after_stages;        /* non-zero => barrierAfterStages:beforeQueueStages: */
    uint32_t prod_before_queue_stages;
    uint32_t prod_visibility;
    uint32_t reserved;
} DeckMTL4CmdEndPass;

typedef struct DeckMTL4CmdSetPSO {
    DeckMTL4CmdHeader hdr;
    uint64_t pso;
    uint32_t tg_width;
    uint32_t tg_height;
    uint32_t tg_depth;
    uint32_t reserved;
} DeckMTL4CmdSetPSO;

typedef struct DeckMTL4CmdViewport {
    DeckMTL4CmdHeader hdr;
    double origin_x, origin_y, width, height, znear, zfar;
} DeckMTL4CmdViewport;

typedef struct DeckMTL4CmdViewports {
    DeckMTL4CmdHeader hdr;
    uint32_t count;
    uint32_t reserved;
    /* followed by count * (6 doubles) */
} DeckMTL4CmdViewports;

typedef struct DeckMTL4CmdScissor {
    DeckMTL4CmdHeader hdr;
    uint64_t x, y, width, height;
} DeckMTL4CmdScissor;

typedef struct DeckMTL4CmdScissors {
    DeckMTL4CmdHeader hdr;
    uint32_t count;
    uint32_t reserved;
    /* followed by count * (4 uint64_t) */
} DeckMTL4CmdScissors;

typedef struct DeckMTL4CmdRasterizer {
    DeckMTL4CmdHeader hdr;
    uint32_t fill_mode;
    uint32_t cull_mode;
    uint32_t depth_clip_mode;
    uint32_t winding;
    float    depth_bias;
    float    slope_scale;
    float    depth_bias_clamp;
    uint32_t reserved;
} DeckMTL4CmdRasterizer;

typedef struct DeckMTL4CmdDSSO {
    DeckMTL4CmdHeader hdr;
    uint64_t dsso;
    uint32_t stencil_ref;
    uint32_t set_stencil_ref;
} DeckMTL4CmdDSSO;

typedef struct DeckMTL4CmdBlendColor {
    DeckMTL4CmdHeader hdr;
    float    r, g, b, a;
    uint32_t stencil_ref;
    uint32_t set_stencil_ref;
} DeckMTL4CmdBlendColor;

typedef struct DeckMTL4CmdVisibility {
    DeckMTL4CmdHeader hdr;
    uint64_t offset;
    uint32_t mode;
    uint32_t reserved;
} DeckMTL4CmdVisibility;

typedef struct DeckMTL4CmdSetBuffer {
    DeckMTL4CmdHeader hdr;
    uint32_t stage;         /* DeckMTL4ShaderStage */
    uint32_t index;         /* 0..30 */
    uint64_t buffer_handle; /* optional id<MTLBuffer> handle */
    uint64_t gpu_address;   /* optional raw GPU address (used if buffer_handle == 0) */
    uint64_t offset;
} DeckMTL4CmdSetBuffer;

typedef struct DeckMTL4CmdSetBufferOffset {
    DeckMTL4CmdHeader hdr;
    uint32_t stage;
    uint32_t index;
    uint64_t offset;
} DeckMTL4CmdSetBufferOffset;

typedef struct DeckMTL4CmdSetBytes {
    DeckMTL4CmdHeader hdr;
    uint32_t stage;
    uint32_t index;
    uint32_t length;
    uint32_t reserved;
    /* followed by `length` bytes, padded to 8-byte alignment */
} DeckMTL4CmdSetBytes;

typedef struct DeckMTL4CmdSetTexture {
    DeckMTL4CmdHeader hdr;
    uint32_t stage;
    uint32_t index;
    uint64_t texture_handle;
    uint64_t resource_id; /* optional raw MTLResourceID._impl if texture_handle == 0 */
} DeckMTL4CmdSetTexture;

typedef struct DeckMTL4CmdSetSampler {
    DeckMTL4CmdHeader hdr;
    uint32_t stage;
    uint32_t index;
    uint64_t sampler_handle;
    uint64_t resource_id; /* optional raw MTLResourceID._impl if sampler_handle == 0 */
} DeckMTL4CmdSetSampler;

typedef struct DeckMTL4CmdDraw {
    DeckMTL4CmdHeader hdr;
    uint32_t primitive_type;
    uint32_t instance_count;
    uint64_t vertex_start;
    uint64_t vertex_count;
    uint32_t base_instance;
    uint32_t reserved;
} DeckMTL4CmdDraw;

typedef struct DeckMTL4CmdDrawIndexed {
    DeckMTL4CmdHeader hdr;
    uint32_t primitive_type;
    uint32_t index_type;
    uint64_t index_count;
    uint64_t index_buffer_handle;
    uint64_t index_gpu_address;
    uint64_t index_buffer_offset;
    uint64_t index_buffer_length;
    uint32_t instance_count;
    int32_t  base_vertex;
    uint32_t base_instance;
    uint32_t reserved;
} DeckMTL4CmdDrawIndexed;

typedef struct DeckMTL4CmdDrawIndirect {
    DeckMTL4CmdHeader hdr;
    uint32_t primitive_type;
    uint32_t reserved;
    uint64_t indirect_buffer_handle;
    uint64_t indirect_gpu_address;
    uint64_t indirect_offset;
} DeckMTL4CmdDrawIndirect;

typedef struct DeckMTL4CmdDrawIndexedIndirect {
    DeckMTL4CmdHeader hdr;
    uint32_t primitive_type;
    uint32_t index_type;
    uint64_t index_buffer_handle;
    uint64_t index_gpu_address;
    uint64_t index_buffer_offset;
    uint64_t index_buffer_length;
    uint64_t indirect_buffer_handle;
    uint64_t indirect_gpu_address;
    uint64_t indirect_offset;
} DeckMTL4CmdDrawIndexedIndirect;

typedef struct DeckMTL4CmdBarrier {
    DeckMTL4CmdHeader hdr;
    uint32_t kind;          /* DeckMTL4BarrierKind */
    uint32_t after_stages;  /* DeckMTL4StageMask */
    uint32_t before_stages; /* DeckMTL4StageMask */
    uint32_t visibility;    /* DeckMTL4Visibility */
} DeckMTL4CmdBarrier;

typedef struct DeckMTL4CmdFence {
    DeckMTL4CmdHeader hdr;
    uint64_t fence_handle;
    uint32_t is_update;
    uint32_t stages; /* DeckMTL4StageMask */
} DeckMTL4CmdFence;

typedef struct DeckMTL4CmdBeginComputePass {
    DeckMTL4CmdHeader hdr;
    uint32_t wait_queue_stages;
    uint32_t wait_before_stages;
    uint32_t wait_visibility;
    uint32_t coalesce; /* 1 = reuse currently open compute encoder if any */
} DeckMTL4CmdBeginComputePass;

typedef struct DeckMTL4CmdDispatch {
    DeckMTL4CmdHeader hdr;
    uint32_t gx, gy, gz;
    uint32_t tgx, tgy, tgz; /* if tgx==0, use last COMPUTE_SET_PSO threadgroup size */
} DeckMTL4CmdDispatch;

typedef struct DeckMTL4CmdDispatchIndirect {
    DeckMTL4CmdHeader hdr;
    uint64_t indirect_buffer_handle;
    uint64_t indirect_gpu_address;
    uint64_t indirect_offset;
    uint32_t tgx, tgy, tgz;
    uint32_t reserved;
} DeckMTL4CmdDispatchIndirect;

typedef struct DeckMTL4CmdCopyB2B {
    DeckMTL4CmdHeader hdr;
    uint64_t src_buffer;
    uint64_t src_offset;
    uint64_t dst_buffer;
    uint64_t dst_offset;
    uint64_t size;
} DeckMTL4CmdCopyB2B;

typedef struct DeckMTL4CmdCopyB2T {
    DeckMTL4CmdHeader hdr;
    uint64_t src_buffer;
    uint64_t src_offset;
    uint32_t bytes_per_row;
    uint32_t bytes_per_image;
    uint64_t size_w, size_h, size_d;
    uint64_t dst_texture;
    uint32_t dst_slice;
    uint32_t dst_level;
    uint64_t dst_x, dst_y, dst_z;
    uint32_t options;
    uint32_t reserved;
} DeckMTL4CmdCopyB2T;

typedef struct DeckMTL4CmdCopyT2B {
    DeckMTL4CmdHeader hdr;
    uint64_t src_texture;
    uint32_t src_slice;
    uint32_t src_level;
    uint64_t src_x, src_y, src_z;
    uint64_t size_w, size_h, size_d;
    uint64_t dst_buffer;
    uint64_t dst_offset;
    uint32_t bytes_per_row;
    uint32_t bytes_per_image;
    uint32_t options;
    uint32_t reserved;
} DeckMTL4CmdCopyT2B;

typedef struct DeckMTL4CmdCopyT2T {
    DeckMTL4CmdHeader hdr;
    uint64_t src_texture;
    uint32_t src_slice;
    uint32_t src_level;
    uint64_t src_x, src_y, src_z;
    uint64_t size_w, size_h, size_d;
    uint64_t dst_texture;
    uint32_t dst_slice;
    uint32_t dst_level;
    uint64_t dst_x, dst_y, dst_z;
} DeckMTL4CmdCopyT2T;

typedef struct DeckMTL4CmdFillBuffer {
    DeckMTL4CmdHeader hdr;
    uint64_t buffer;
    uint64_t offset;
    uint64_t length;
    uint32_t value;
    uint32_t reserved;
} DeckMTL4CmdFillBuffer;

typedef struct DeckMTL4CmdGenMipmaps {
    DeckMTL4CmdHeader hdr;
    uint64_t texture;
} DeckMTL4CmdGenMipmaps;

typedef struct DeckMTL4CmdOptimizeTex {
    DeckMTL4CmdHeader hdr;
    uint64_t texture;
    uint32_t slice;
    uint32_t level;
    uint32_t for_cpu;
    uint32_t has_subresource;
} DeckMTL4CmdOptimizeTex;

typedef struct DeckMTL4CmdFallbackMarker {
    DeckMTL4CmdHeader hdr;
    uint32_t reason;
    uint32_t original_op;
} DeckMTL4CmdFallbackMarker;

/* ABI layout assertions shared with madeira_d3d12.c */
_Static_assert(sizeof(DeckMTL4Caps) == 48, "DeckMTL4Caps ABI size");
_Static_assert(sizeof(DeckMTL4QueueCreateReq) == 32, "DeckMTL4QueueCreateReq ABI size");
_Static_assert(sizeof(DeckMTL4ResidencyReq) == 24, "DeckMTL4ResidencyReq ABI size");
_Static_assert(sizeof(DeckMTL4BatchReq) == 96, "DeckMTL4BatchReq ABI size");
_Static_assert(sizeof(DeckMTL4WaitReq) == 24, "DeckMTL4WaitReq ABI size");
_Static_assert(sizeof(DeckMTL4StatsReq) == 24, "DeckMTL4StatsReq ABI size");
_Static_assert(sizeof(DeckMTL4ConfigReq) == 16, "DeckMTL4ConfigReq ABI size");
_Static_assert(sizeof(DeckMTL4FeedbackQuery) == 120, "DeckMTL4FeedbackQuery ABI size");
_Static_assert(sizeof(DeckMTL4WmtSegment) == 24, "DeckMTL4WmtSegment ABI size");
_Static_assert(sizeof(DeckMTL4WmtBatchReq) == 88, "DeckMTL4WmtBatchReq ABI size");

/* ---- Internal Queue & Allocator Ring ------------------------------------ */
#if defined(__IPHONE_26_0) || defined(__MAC_26_0)
typedef void (*DeckMTL4ArgSetAddrIMP)(id, SEL, MTLGPUAddress, NSUInteger);
typedef void (*DeckMTL4ArgSetResIMP)(id, SEL, MTLResourceID, NSUInteger);
typedef void (*DeckMTL4RencSetObjIMP)(id, SEL, id);
typedef void (*DeckMTL4RencDraw1IMP)(id, SEL, MTLPrimitiveType, NSUInteger, NSUInteger);
typedef void (*DeckMTL4RencDrawIMP)(id, SEL, MTLPrimitiveType, NSUInteger, NSUInteger, NSUInteger, NSUInteger);
typedef void (*DeckMTL4RencDrawIdxIMP)(id, SEL, MTLPrimitiveType, NSUInteger, MTLIndexType, MTLGPUAddress, NSUInteger, NSUInteger, NSInteger, NSUInteger);
typedef void (*DeckMTL4RencDrawIndIMP)(id, SEL, MTLPrimitiveType, MTLGPUAddress);
typedef void (*DeckMTL4RencDrawIdxIndIMP)(id, SEL, MTLPrimitiveType, MTLIndexType, MTLGPUAddress, NSUInteger, MTLGPUAddress);
typedef void (*DeckMTL4RencVpIMP)(id, SEL, MTLViewport);
typedef void (*DeckMTL4RencScIMP)(id, SEL, MTLScissorRect);
typedef void (*DeckMTL4RencStRefIMP)(id, SEL, uint32_t);
typedef void (*DeckMTL4RencVisIMP)(id, SEL, MTLVisibilityResultMode, NSUInteger);
typedef void (*DeckMTL4RencFillIMP)(id, SEL, MTLTriangleFillMode);
typedef void (*DeckMTL4RencCullIMP)(id, SEL, MTLCullMode);
typedef void (*DeckMTL4RencDClipIMP)(id, SEL, MTLDepthClipMode);
typedef void (*DeckMTL4RencDBiasIMP)(id, SEL, float, float, float);
typedef void (*DeckMTL4RencWindIMP)(id, SEL, MTLWinding);
typedef void (*DeckMTL4RencBlendIMP)(id, SEL, float, float, float, float);
typedef void (*DeckMTL4CencSetPsoIMP)(id, SEL, id);
typedef void (*DeckMTL4CencDispIMP)(id, SEL, MTLSize, MTLSize);
typedef void (*DeckMTL4CencDispIndIMP)(id, SEL, MTLGPUAddress, MTLSize);

typedef struct DeckMTL4IMPCache {
    Class arg_cls;
    SEL sel_arg_addr, sel_arg_tex, sel_arg_smp;
    DeckMTL4ArgSetAddrIMP fn_arg_addr;
    DeckMTL4ArgSetResIMP  fn_arg_tex;
    DeckMTL4ArgSetResIMP  fn_arg_smp;

    Class renc_cls;
    SEL sel_renc_pso, sel_renc_dr1, sel_renc_drw, sel_renc_idx;
    SEL sel_renc_drw_ind, sel_renc_idx_ind;
    SEL sel_renc_vp, sel_renc_sc, sel_renc_dsso, sel_renc_stref, sel_renc_vis;
    SEL sel_renc_fill, sel_renc_cull, sel_renc_dclip, sel_renc_dbias, sel_renc_wind, sel_renc_blend;
    DeckMTL4RencSetObjIMP     fn_renc_pso;
    DeckMTL4RencDraw1IMP      fn_renc_dr1;
    DeckMTL4RencDrawIMP       fn_renc_drw;
    DeckMTL4RencDrawIdxIMP    fn_renc_idx;
    DeckMTL4RencDrawIndIMP    fn_renc_drw_ind;
    DeckMTL4RencDrawIdxIndIMP fn_renc_idx_ind;
    DeckMTL4RencVpIMP         fn_renc_vp;
    DeckMTL4RencScIMP         fn_renc_sc;
    DeckMTL4RencSetObjIMP     fn_renc_dsso;
    DeckMTL4RencStRefIMP      fn_renc_stref;
    DeckMTL4RencVisIMP        fn_renc_vis;
    DeckMTL4RencFillIMP       fn_renc_fill;
    DeckMTL4RencCullIMP       fn_renc_cull;
    DeckMTL4RencDClipIMP      fn_renc_dclip;
    DeckMTL4RencDBiasIMP      fn_renc_dbias;
    DeckMTL4RencWindIMP       fn_renc_wind;
    DeckMTL4RencBlendIMP      fn_renc_blend;

    Class cenc_cls;
    SEL sel_cenc_pso, sel_cenc_dsp, sel_cenc_dsp_ind;
    DeckMTL4CencSetPsoIMP  fn_cenc_pso;
    DeckMTL4CencDispIMP    fn_cenc_dsp;
    DeckMTL4CencDispIndIMP fn_cenc_dsp_ind;
} DeckMTL4IMPCache;
#endif

/* Generation-stamped per-batch handle -> GPU address / resourceID cache */
typedef struct DeckMTL4HCacheEntry {
    uint64_t handle;
    uint64_t value;   /* gpuAddress for buffer, gpuResourceID._impl for tex/smp */
    uint64_t length;  /* buffer length (0 if not yet queried) */
    uint32_t gen;
    uint32_t pad;
} DeckMTL4HCacheEntry;

/* Reusable batch-builder buffer pool slot */
typedef struct DeckMTL4BBPoolSlot {
    uint8_t *buf;
    size_t   cap;
    uint8_t  in_use;
    uint8_t  pad[7];
} DeckMTL4BBPoolSlot;

/* Deferred-commit prepared command buffer entry */
typedef struct DeckMTL4PreparedEntry {
    uint32_t gen;                /* non-zero when occupied */
    uint32_t slot_idx;           /* index in q->slots[] exclusively owned by this entry */
    uint32_t auto_res_dirty;
    uint32_t pad;
    uint64_t loc_draws;
    uint64_t loc_ind_draws;
    uint64_t loc_disps;
    uint64_t loc_ind_disps;
    uint64_t loc_copies;
    uint64_t loc_binds;
    uint64_t loc_inline;
    uint64_t loc_vis;
    uint64_t loc_resolves;
    uint64_t loc_dedup;
    uint64_t loc_render_enc;
    uint64_t loc_compute_enc;
    uint64_t loc_cs_coalesced;
    uint64_t loc_intra_barriers;
    uint64_t loc_queue_barriers;
    uint64_t cpu_encode_ns;
} DeckMTL4PreparedEntry;

#define DECK_MTL4_FX_CACHE_SLOTS 4u

typedef struct DeckMTL4FXCacheKey {
    uint32_t color_format, depth_format, motion_format, output_format, mask_format;
    uint32_t input_width, input_height, output_width, output_height;
    uint32_t flags_static; /* auto_exposure | output_motion | jittered | (has_mask<<8) | (dyn_content<<9) */
} DeckMTL4FXCacheKey;

typedef struct DeckMTL4FXCacheEntry {
    void               *scaler; /* id<MTL4FXTemporalScaler> */
    uint64_t            last_used;
    DeckMTL4FXCacheKey  key;
} DeckMTL4FXCacheEntry;

typedef struct DeckMTL4Slot {
    void     *allocator;       /* id<MTL4CommandAllocator> */
    void     *cmdbuf;          /* id<MTL4CommandBuffer> */
    void     *vs_arg_table;    /* id<MTL4ArgumentTable> */
    void     *fs_arg_table;    /* id<MTL4ArgumentTable> */
    void     *cs_arg_table;    /* id<MTL4ArgumentTable> */
    void     *rp_desc;         /* MTL4RenderPassDescriptor * */
    void     *scratch_buf;     /* id<MTLBuffer> (Shared) */
    uint8_t  *scratch_cpu;
    uint64_t  scratch_gpu;
    uint32_t  scratch_cap;
    uint32_t  scratch_used;
    uint64_t  in_flight_serial;
    uint64_t  reuse_count;
    uint8_t   rp_dirty_colors;
    uint8_t   rp_dirty_depth;
    uint8_t   rp_dirty_stencil;
    uint8_t   rp_dirty_vis;
    uint8_t   rp_dirty_dims;
    uint8_t   rp_pad[3];
    uint64_t  buf_base[3][DECK_MTL4_MAX_ARG_BUFFERS];
    uint64_t  buf_addr[3][DECK_MTL4_MAX_ARG_BUFFERS];
    uint64_t  tex_id[3][DECK_MTL4_MAX_ARG_TEXTURES];
    uint64_t  smp_id[3][DECK_MTL4_MAX_ARG_SAMPLERS];
    uint32_t  hcache_gen;
    uint32_t  hcache_pad;
    DeckMTL4HCacheEntry hcache[DECK_MTL4_HCACHE_SLOTS];
} DeckMTL4Slot;

#define DECK_MTL4_FB_RING_SIZE 256u
#define DECK_MTL4_FB_RING_MASK (DECK_MTL4_FB_RING_SIZE - 1u)

typedef struct DeckMTL4SubmitTrace {
    uint64_t ts_ns;
    uint64_t ext_serial;
    uint64_t internal_serial;
    uint64_t wait_value;
    uint64_t completed_at_submit;
    uint32_t seg_count;
    uint32_t done;
    int32_t  error_code;
    uint32_t pad;
    double   gpu_start_s;
    double   gpu_end_s;
} DeckMTL4SubmitTrace;

/* Heap-allocated & atomically refcounted so async MTL4CommitFeedback blocks
 * can never touch freed DeckMTL4Queue memory even if a GPU wait times out. */
typedef struct DeckMTL4FeedbackState {
    _Atomic uint32_t refcount;
    _Atomic uint32_t faulted;
    _Atomic uint32_t fault_logged;
    _Atomic uint32_t stall_logged;
    _Atomic int32_t  last_error_code;
    _Atomic uint64_t last_error_serial;
    _Atomic uint64_t batches_completed;
    _Atomic uint64_t batches_gpu_errors;
    _Atomic uint64_t batches_gpu_timeouts;
    _Atomic uint64_t batches_gpu_revoked;
    _Atomic uint64_t batches_gpu_timed;
    _Atomic uint64_t batches_silent_stalls;
    _Atomic uint64_t total_gpu_ns;
    os_unfair_lock   ring_lock;
    uint32_t         ring_head;
    uint32_t         ring_count;
    DeckMTL4SubmitTrace ring[DECK_MTL4_FB_RING_SIZE];
} DeckMTL4FeedbackState;

static inline DeckMTL4FeedbackState *deck_mtl4_fb_create(void) {
    DeckMTL4FeedbackState *fb = (DeckMTL4FeedbackState *)calloc(1, sizeof(*fb));
    if (!fb) return NULL;
    atomic_init(&fb->refcount, 1u);
    fb->ring_lock = OS_UNFAIR_LOCK_INIT;
    return fb;
}

static inline void deck_mtl4_fb_retain(DeckMTL4FeedbackState *fb) {
    if (fb) atomic_fetch_add_explicit(&fb->refcount, 1u, memory_order_relaxed);
}

static inline void deck_mtl4_fb_release(DeckMTL4FeedbackState *fb) {
    if (fb && atomic_fetch_sub_explicit(&fb->refcount, 1u, memory_order_acq_rel) == 1u)
        free(fb);
}

typedef struct DeckMTL4Queue {
    uint32_t        magic;
    pthread_mutex_t lock;
    pthread_mutex_t imp_lock;
    pthread_mutex_t bb_lock;
    void           *device;          /* id<MTLDevice> */
    void           *queue;           /* id<MTL4CommandQueue> */
    void           *internal_event;  /* id<MTLSharedEvent> */
    void           *internal_rset;   /* id<MTLResidencySet> */
    DeckMTL4FeedbackState *fb;
    void           *fx_compiler;     /* id<MTL4Compiler> (lazy, for MTL4FXTemporalScaler) */
    DeckMTL4FXCacheEntry fx_cache[DECK_MTL4_FX_CACHE_SLOTS];
    uint64_t        fx_lru_clock;
    void           *ext_rsets[DECK_MTL4_MAX_EXT_RESSETS];
    uint32_t        ext_rset_count;
    uint64_t        auto_res_keys[DECK_MTL4_AUTO_RES_SLOTS];
    uint32_t        auto_res_count;
    uint32_t        slot_count;
    uint32_t        next_slot;
    uint32_t        next_prep_gen;
    uint64_t        next_serial;
    DeckMTL4BBPoolSlot    bb_pool[DECK_MTL4_BB_POOL_SIZE];
    DeckMTL4PreparedEntry prepared[DECK_MTL4_MAX_PREPARED];
#if defined(__IPHONE_26_0) || defined(__MAC_26_0)
    DeckMTL4IMPCache imp;
    _Atomic uintptr_t renc_cls_cached;
    _Atomic uintptr_t cenc_cls_cached;
#endif
    DeckMTL4Slot    slots[DECK_MTL4_ALLOCATOR_SLOTS];
    DeckMTL4Stats   stats;
} DeckMTL4Queue;

#define DECK_MTL4_QUEUE_MAGIC 0x444D5434u /* "DMT4" */

/* ---- Monotonic clock helper --------------------------------------------- */
static inline uint64_t deck_mtl4_now_ns(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (__builtin_expect(tb.denom == 0, 0))
        mach_timebase_info(&tb);
    uint64_t t = mach_absolute_time();
    if (tb.numer == tb.denom) return t;
    return (uint64_t)(((__uint128_t)t * tb.numer) / tb.denom);
}

/* ---- Mode & Capability Detection ---------------------------------------- */
static _Atomic int g_deck_mtl4_override_mode = -1; /* -1 = use env/cfg */

static inline void deck_mtl4_set_override_mode(int mode) {
    if (mode < -1 || mode > DECK_MTL4_MODE_AUTO) mode = -1;
    atomic_store_explicit(&g_deck_mtl4_override_mode, mode, memory_order_release);
}

static _Atomic int g_deck_mtl4_serial_dispatch = -1; /* -1 = read env */

static inline void deck_mtl4_set_serial_dispatch(int mode) {
    if (mode < -1) mode = -1;
    else if (mode > 1) mode = 1;
    atomic_store_explicit(&g_deck_mtl4_serial_dispatch, mode, memory_order_release);
}

static inline int deck_mtl4_serial_dispatch(void) {
    int v = atomic_load_explicit(&g_deck_mtl4_serial_dispatch, memory_order_relaxed);
    if (__builtin_expect(v < 0, 0)) {
        const char *env = getenv("DECK_MTL4_SERIAL_DISPATCH");
        v = (env && env[0] && strcmp(env, "0") != 0 && strcasecmp(env, "off") != 0 && strcasecmp(env, "false") != 0) ? 1 : 0;
        atomic_store_explicit(&g_deck_mtl4_serial_dispatch, v, memory_order_relaxed);
    }
    return v;
}

static inline uint32_t deck_mtl4_hcache_hash(uint64_t handle) {
    return (uint32_t)(((handle >> 4) ^ (handle >> 17)) * 2654435761u) & DECK_MTL4_HCACHE_MASK;
}

static inline void deck_mtl4_hcache_reset(DeckMTL4Slot *slot) {
    uint32_t g = ++slot->hcache_gen;
    if (__builtin_expect(g == 0u, 0)) {
        memset(slot->hcache, 0, sizeof(slot->hcache));
        slot->hcache_gen = 1u;
    }
}

static inline uint64_t deck_mtl4_hcache_buf_addr(DeckMTL4Slot *slot, uint64_t handle) {
    uint32_t gen = slot->hcache_gen;
    uint32_t idx = deck_mtl4_hcache_hash(handle);
    DeckMTL4HCacheEntry *e0 = &slot->hcache[idx];
    if (__builtin_expect(e0->gen == gen && e0->handle == handle, 1))
        return e0->value;
    DeckMTL4HCacheEntry *e1 = &slot->hcache[(idx + 1u) & DECK_MTL4_HCACHE_MASK];
    if (e1->gen == gen && e1->handle == handle)
        return e1->value;
    DECK_MTL4_UNRETAINED id<MTLBuffer> buf = DECK_MTL4_HANDLE_OBJ(handle);
    uint64_t addr = (uint64_t)[buf gpuAddress];
    DeckMTL4HCacheEntry *dst = (e0->gen != gen) ? e0 : ((e1->gen != gen) ? e1 : e0);
    dst->handle = handle;
    dst->value = addr;
    dst->length = 0;
    dst->gen = gen;
    return addr;
}

static inline uint64_t deck_mtl4_hcache_buf_addr_len(DeckMTL4Slot *slot, uint64_t handle, uint64_t *out_len) {
    uint32_t gen = slot->hcache_gen;
    uint32_t idx = deck_mtl4_hcache_hash(handle);
    DeckMTL4HCacheEntry *e0 = &slot->hcache[idx];
    DeckMTL4HCacheEntry *hit = NULL;
    if (__builtin_expect(e0->gen == gen && e0->handle == handle, 1)) {
        hit = e0;
    } else {
        DeckMTL4HCacheEntry *e1 = &slot->hcache[(idx + 1u) & DECK_MTL4_HCACHE_MASK];
        if (e1->gen == gen && e1->handle == handle) hit = e1;
    }
    if (hit) {
        if (__builtin_expect(hit->length == 0, 0)) {
            DECK_MTL4_UNRETAINED id<MTLBuffer> buf = DECK_MTL4_HANDLE_OBJ(handle);
            hit->length = (uint64_t)[buf length];
        }
        if (out_len) *out_len = hit->length;
        return hit->value;
    }
    DECK_MTL4_UNRETAINED id<MTLBuffer> buf = DECK_MTL4_HANDLE_OBJ(handle);
    uint64_t addr = (uint64_t)[buf gpuAddress];
    uint64_t len = (uint64_t)[buf length];
    DeckMTL4HCacheEntry *e1 = &slot->hcache[(idx + 1u) & DECK_MTL4_HCACHE_MASK];
    DeckMTL4HCacheEntry *dst = (e0->gen != gen) ? e0 : ((e1->gen != gen) ? e1 : e0);
    dst->handle = handle;
    dst->value = addr;
    dst->length = len;
    dst->gen = gen;
    if (out_len) *out_len = len;
    return addr;
}

static inline uint64_t deck_mtl4_hcache_tex_rid(DeckMTL4Slot *slot, uint64_t handle) {
    uint32_t gen = slot->hcache_gen;
    uint32_t idx = deck_mtl4_hcache_hash(handle);
    DeckMTL4HCacheEntry *e0 = &slot->hcache[idx];
    if (__builtin_expect(e0->gen == gen && e0->handle == handle, 1))
        return e0->value;
    DeckMTL4HCacheEntry *e1 = &slot->hcache[(idx + 1u) & DECK_MTL4_HCACHE_MASK];
    if (e1->gen == gen && e1->handle == handle)
        return e1->value;
    DECK_MTL4_UNRETAINED id<MTLTexture> tex = DECK_MTL4_HANDLE_OBJ(handle);
    uint64_t rid = (uint64_t)[tex gpuResourceID]._impl;
    DeckMTL4HCacheEntry *dst = (e0->gen != gen) ? e0 : ((e1->gen != gen) ? e1 : e0);
    dst->handle = handle;
    dst->value = rid;
    dst->length = 0;
    dst->gen = gen;
    return rid;
}

static inline uint64_t deck_mtl4_hcache_smp_rid(DeckMTL4Slot *slot, uint64_t handle) {
    uint32_t gen = slot->hcache_gen;
    uint32_t idx = deck_mtl4_hcache_hash(handle);
    DeckMTL4HCacheEntry *e0 = &slot->hcache[idx];
    if (__builtin_expect(e0->gen == gen && e0->handle == handle, 1))
        return e0->value;
    DeckMTL4HCacheEntry *e1 = &slot->hcache[(idx + 1u) & DECK_MTL4_HCACHE_MASK];
    if (e1->gen == gen && e1->handle == handle)
        return e1->value;
    DECK_MTL4_UNRETAINED id<MTLSamplerState> smp = DECK_MTL4_HANDLE_OBJ(handle);
    uint64_t rid = (uint64_t)[smp gpuResourceID]._impl;
    DeckMTL4HCacheEntry *dst = (e0->gen != gen) ? e0 : ((e1->gen != gen) ? e1 : e0);
    dst->handle = handle;
    dst->value = rid;
    dst->length = 0;
    dst->gen = gen;
    return rid;
}

static inline uint32_t deck_mtl4_infer_next_queue_stages(const uint8_t *next, const uint8_t *end) {
    if (!next || (uint64_t)(end - next) < sizeof(DeckMTL4CmdHeader))
        return DECK_MTL4_STAGE_VERTEX | DECK_MTL4_STAGE_FRAGMENT | DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT;
    const DeckMTL4CmdHeader *nh = (const DeckMTL4CmdHeader *)next;
    uint64_t rem = (uint64_t)(end - next);
    switch (nh->op) {
    case DECK_MTL4_OP_BEGIN_RENDER_PASS:
        if (rem >= sizeof(DeckMTL4CmdBeginRenderPass)) {
            const DeckMTL4CmdBeginRenderPass *nrp = (const DeckMTL4CmdBeginRenderPass *)nh;
            if (nrp->wait_before_stages) return nrp->wait_before_stages;
        }
        return DECK_MTL4_STAGE_VERTEX | DECK_MTL4_STAGE_FRAGMENT;
    case DECK_MTL4_OP_BEGIN_COMPUTE_PASS:
        if (rem >= sizeof(DeckMTL4CmdBeginComputePass)) {
            const DeckMTL4CmdBeginComputePass *ncp = (const DeckMTL4CmdBeginComputePass *)nh;
            if (ncp->wait_before_stages) return ncp->wait_before_stages;
        }
        return DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT;
    case DECK_MTL4_OP_COMPUTE_SET_PSO:
    case DECK_MTL4_OP_COMPUTE_SET_BUFFER:
    case DECK_MTL4_OP_COMPUTE_SET_BUFFER_OFFSET:
    case DECK_MTL4_OP_COMPUTE_SET_BYTES:
    case DECK_MTL4_OP_COMPUTE_SET_TEXTURE:
    case DECK_MTL4_OP_COMPUTE_SET_SAMPLER:
    case DECK_MTL4_OP_COMPUTE_DISPATCH:
    case DECK_MTL4_OP_COMPUTE_DISPATCH_THREADS:
    case DECK_MTL4_OP_COMPUTE_DISPATCH_INDIRECT:
        return DECK_MTL4_STAGE_DISPATCH;
    case DECK_MTL4_OP_COPY_BUFFER_TO_BUFFER:
    case DECK_MTL4_OP_COPY_BUFFER_TO_TEXTURE:
    case DECK_MTL4_OP_COPY_TEXTURE_TO_BUFFER:
    case DECK_MTL4_OP_COPY_TEXTURE_TO_TEXTURE:
    case DECK_MTL4_OP_FILL_BUFFER:
    case DECK_MTL4_OP_GENERATE_MIPMAPS:
    case DECK_MTL4_OP_OPTIMIZE_TEXTURE:
        return DECK_MTL4_STAGE_BLIT;
    default:
        return DECK_MTL4_STAGE_VERTEX | DECK_MTL4_STAGE_FRAGMENT | DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT;
    }
}

static inline int deck_mtl4_parse_mode_str(const char *s, int fallback) {
    if (!s) return fallback;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    size_t len = strlen(s);
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' || s[len - 1] == '\r' || s[len - 1] == '\n'))
        len--;
    if (!len) return fallback;
    if (len == 1 && s[0] == '0') return DECK_MTL4_MODE_OFF;
    if (len == 1 && s[0] == '1') return DECK_MTL4_MODE_ON;
    if ((len == 3 && !strncasecmp(s, "off", 3)) ||
        (len == 5 && !strncasecmp(s, "false", 5)) ||
        (len == 2 && !strncasecmp(s, "no", 2)))
        return DECK_MTL4_MODE_OFF;
    if ((len == 2 && !strncasecmp(s, "on", 2)) ||
        (len == 4 && !strncasecmp(s, "true", 4)) ||
        (len == 3 && !strncasecmp(s, "yes", 3)))
        return DECK_MTL4_MODE_ON;
    if (len == 4 && !strncasecmp(s, "auto", 4))
        return DECK_MTL4_MODE_AUTO;
    return fallback;
}

static inline int deck_mtl4_effective_mode(int cfg_mode) {
    int ov = atomic_load_explicit(&g_deck_mtl4_override_mode, memory_order_acquire);
    if (ov >= 0) return ov;
    const char *env = getenv("MADEIRA_MTL4");
    if (env && *env)
        return deck_mtl4_parse_mode_str(env, DECK_MTL4_MODE_OFF);
    if (cfg_mode >= DECK_MTL4_MODE_OFF && cfg_mode <= DECK_MTL4_MODE_AUTO)
        return cfg_mode;
    return DECK_MTL4_MODE_OFF;
}

static int deck_mtl4_available(id<MTLDevice> device) {
    if (!device) return 0;
#if defined(__IPHONE_26_0) || defined(__MAC_26_0)
    if (@available(iOS 26.0, macOS 26.0, *)) {
        if (![device supportsFamily:MTLGPUFamilyMetal4])
            return 0;
        if (![device respondsToSelector:@selector(newMTL4CommandQueue)] ||
            ![device respondsToSelector:@selector(newCommandAllocator)] ||
            ![device respondsToSelector:@selector(newCommandBuffer)] ||
            ![device respondsToSelector:@selector(newArgumentTableWithDescriptor:error:)])
            return 0;
        return 1;
    }
#endif
    return 0;
}

static DECK_MTL4_UNUSED int deck_mtl4_should_enable(id<MTLDevice> device, int cfg_mode) {
    int mode = deck_mtl4_effective_mode(cfg_mode);
    if (mode == DECK_MTL4_MODE_OFF) return 0;
    return deck_mtl4_available(device);
}

static DECK_MTL4_UNUSED void deck_mtl4_query_caps(id<MTLDevice> device, int cfg_mode, DeckMTL4Caps *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->device_handle = DECK_MTL4_OBJ_HANDLE(device);
    int mode = deck_mtl4_effective_mode(cfg_mode);
    int avail = deck_mtl4_available(device);
    out->available = (uint32_t)avail;
    out->effective_mode = (uint32_t)mode;
    out->enabled = (uint32_t)(avail && mode != DECK_MTL4_MODE_OFF);
    out->allocator_pool_size = DECK_MTL4_ALLOCATOR_SLOTS;
    out->max_arg_buffers = DECK_MTL4_MAX_ARG_BUFFERS;
    out->max_arg_textures = DECK_MTL4_MAX_ARG_TEXTURES;
    out->max_arg_samplers = DECK_MTL4_MAX_ARG_SAMPLERS;
    out->scratch_bytes_per_slot = DECK_MTL4_SCRATCH_DEFAULT;
    if (avail) {
        out->feature_flags = DECK_MTL4_FEAT_COMMAND_QUEUE |
                             DECK_MTL4_FEAT_ALLOCATOR_RING |
                             DECK_MTL4_FEAT_ARGUMENT_TABLE |
                             DECK_MTL4_FEAT_UNIFIED_BARRIER |
                             DECK_MTL4_FEAT_UNIFIED_COMPUTE_BLIT |
                             DECK_MTL4_FEAT_SHARED_EVENT_SYNC |
                             DECK_MTL4_FEAT_COMMIT_FEEDBACK |
                             DECK_MTL4_FEAT_INDIRECT_DRAW |
                             DECK_MTL4_FEAT_VISIBILITY_QUERY |
                             DECK_MTL4_FEAT_MSAA_RESOLVE |
                             DECK_MTL4_FEAT_SEGMENTED_HANDOFF |
                             DECK_MTL4_FEAT_SINGLE_PASS_OPT |
                             DECK_MTL4_FEAT_PARALLEL_RENDER;
    }
}

/* ---- Metal 4 Runtime Implementation (guarded by iOS 26 / macOS 26) ------ */
#if defined(__IPHONE_26_0) || defined(__MAC_26_0)

static inline API_AVAILABLE(ios(26.0), macos(26.0))
MTLStages deck_mtl4_map_stages(uint32_t mask) {
    if (mask == DECK_MTL4_STAGE_ALL) return MTLStageAll;
    MTLStages s = 0;
    if (mask & DECK_MTL4_STAGE_VERTEX)   s |= MTLStageVertex;
    if (mask & DECK_MTL4_STAGE_FRAGMENT) s |= MTLStageFragment;
    if (mask & DECK_MTL4_STAGE_TILE)     s |= MTLStageTile;
    if (mask & DECK_MTL4_STAGE_OBJECT)   s |= MTLStageObject;
    if (mask & DECK_MTL4_STAGE_MESH)     s |= MTLStageMesh;
    if (mask & DECK_MTL4_STAGE_DISPATCH) s |= MTLStageDispatch;
    if (mask & DECK_MTL4_STAGE_BLIT)     s |= MTLStageBlit;
    if (mask & DECK_MTL4_STAGE_ACCEL)    s |= MTLStageAccelerationStructure;
    return s;
}

static inline API_AVAILABLE(ios(26.0), macos(26.0))
MTL4VisibilityOptions deck_mtl4_map_visibility(uint32_t vis) {
    MTL4VisibilityOptions v = MTL4VisibilityOptionNone;
    if (vis & DECK_MTL4_VIS_DEVICE)         v |= MTL4VisibilityOptionDevice;
    if (vis & DECK_MTL4_VIS_RESOURCE_ALIAS) v |= MTL4VisibilityOptionResourceAlias;
    return v;
}

static inline API_AVAILABLE(ios(26.0), macos(26.0))
void deck_mtl4_encoder_barrier(id<MTL4CommandEncoder> enc,
                               int is_compute,
                               uint32_t after_stages,
                               uint32_t before_stages,
                               uint32_t visibility) {
    if (!enc) return;
    MTLStages allowed = is_compute
        ? (MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure)
        : (MTLStageVertex | MTLStageFragment | MTLStageTile | MTLStageObject | MTLStageMesh);
    MTLStages a = deck_mtl4_map_stages(after_stages) & allowed;
    MTLStages b = deck_mtl4_map_stages(before_stages) & allowed;
    if (!a) a = is_compute ? (MTLStageDispatch | MTLStageBlit) : MTLStageFragment;
    if (!b) b = is_compute ? (MTLStageDispatch | MTLStageBlit) : MTLStageFragment;
    [enc barrierAfterEncoderStages:a
               beforeEncoderStages:b
                 visibilityOptions:deck_mtl4_map_visibility(visibility)];
}

static inline API_AVAILABLE(ios(26.0), macos(26.0))
void deck_mtl4_queue_barrier(id<MTL4CommandEncoder> enc,
                             int is_producer,
                             uint32_t after_stages,
                             uint32_t before_stages,
                             uint32_t visibility) {
    if (!enc) return;
    MTLStages a = deck_mtl4_map_stages(after_stages);
    MTLStages b = deck_mtl4_map_stages(before_stages);
    if (!a) a = MTLStageAll;
    if (!b) b = MTLStageAll;
    MTL4VisibilityOptions v = deck_mtl4_map_visibility(visibility);
    if (is_producer) {
        [enc barrierAfterStages:a beforeQueueStages:b visibilityOptions:v];
    } else {
        [enc barrierAfterQueueStages:a beforeStages:b visibilityOptions:v];
    }
}

/* Auto-residency tracking helper (used when DECK_MTL4_BATCH_FLAG_AUTO_RESIDENCY is set) */
static API_AVAILABLE(ios(26.0), macos(26.0))
int deck_mtl4_auto_res_track(DeckMTL4Queue *q, id<MTLAllocation> alloc) {
    if (!q || !q->internal_rset || !alloc) return 0;
    uint64_t key = DECK_MTL4_OBJ_HANDLE(alloc);
    if (!key) return 0;
    uint32_t h = (uint32_t)(((key >> 4) * 2654435761u) & DECK_MTL4_AUTO_RES_MASK);
    for (uint32_t probe = 0; probe < 32; probe++) {
        uint32_t idx = (h + probe) & DECK_MTL4_AUTO_RES_MASK;
        if (q->auto_res_keys[idx] == key)
            return 0; /* already resident */
        if (q->auto_res_keys[idx] == 0) {
            /* MTLResidencySet asserts on memoryless resources; never cache or add them. */
            if ([alloc respondsToSelector:@selector(storageMode)] &&
                [(id<MTLResource>)alloc storageMode] == MTLStorageModeMemoryless)
                return 0;
            q->auto_res_keys[idx] = key;
            q->auto_res_count++;
            id<MTLResidencySet> rset = DECK_MTL4_BORROW(q->internal_rset);
            [rset addAllocation:alloc];
            q->stats.residency_auto_adds++;
            return 1;
        }
    }
    /* Table dense: still check & add directly */
    if ([alloc respondsToSelector:@selector(storageMode)] &&
        [(id<MTLResource>)alloc storageMode] == MTLStorageModeMemoryless)
        return 0;
    id<MTLResidencySet> rset = DECK_MTL4_BORROW(q->internal_rset);
    if (![rset containsAllocation:alloc]) {
        [rset addAllocation:alloc];
        q->stats.residency_auto_adds++;
        return 1;
    }
    return 0;
}

static API_AVAILABLE(ios(26.0), macos(26.0))
int deck_mtl4_ensure_slot_scratch(DeckMTL4Queue *q, DeckMTL4Slot *slot, uint32_t need) {
    if (need <= slot->scratch_cap) return 1;
    if (need > DECK_MTL4_SCRATCH_MAX) return 0;
    uint32_t new_cap = slot->scratch_cap ? slot->scratch_cap : DECK_MTL4_SCRATCH_DEFAULT;
    while (new_cap < need && new_cap < DECK_MTL4_SCRATCH_MAX)
        new_cap <<= 1;
    if (new_cap < need) new_cap = need;
    id<MTLDevice> dev = DECK_MTL4_BORROW(q->device);
    id<MTLBuffer> buf = [dev newBufferWithLength:new_cap options:MTLResourceStorageModeShared];
    if (!buf) return 0;
    id<MTLResidencySet> rset = DECK_MTL4_BORROW(q->internal_rset);
    if (slot->scratch_buf) {
        id<MTLBuffer> old = DECK_MTL4_BORROW(slot->scratch_buf);
        if (rset) [rset removeAllocation:old];
        DECK_MTL4_RELEASE_PTR(slot->scratch_buf);
    }
    if (rset) {
        [rset addAllocation:buf];
        [rset commit];
        [rset requestResidency];
    }
    slot->scratch_buf = DECK_MTL4_STORE_RETAIN(buf);
    slot->scratch_cpu = (uint8_t *)[buf contents];
    slot->scratch_gpu = [buf gpuAddress];
    slot->scratch_cap = new_cap;
    DECK_MTL4_LOCAL_RELEASE(buf);
    return 1;
}

static inline API_AVAILABLE(ios(26.0), macos(26.0))
int deck_mtl4_slot_alloc_inline(DeckMTL4Slot *slot, const void *src, uint32_t len, uint64_t *out_gpu) {
    uint32_t aligned = (len + 15u) & ~15u;
    if (!aligned) aligned = 16u;
    if (!slot->scratch_cpu || slot->scratch_used + aligned > slot->scratch_cap)
        return 0;
    uint32_t off = slot->scratch_used;
    if (len && src) memcpy(slot->scratch_cpu + off, src, len);
    slot->scratch_used += aligned;
    *out_gpu = slot->scratch_gpu + off;
    return 1;
}

static inline API_AVAILABLE(ios(26.0), macos(26.0))
void deck_mtl4_reset_rp_desc_fast(DeckMTL4Slot *slot, MTL4RenderPassDescriptor *desc) {
    uint8_t cmask = slot->rp_dirty_colors;
    while (cmask) {
        NSUInteger i = (NSUInteger)__builtin_ctz((unsigned)cmask);
        cmask &= (uint8_t)(cmask - 1u);
        MTLRenderPassColorAttachmentDescriptor *att = desc.colorAttachments[i];
        att.texture = nil;
        att.resolveTexture = nil;
        att.level = 0;
        att.slice = 0;
        att.depthPlane = 0;
        att.resolveLevel = 0;
        att.resolveSlice = 0;
        att.resolveDepthPlane = 0;
        att.loadAction = MTLLoadActionDontCare;
        att.storeAction = MTLStoreActionDontCare;
    }
    if (__builtin_expect(slot->rp_dirty_depth, 0)) {
        MTLRenderPassDepthAttachmentDescriptor *da = desc.depthAttachment;
        da.texture = nil;
        da.resolveTexture = nil;
        da.level = 0;
        da.slice = 0;
        da.depthPlane = 0;
        da.resolveLevel = 0;
        da.resolveSlice = 0;
        da.resolveDepthPlane = 0;
        da.depthResolveFilter = MTLMultisampleDepthResolveFilterSample0;
        da.loadAction = MTLLoadActionDontCare;
        da.storeAction = MTLStoreActionDontCare;
    }
    if (__builtin_expect(slot->rp_dirty_stencil, 0)) {
        MTLRenderPassStencilAttachmentDescriptor *sa = desc.stencilAttachment;
        sa.texture = nil;
        sa.resolveTexture = nil;
        sa.level = 0;
        sa.slice = 0;
        sa.depthPlane = 0;
        sa.resolveLevel = 0;
        sa.resolveSlice = 0;
        sa.resolveDepthPlane = 0;
        sa.stencilResolveFilter = MTLMultisampleStencilResolveFilterSample0;
        sa.loadAction = MTLLoadActionDontCare;
        sa.storeAction = MTLStoreActionDontCare;
    }
    if (__builtin_expect(slot->rp_dirty_dims, 0)) {
        desc.renderTargetWidth = 0;
        desc.renderTargetHeight = 0;
        desc.renderTargetArrayLength = 0;
        desc.defaultRasterSampleCount = 0;
    }
    if (__builtin_expect(slot->rp_dirty_vis, 0)) {
        desc.visibilityResultBuffer = nil;
        desc.visibilityResultType = MTLVisibilityResultTypeReset;
    }
    slot->rp_dirty_colors = 0;
    slot->rp_dirty_depth = 0;
    slot->rp_dirty_stencil = 0;
    slot->rp_dirty_dims = 0;
    slot->rp_dirty_vis = 0;
}

static inline API_AVAILABLE(ios(26.0), macos(26.0))
void deck_mtl4_cache_arg_imps(DeckMTL4Queue *q, id<MTL4ArgumentTable> tbl) {
    Class cls = object_getClass(tbl);
    if (__builtin_expect(q->imp.arg_cls == cls, 1)) return;
    q->imp.sel_arg_addr = @selector(setAddress:atIndex:);
    q->imp.sel_arg_tex  = @selector(setTexture:atIndex:);
    q->imp.sel_arg_smp  = @selector(setSamplerState:atIndex:);
    q->imp.fn_arg_addr  = (DeckMTL4ArgSetAddrIMP)[(NSObject *)tbl methodForSelector:q->imp.sel_arg_addr];
    q->imp.fn_arg_tex   = (DeckMTL4ArgSetResIMP)[(NSObject *)tbl methodForSelector:q->imp.sel_arg_tex];
    q->imp.fn_arg_smp   = (DeckMTL4ArgSetResIMP)[(NSObject *)tbl methodForSelector:q->imp.sel_arg_smp];
    q->imp.arg_cls      = cls;
}

static inline API_AVAILABLE(ios(26.0), macos(26.0))
void deck_mtl4_cache_renc_imps(DeckMTL4Queue *q, id<MTL4RenderCommandEncoder> renc) {
    Class cls = object_getClass(renc);
    if (__builtin_expect(atomic_load_explicit(&q->renc_cls_cached, memory_order_acquire) == (uintptr_t)cls, 1)) return;
    pthread_mutex_lock(&q->imp_lock);
    if (q->imp.renc_cls != cls) {
        q->imp.sel_renc_pso     = @selector(setRenderPipelineState:);
        q->imp.sel_renc_dr1     = @selector(drawPrimitives:vertexStart:vertexCount:);
        q->imp.sel_renc_drw     = @selector(drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:);
        q->imp.sel_renc_idx     = @selector(drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferLength:instanceCount:baseVertex:baseInstance:);
        q->imp.sel_renc_drw_ind = @selector(drawPrimitives:indirectBuffer:);
        q->imp.sel_renc_idx_ind = @selector(drawIndexedPrimitives:indexType:indexBuffer:indexBufferLength:indirectBuffer:);
        q->imp.sel_renc_vp      = @selector(setViewport:);
        q->imp.sel_renc_sc      = @selector(setScissorRect:);
        q->imp.sel_renc_dsso    = @selector(setDepthStencilState:);
        q->imp.sel_renc_stref   = @selector(setStencilReferenceValue:);
        q->imp.sel_renc_vis     = @selector(setVisibilityResultMode:offset:);
        q->imp.sel_renc_fill    = @selector(setTriangleFillMode:);
        q->imp.sel_renc_cull    = @selector(setCullMode:);
        q->imp.sel_renc_dclip   = @selector(setDepthClipMode:);
        q->imp.sel_renc_dbias   = @selector(setDepthBias:slopeScale:clamp:);
        q->imp.sel_renc_wind    = @selector(setFrontFacingWinding:);
        q->imp.sel_renc_blend   = @selector(setBlendColorRed:green:blue:alpha:);
        q->imp.fn_renc_pso      = (DeckMTL4RencSetObjIMP)[(NSObject *)renc methodForSelector:q->imp.sel_renc_pso];
        q->imp.fn_renc_dr1      = (DeckMTL4RencDraw1IMP)[(NSObject *)renc methodForSelector:q->imp.sel_renc_dr1];
        q->imp.fn_renc_drw      = (DeckMTL4RencDrawIMP)[(NSObject *)renc methodForSelector:q->imp.sel_renc_drw];
        q->imp.fn_renc_idx      = (DeckMTL4RencDrawIdxIMP)[(NSObject *)renc methodForSelector:q->imp.sel_renc_idx];
        q->imp.fn_renc_drw_ind  = (DeckMTL4RencDrawIndIMP)[(NSObject *)renc methodForSelector:q->imp.sel_renc_drw_ind];
        q->imp.fn_renc_idx_ind  = (DeckMTL4RencDrawIdxIndIMP)[(NSObject *)renc methodForSelector:q->imp.sel_renc_idx_ind];
        q->imp.fn_renc_vp       = (DeckMTL4RencVpIMP)[(NSObject *)renc methodForSelector:q->imp.sel_renc_vp];
        q->imp.fn_renc_sc       = (DeckMTL4RencScIMP)[(NSObject *)renc methodForSelector:q->imp.sel_renc_sc];
        q->imp.fn_renc_dsso     = (DeckMTL4RencSetObjIMP)[(NSObject *)renc methodForSelector:q->imp.sel_renc_dsso];
        q->imp.fn_renc_stref    = (DeckMTL4RencStRefIMP)[(NSObject *)renc methodForSelector:q->imp.sel_renc_stref];
        q->imp.fn_renc_vis      = (DeckMTL4RencVisIMP)[(NSObject *)renc methodForSelector:q->imp.sel_renc_vis];
        q->imp.fn_renc_fill     = (DeckMTL4RencFillIMP)[(NSObject *)renc methodForSelector:q->imp.sel_renc_fill];
        q->imp.fn_renc_cull     = (DeckMTL4RencCullIMP)[(NSObject *)renc methodForSelector:q->imp.sel_renc_cull];
        q->imp.fn_renc_dclip    = (DeckMTL4RencDClipIMP)[(NSObject *)renc methodForSelector:q->imp.sel_renc_dclip];
        q->imp.fn_renc_dbias    = (DeckMTL4RencDBiasIMP)[(NSObject *)renc methodForSelector:q->imp.sel_renc_dbias];
        q->imp.fn_renc_wind     = (DeckMTL4RencWindIMP)[(NSObject *)renc methodForSelector:q->imp.sel_renc_wind];
        q->imp.fn_renc_blend    = (DeckMTL4RencBlendIMP)[(NSObject *)renc methodForSelector:q->imp.sel_renc_blend];
        q->imp.renc_cls         = cls;
        atomic_store_explicit(&q->renc_cls_cached, (uintptr_t)cls, memory_order_release);
    }
    pthread_mutex_unlock(&q->imp_lock);
}

static inline API_AVAILABLE(ios(26.0), macos(26.0))
void deck_mtl4_cache_cenc_imps(DeckMTL4Queue *q, id<MTL4ComputeCommandEncoder> cenc) {
    Class cls = object_getClass(cenc);
    if (__builtin_expect(atomic_load_explicit(&q->cenc_cls_cached, memory_order_acquire) == (uintptr_t)cls, 1)) return;
    pthread_mutex_lock(&q->imp_lock);
    if (q->imp.cenc_cls != cls) {
        q->imp.sel_cenc_pso     = @selector(setComputePipelineState:);
        q->imp.sel_cenc_dsp     = @selector(dispatchThreadgroups:threadsPerThreadgroup:);
        q->imp.sel_cenc_dsp_ind = @selector(dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:);
        q->imp.fn_cenc_pso      = (DeckMTL4CencSetPsoIMP)[(NSObject *)cenc methodForSelector:q->imp.sel_cenc_pso];
        q->imp.fn_cenc_dsp      = (DeckMTL4CencDispIMP)[(NSObject *)cenc methodForSelector:q->imp.sel_cenc_dsp];
        q->imp.fn_cenc_dsp_ind  = (DeckMTL4CencDispIndIMP)[(NSObject *)cenc methodForSelector:q->imp.sel_cenc_dsp_ind];
        q->imp.cenc_cls         = cls;
        atomic_store_explicit(&q->cenc_cls_cached, (uintptr_t)cls, memory_order_release);
    }
    pthread_mutex_unlock(&q->imp_lock);
}

static inline API_AVAILABLE(ios(26.0), macos(26.0))
DeckMTL4Slot *deck_mtl4_acquire_slot_locked(DeckMTL4Queue *q, uint32_t flags, uint32_t *out_err) {
    id<MTLSharedEvent> iev = DECK_MTL4_BORROW(q->internal_event);
    uint64_t done_serial = [iev signaledValue];
    int pick = -1;
    if (flags & DECK_MTL4_BATCH_FLAG_ROUND_ROBIN) {
        for (uint32_t off = 0; off < q->slot_count; off++) {
            uint32_t i = (q->next_slot + off) % q->slot_count;
            if (q->slots[i].in_flight_serial != UINT64_MAX) {
                pick = (int)i;
                break;
            }
        }
    } else {
        int fresh = -1;
        int oldest_idx = -1;
        uint64_t oldest_serial = UINT64_MAX;
        for (uint32_t i = 0; i < q->slot_count; i++) {
            uint64_t s = q->slots[i].in_flight_serial;
            if (s == UINT64_MAX) continue; /* reserved by parallel render or prepared batch */
            if (s > 0) {
                if (s <= done_serial) { pick = (int)i; break; }
                if (s < oldest_serial) { oldest_serial = s; oldest_idx = (int)i; }
            } else if (fresh < 0) {
                fresh = (int)i;
            }
        }
        if (pick < 0) pick = (fresh >= 0) ? fresh : oldest_idx;
    }
    if (pick < 0) {
        *out_err = DECK_MTL4_FB_ALLOCATOR_TIMEOUT;
        return NULL;
    }
    DeckMTL4Slot *slot = &q->slots[(uint32_t)pick];
    if (slot->in_flight_serial > 0) {
        if (done_serial < slot->in_flight_serial && [iev signaledValue] < slot->in_flight_serial) {
            uint64_t done_before = [iev signaledValue];
            uint64_t wt0 = deck_mtl4_now_ns();
            q->stats.allocator_waits++;
            BOOL done = [iev waitUntilSignaledValue:slot->in_flight_serial timeoutMS:10000u];
            double wait_ms = (double)(deck_mtl4_now_ns() - wt0) / 1e6;
            if (wait_ms >= 500.0) {
                static _Atomic uint32_t g_slot_stall_logged = 0u;
                uint32_t prev = q->fb
                    ? atomic_fetch_add_explicit(&q->fb->stall_logged, 1u, memory_order_relaxed)
                    : atomic_fetch_add_explicit(&g_slot_stall_logged, 1u, memory_order_relaxed);
                if (prev < 8u) {
                    fprintf(stderr, "[mtl4-slot-stall] slot=%d wait_serial=%llu done_before=%llu done_after=%llu wait_ms=%.1f\n",
                            pick,
                            (unsigned long long)slot->in_flight_serial,
                            (unsigned long long)done_before,
                            (unsigned long long)[iev signaledValue],
                            wait_ms);
                }
            }
            if (!done) {
                *out_err = DECK_MTL4_FB_ALLOCATOR_TIMEOUT;
                return NULL;
            }
        }
        id<MTL4CommandAllocator> alloc = DECK_MTL4_BORROW(slot->allocator);
        [alloc reset];
        q->stats.allocator_resets++;
        slot->reuse_count++;
        slot->in_flight_serial = 0;
    }
    slot->scratch_used = 0;
    return slot;
}

/* ---- Native Metal 4 Parallel Single-Pass Render Encoder (Suspending/Resuming) ---- */
#define DECK_MTL4_PAR_MAX_THREADS 4u
#define DECK_MTL4_PAR_MIN_BYTES   (128u * 1024u)
#define DECK_MTL4_PAR_MIN_DRAWS   1024u

typedef struct DeckMTL4ParSnap {
    uint64_t pso;
    uint64_t dsso;
    uint32_t stref;
    uint8_t  has_dsso, has_stref, has_vp, has_sc, has_rast, has_blend, pad[2];
    double   vp[6];
    uint64_t sc[4];
    DeckMTL4CmdRasterizer rast;
    float    blend[4];
    uint32_t buf_base_v[2];
    uint32_t buf_addr_v[2];
    uint64_t buf_base[2][DECK_MTL4_MAX_ARG_BUFFERS];
    uint64_t buf_addr[2][DECK_MTL4_MAX_ARG_BUFFERS];
    uint64_t tex_v[2][2];
    uint64_t tex_id[2][DECK_MTL4_MAX_ARG_TEXTURES];
    uint16_t smp_v[2];
    uint64_t smp_id[2][DECK_MTL4_MAX_ARG_SAMPLERS];
} DeckMTL4ParSnap;

typedef struct DeckMTL4ParWorkerOut {
    uint64_t draws;
    uint64_t ind_draws;
    uint64_t binds;
    uint64_t dedup;
    uint32_t failed;
    uint32_t bad_op;
    uint64_t pad[3]; /* 64-byte cacheline padding */
} DeckMTL4ParWorkerOut;

static void deck_mtl4_fb_dump_ring_locked(const DeckMTL4FeedbackState *fb, const char *reason) {
    uint64_t now_ns = deck_mtl4_now_ns();
    uint32_t n = fb->ring_count;
    uint32_t shown = 0;
    fprintf(stderr, "[mtl4-fb-ring] reason=%s completed=%llu err=%llu timeout=%llu revoked=%llu faulted=%u\n",
            reason ? reason : "diag",
            (unsigned long long)atomic_load_explicit(&fb->batches_completed, memory_order_relaxed),
            (unsigned long long)atomic_load_explicit(&fb->batches_gpu_errors, memory_order_relaxed),
            (unsigned long long)atomic_load_explicit(&fb->batches_gpu_timeouts, memory_order_relaxed),
            (unsigned long long)atomic_load_explicit(&fb->batches_gpu_revoked, memory_order_relaxed),
            atomic_load_explicit(&fb->faulted, memory_order_relaxed));
    for (uint32_t k = 0; k < n && shown < 24u; k++) {
        uint32_t idx = (fb->ring_head - 1u - k) & DECK_MTL4_FB_RING_MASK;
        const DeckMTL4SubmitTrace *e = &fb->ring[idx];
        if (now_ns > e->ts_ns && (now_ns - e->ts_ns) > 10000000000ULL) break;
        double age_ms = now_ns >= e->ts_ns ? (double)(now_ns - e->ts_ns) / 1e6 : 0.0;
        double gpu_ms = (e->done && e->gpu_end_s > e->gpu_start_s && e->gpu_start_s > 0.0)
            ? (e->gpu_end_s - e->gpu_start_s) * 1e3 : 0.0;
        fprintf(stderr, "[mtl4-fb-ring]   -%7.1fms ext=%llu int=%llu wait=%llu done_at_sub=%llu seg=%u done=%u err=%d gpu=%.3fms\n",
                age_ms,
                (unsigned long long)e->ext_serial,
                (unsigned long long)e->internal_serial,
                (unsigned long long)e->wait_value,
                (unsigned long long)e->completed_at_submit,
                e->seg_count, e->done, e->error_code, gpu_ms);
        shown++;
    }
}

static API_AVAILABLE(ios(26.0), macos(26.0))
uint32_t deck_mtl4_commit_with_feedback_locked(DeckMTL4Queue *q,
                                               id<MTL4CommandQueue> m4q,
                                               const id<MTL4CommandBuffer> *cb_arr,
                                               NSUInteger count,
                                               uint64_t ext_serial,
                                               uint64_t internal_serial,
                                               uint64_t wait_value,
                                               uint32_t seg_count,
                                               uint64_t completed_at_submit,
                                               dispatch_semaphore_t sync_sem) {
    DeckMTL4FeedbackState *fb = q->fb;
    if (!fb) {
        [m4q commit:cb_arr count:count];
        return 0u;
    }
    os_unfair_lock_lock(&fb->ring_lock);
    uint32_t ring_idx = fb->ring_head & DECK_MTL4_FB_RING_MASK;
    fb->ring_head++;
    if (fb->ring_count < DECK_MTL4_FB_RING_SIZE) fb->ring_count++;
    DeckMTL4SubmitTrace *tr = &fb->ring[ring_idx];
    tr->ts_ns = deck_mtl4_now_ns();
    tr->ext_serial = ext_serial;
    tr->internal_serial = internal_serial;
    tr->wait_value = wait_value;
    tr->completed_at_submit = completed_at_submit;
    tr->seg_count = seg_count;
    tr->done = 0u;
    tr->error_code = 0;
    tr->pad = 0u;
    tr->gpu_start_s = 0.0;
    tr->gpu_end_s = 0.0;
    uint64_t submit_ns = tr->ts_ns;
    os_unfair_lock_unlock(&fb->ring_lock);

    deck_mtl4_fb_retain(fb);
    MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
        uint64_t fb_now_ns = deck_mtl4_now_ns();
        double gs = feedback.GPUStartTime;
        double ge = feedback.GPUEndTime;
        NSError *err = feedback.error;
        double wall_ms = (fb_now_ns >= submit_ns) ? (double)(fb_now_ns - submit_ns) / 1e6 : 0.0;
        double gpu_ms = (!err && gs > 0.0 && ge >= gs) ? (ge - gs) * 1e3 : 0.0;
        int is_silent_stall = (!err && wall_ms >= 2000.0 && gpu_ms < 500.0);
        int32_t ecode = 0;
        if (err) {
            ecode = (int32_t)err.code;
            if (ecode == 0) ecode = -1;
            int is_timeout = 0, is_revoked = 0;
            NSString *dom = err.domain;
            if (dom && [dom isEqualToString:MTL4CommandQueueErrorDomain]) {
                if (err.code == MTL4CommandQueueErrorTimeout) is_timeout = 1;
                else if (err.code == MTL4CommandQueueErrorAccessRevoked) is_revoked = 1;
            } else if (dom && [dom isEqualToString:MTLCommandBufferErrorDomain]) {
                if (err.code == MTLCommandBufferErrorTimeout) is_timeout = 1;
                else if (err.code == MTLCommandBufferErrorAccessRevoked) is_revoked = 1;
            }
            NSError *uerr = err.userInfo[NSUnderlyingErrorKey];
            if (uerr && [uerr isKindOfClass:[NSError class]] &&
                [uerr.domain isEqualToString:MTLCommandBufferErrorDomain]) {
                if (uerr.code == MTLCommandBufferErrorTimeout) is_timeout = 1;
                else if (uerr.code == MTLCommandBufferErrorAccessRevoked) is_revoked = 1;
            }
            atomic_fetch_add_explicit(&fb->batches_gpu_errors, 1ull, memory_order_relaxed);
            if (is_timeout) atomic_fetch_add_explicit(&fb->batches_gpu_timeouts, 1ull, memory_order_relaxed);
            if (is_revoked) atomic_fetch_add_explicit(&fb->batches_gpu_revoked, 1ull, memory_order_relaxed);
            atomic_store_explicit(&fb->last_error_code, ecode, memory_order_relaxed);
            atomic_store_explicit(&fb->last_error_serial, ext_serial ? ext_serial : internal_serial, memory_order_relaxed);
            atomic_store_explicit(&fb->faulted, 1u, memory_order_release);
        }
        os_unfair_lock_lock(&fb->ring_lock);
        DeckMTL4SubmitTrace *e = &fb->ring[ring_idx];
        if (e->internal_serial == internal_serial) {
            e->done = 1u;
            e->error_code = ecode;
            e->gpu_start_s = gs;
            e->gpu_end_s = ge;
        }
        if (err && atomic_fetch_add_explicit(&fb->fault_logged, 1u, memory_order_relaxed) < 4u) {
            fprintf(stderr, "[mtl4-fb-fault] ext=%llu int=%llu wait=%llu domain=%s code=%ld desc=%s\n",
                    (unsigned long long)ext_serial,
                    (unsigned long long)internal_serial,
                    (unsigned long long)wait_value,
                    err.domain ? err.domain.UTF8String : "?",
                    (long)err.code,
                    err.localizedDescription ? err.localizedDescription.UTF8String : "(none)");
            deck_mtl4_fb_dump_ring_locked(fb, "gpu-fault");
        } else if (is_silent_stall) {
            atomic_fetch_add_explicit(&fb->batches_silent_stalls, 1ull, memory_order_relaxed);
            if (atomic_fetch_add_explicit(&fb->stall_logged, 1u, memory_order_relaxed) < 8u) {
                fprintf(stderr, "[mtl4-fb-stall] ext=%llu int=%llu wait=%llu wall_ms=%.1f gpu_ms=%.3f seg=%u\n",
                        (unsigned long long)ext_serial,
                        (unsigned long long)internal_serial,
                        (unsigned long long)wait_value,
                        wall_ms, gpu_ms, seg_count);
                deck_mtl4_fb_dump_ring_locked(fb, "silent-stall");
            }
        }
        os_unfair_lock_unlock(&fb->ring_lock);

        atomic_fetch_add_explicit(&fb->batches_completed, 1ull, memory_order_relaxed);
        if (!err && gs > 0.0 && ge >= gs) {
            atomic_fetch_add_explicit(&fb->batches_gpu_timed, 1ull, memory_order_relaxed);
            atomic_fetch_add_explicit(&fb->total_gpu_ns, (uint64_t)((ge - gs) * 1e9), memory_order_relaxed);
        }
        if (sync_sem) dispatch_semaphore_signal(sync_sem);
        deck_mtl4_fb_release(fb);
    }];
    [m4q commit:cb_arr count:count options:opts];
    DECK_MTL4_LOCAL_RELEASE(opts);
    return ring_idx;
}

static uint64_t deck_mtl4_ev_signaled_safe(uint64_t ev_handle) {
    if (!ev_handle) return 0;
    id obj = DECK_MTL4_HANDLE_OBJ(ev_handle);
    if ([obj respondsToSelector:@selector(signaledValue)])
        return (uint64_t)[(id<MTLSharedEvent>)obj signaledValue];
    return 0;
}

static DECK_MTL4_UNUSED void deck_mtl4_queue_get_feedback(DeckMTL4Queue *q, DeckMTL4FeedbackQuery *out) {
    if (!q || q->magic != DECK_MTL4_QUEUE_MAGIC || !out) return;
    DeckMTL4FeedbackState *fb = q->fb;
    if (!fb) return;
    out->batches_completed    += atomic_load_explicit(&fb->batches_completed, memory_order_relaxed);
    out->batches_gpu_errors   += atomic_load_explicit(&fb->batches_gpu_errors, memory_order_relaxed);
    out->batches_gpu_timeouts += atomic_load_explicit(&fb->batches_gpu_timeouts, memory_order_relaxed);
    out->batches_gpu_revoked  += atomic_load_explicit(&fb->batches_gpu_revoked, memory_order_relaxed);
    out->batches_gpu_timed    += atomic_load_explicit(&fb->batches_gpu_timed, memory_order_relaxed);
    out->batches_silent_stalls += atomic_load_explicit(&fb->batches_silent_stalls, memory_order_relaxed);
    out->total_gpu_ns         += atomic_load_explicit(&fb->total_gpu_ns, memory_order_relaxed);
    if (atomic_load_explicit(&fb->faulted, memory_order_acquire)) {
        out->faulted = 1u;
        out->last_error_code = atomic_load_explicit(&fb->last_error_code, memory_order_relaxed);
        out->last_error_serial = atomic_load_explicit(&fb->last_error_serial, memory_order_relaxed);
    }
    if (out->lookup_serial != 0 || out->dump_ring != 0) {
        os_unfair_lock_lock(&fb->ring_lock);
        if (out->dump_ring) deck_mtl4_fb_dump_ring_locked(fb, "ctl-query");
        if (out->lookup_serial != 0 && !out->lookup_found) {
            uint32_t n = fb->ring_count;
            for (uint32_t k = 0; k < n; k++) {
                uint32_t idx = (fb->ring_head - 1u - k) & DECK_MTL4_FB_RING_MASK;
                const DeckMTL4SubmitTrace *e = &fb->ring[idx];
                if (e->ext_serial == out->lookup_serial) {
                    if (e->done) {
                        out->lookup_found = 1u;
                        out->lookup_error_code = e->error_code;
                        out->lookup_gpu_start_s = e->gpu_start_s;
                        out->lookup_gpu_end_s = e->gpu_end_s;
                    }
                    break;
                }
            }
        }
        os_unfair_lock_unlock(&fb->ring_lock);
    }
}

typedef struct DeckMTL4ParCtx {
    const DeckMTL4IMPCache *imp;
    DeckMTL4Slot *slots[DECK_MTL4_PAR_MAX_THREADS];
    const uint8_t *seg_start[DECK_MTL4_PAR_MAX_THREADS];
    const uint8_t *seg_end[DECK_MTL4_PAR_MAX_THREADS];
    DeckMTL4ParSnap snaps[DECK_MTL4_PAR_MAX_THREADS];
    DeckMTL4ParWorkerOut out[DECK_MTL4_PAR_MAX_THREADS];
    const DeckMTL4CmdBeginRenderPass *rp_cmd;
    const DeckMTL4CmdEndPass *end_cmd;
    uint32_t num_threads;
    int dedup;
    int prevalidated;
} DeckMTL4ParCtx;

static inline API_AVAILABLE(ios(26.0), macos(26.0))
void deck_mtl4_populate_rp_desc(DeckMTL4Slot *slot, const DeckMTL4CmdBeginRenderPass *c) {
    DECK_MTL4_UNRETAINED MTL4RenderPassDescriptor *rpd = DECK_MTL4_BORROW(slot->rp_desc);
    deck_mtl4_reset_rp_desc_fast(slot, rpd);
    uint8_t cmask = 0;
    for (NSUInteger i = 0; i < 8; i++) {
        if (!c->colors[i].texture && !c->colors[i].resolve_texture) continue;
        cmask |= (uint8_t)(1u << i);
        MTLRenderPassColorAttachmentDescriptor *att = rpd.colorAttachments[i];
        if (c->colors[i].texture) att.texture = DECK_MTL4_HANDLE_OBJ(c->colors[i].texture);
        if (c->colors[i].resolve_texture) {
            att.resolveTexture = DECK_MTL4_HANDLE_OBJ(c->colors[i].resolve_texture);
            att.resolveLevel = c->colors[i].resolve_level;
            att.resolveSlice = c->colors[i].resolve_slice;
            att.resolveDepthPlane = c->colors[i].resolve_depth_plane;
        }
        att.level = c->colors[i].level;
        att.slice = c->colors[i].slice;
        att.depthPlane = c->colors[i].depth_plane;
        att.loadAction = (MTLLoadAction)c->colors[i].load_action;
        att.storeAction = (MTLStoreAction)c->colors[i].store_action;
        if (c->colors[i].load_action == MTLLoadActionClear) {
            att.clearColor = MTLClearColorMake(c->colors[i].clear_r, c->colors[i].clear_g,
                                               c->colors[i].clear_b, c->colors[i].clear_a);
        }
    }
    slot->rp_dirty_colors = cmask;
    if (c->depth.texture || c->depth.resolve_texture) {
        slot->rp_dirty_depth = 1u;
        MTLRenderPassDepthAttachmentDescriptor *da = rpd.depthAttachment;
        if (c->depth.texture) da.texture = DECK_MTL4_HANDLE_OBJ(c->depth.texture);
        if (c->depth.resolve_texture) {
            da.resolveTexture = DECK_MTL4_HANDLE_OBJ(c->depth.resolve_texture);
            da.resolveLevel = c->depth.resolve_level;
            da.resolveSlice = c->depth.resolve_slice;
            da.resolveDepthPlane = c->depth.resolve_depth_plane;
            da.depthResolveFilter = (MTLMultisampleDepthResolveFilter)c->depth.resolve_filter;
        }
        da.level = c->depth.level;
        da.slice = c->depth.slice;
        da.depthPlane = c->depth.depth_plane;
        da.loadAction = (MTLLoadAction)c->depth.load_action;
        da.storeAction = (MTLStoreAction)c->depth.store_action;
        da.clearDepth = c->depth.clear_depth;
    }
    if (c->stencil.texture || c->stencil.resolve_texture) {
        slot->rp_dirty_stencil = 1u;
        MTLRenderPassStencilAttachmentDescriptor *sa = rpd.stencilAttachment;
        if (c->stencil.texture) sa.texture = DECK_MTL4_HANDLE_OBJ(c->stencil.texture);
        if (c->stencil.resolve_texture) {
            sa.resolveTexture = DECK_MTL4_HANDLE_OBJ(c->stencil.resolve_texture);
            sa.resolveLevel = c->stencil.resolve_level;
            sa.resolveSlice = c->stencil.resolve_slice;
            sa.resolveDepthPlane = c->stencil.resolve_depth_plane;
            sa.stencilResolveFilter = (MTLMultisampleStencilResolveFilter)c->stencil.resolve_filter;
        }
        sa.level = c->stencil.level;
        sa.slice = c->stencil.slice;
        sa.depthPlane = c->stencil.depth_plane;
        sa.loadAction = (MTLLoadAction)c->stencil.load_action;
        sa.storeAction = (MTLStoreAction)c->stencil.store_action;
        sa.clearStencil = c->stencil.clear_stencil;
    }
    if (c->render_target_width | c->render_target_height |
        c->render_target_array_length | c->default_raster_sample_count) {
        slot->rp_dirty_dims = 1u;
        if (c->render_target_width) rpd.renderTargetWidth = c->render_target_width;
        if (c->render_target_height) rpd.renderTargetHeight = c->render_target_height;
        if (c->render_target_array_length) rpd.renderTargetArrayLength = c->render_target_array_length;
        if (c->default_raster_sample_count) rpd.defaultRasterSampleCount = c->default_raster_sample_count;
    }
}

static __attribute__((noinline)) API_AVAILABLE(ios(26.0), macos(26.0))
void deck_mtl4_par_encode_worker(DeckMTL4ParCtx *ctx, uint32_t tid) {
    @autoreleasepool {
        DeckMTL4Slot *slot = ctx->slots[tid];
        const DeckMTL4IMPCache *imp = ctx->imp;
        DeckMTL4ParWorkerOut *wout = &ctx->out[tid];
        memset(wout, 0, sizeof(*wout));

        DECK_MTL4_UNRETAINED id<MTL4CommandAllocator> alloc = DECK_MTL4_BORROW(slot->allocator);
        DECK_MTL4_UNRETAINED id<MTL4CommandBuffer> cb = DECK_MTL4_BORROW(slot->cmdbuf);
        DECK_MTL4_UNRETAINED MTL4RenderPassDescriptor *rpd = DECK_MTL4_BORROW(slot->rp_desc);
        DECK_MTL4_UNRETAINED id<MTL4ArgumentTable> vt = DECK_MTL4_BORROW(slot->vs_arg_table);
        DECK_MTL4_UNRETAINED id<MTL4ArgumentTable> ft = DECK_MTL4_BORROW(slot->fs_arg_table);
        DECK_MTL4_UNRETAINED id<MTL4ArgumentTable> arg_tbls[2] = { vt, ft };

        [cb beginCommandBufferWithAllocator:alloc];
        MTL4RenderEncoderOptions opt = MTL4RenderEncoderOptionNone;
        if (tid == 0) opt = MTL4RenderEncoderOptionSuspending;
        else if (tid == ctx->num_threads - 1u) opt = MTL4RenderEncoderOptionResuming;
        else opt = MTL4RenderEncoderOptionResuming | MTL4RenderEncoderOptionSuspending;

        id<MTL4RenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:rpd options:opt];
        if (__builtin_expect(!renc, 0)) {
            [cb endCommandBuffer];
            wout->failed = DECK_MTL4_FB_ENCODER_FAILED;
            return;
        }
        DECK_MTL4_UNRETAINED id<MTL4RenderCommandEncoder> renc_u = renc;
        if (tid == 0 && ctx->rp_cmd->wait_queue_stages) {
            deck_mtl4_queue_barrier(renc_u, 0, ctx->rp_cmd->wait_queue_stages,
                                    ctx->rp_cmd->wait_before_stages ? ctx->rp_cmd->wait_before_stages : (DECK_MTL4_STAGE_VERTEX | DECK_MTL4_STAGE_FRAGMENT),
                                    ctx->rp_cmd->wait_visibility ? ctx->rp_cmd->wait_visibility : DECK_MTL4_VIS_DEVICE);
        }
        [renc_u setArgumentTable:vt atStages:MTLRenderStageVertex];
        [renc_u setArgumentTable:ft atStages:MTLRenderStageFragment];

        const SEL selArgAddr    = imp->sel_arg_addr;
        const SEL selArgTex     = imp->sel_arg_tex;
        const SEL selArgSmp     = imp->sel_arg_smp;
        const SEL selRencPso    = imp->sel_renc_pso;
        const SEL selRencDr1    = imp->sel_renc_dr1;
        const SEL selRencDrw    = imp->sel_renc_drw;
        const SEL selRencIdx    = imp->sel_renc_idx;
        const SEL selRencDrwInd = imp->sel_renc_drw_ind;
        const SEL selRencIdxInd = imp->sel_renc_idx_ind;
        const SEL selRencVp     = imp->sel_renc_vp;
        const SEL selRencSc     = imp->sel_renc_sc;
        const SEL selRencDsso   = imp->sel_renc_dsso;
        const SEL selRencStRef  = imp->sel_renc_stref;

        const DeckMTL4ArgSetAddrIMP     fnArgAddr    = imp->fn_arg_addr;
        const DeckMTL4ArgSetResIMP      fnArgTex     = imp->fn_arg_tex;
        const DeckMTL4ArgSetResIMP      fnArgSmp     = imp->fn_arg_smp;
        const DeckMTL4RencSetObjIMP     fnRencPso    = imp->fn_renc_pso;
        const DeckMTL4RencDraw1IMP      fnRencDr1    = imp->fn_renc_dr1;
        const DeckMTL4RencDrawIMP       fnRencDrw    = imp->fn_renc_drw;
        const DeckMTL4RencDrawIdxIMP    fnRencIdx    = imp->fn_renc_idx;
        const DeckMTL4RencDrawIndIMP    fnRencDrwInd = imp->fn_renc_drw_ind;
        const DeckMTL4RencDrawIdxIndIMP fnRencIdxInd = imp->fn_renc_idx_ind;
        const DeckMTL4RencVpIMP         fnRencVp     = imp->fn_renc_vp;
        const DeckMTL4RencScIMP         fnRencSc     = imp->fn_renc_sc;
        const DeckMTL4RencSetObjIMP     fnRencDsso   = imp->fn_renc_dsso;
        const DeckMTL4RencStRefIMP      fnRencStRef  = imp->fn_renc_stref;

        uint64_t *arg_bases[2] = { slot->buf_base[0], slot->buf_base[1] };
        uint64_t *arg_addrs[2] = { slot->buf_addr[0], slot->buf_addr[1] };
        uint64_t *arg_texs[2]  = { slot->tex_id[0],   slot->tex_id[1] };
        uint64_t *arg_smps[2]  = { slot->smp_id[0],   slot->smp_id[1] };
        uint32_t buf_base_v[2] = { 0, 0 };
        uint32_t buf_addr_v[2] = { 0, 0 };
        uint64_t tex_v[2][2]   = { {0, 0}, {0, 0} };
        uint16_t smp_v[2]      = { 0, 0 };

        uint64_t cur_rpso = 0;
        uint64_t cur_dsso = 0; int has_dsso = 0;
        uint32_t cur_stref = 0; int has_stref = 0;
        int has_vp = 0; double cur_vp[6] = {0};
        int has_sc = 0; uint64_t cur_sc[4] = {0};
        int has_rast = 0; DeckMTL4CmdRasterizer cur_rast;
        int has_blend = 0; float cur_blend[4] = {0};
        const int dedup = ctx->dedup;
        uint64_t loc_draws = 0, loc_ind_draws = 0, loc_binds = 0, loc_dedup = 0;

        /* Replay inherited state snapshot at start of resumed slices tid > 0 */
        if (tid > 0) {
            const DeckMTL4ParSnap *sn = &ctx->snaps[tid];
            if (sn->pso) {
                cur_rpso = sn->pso;
                fnRencPso(renc_u, selRencPso, DECK_MTL4_HANDLE_OBJ(sn->pso));
            }
            if (sn->has_vp) {
                memcpy(cur_vp, sn->vp, sizeof(cur_vp)); has_vp = 1;
                MTLViewport vp = { sn->vp[0], sn->vp[1], sn->vp[2], sn->vp[3], sn->vp[4], sn->vp[5] };
                fnRencVp(renc_u, selRencVp, vp);
            }
            if (sn->has_sc) {
                memcpy(cur_sc, sn->sc, sizeof(cur_sc)); has_sc = 1;
                MTLScissorRect sc = { (NSUInteger)sn->sc[0], (NSUInteger)sn->sc[1], (NSUInteger)sn->sc[2], (NSUInteger)sn->sc[3] };
                fnRencSc(renc_u, selRencSc, sc);
            }
            if (sn->has_rast) {
                cur_rast = sn->rast; has_rast = 1;
                [renc_u setTriangleFillMode:(MTLTriangleFillMode)sn->rast.fill_mode];
                [renc_u setCullMode:(MTLCullMode)sn->rast.cull_mode];
                [renc_u setDepthClipMode:(MTLDepthClipMode)sn->rast.depth_clip_mode];
                [renc_u setDepthBias:sn->rast.depth_bias slopeScale:sn->rast.slope_scale clamp:sn->rast.depth_bias_clamp];
                [renc_u setFrontFacingWinding:(MTLWinding)sn->rast.winding];
            }
            if (sn->has_dsso) {
                cur_dsso = sn->dsso; has_dsso = 1;
                fnRencDsso(renc_u, selRencDsso, DECK_MTL4_HANDLE_OBJ(sn->dsso));
            }
            if (sn->has_stref) {
                cur_stref = sn->stref; has_stref = 1;
                fnRencStRef(renc_u, selRencStRef, sn->stref);
            }
            if (sn->has_blend) {
                memcpy(cur_blend, sn->blend, sizeof(cur_blend)); has_blend = 1;
                [renc_u setBlendColorRed:sn->blend[0] green:sn->blend[1] blue:sn->blend[2] alpha:sn->blend[3]];
            }
            for (uint32_t stg = 0; stg < 2u; stg++) {
                buf_base_v[stg] = sn->buf_base_v[stg];
                buf_addr_v[stg] = sn->buf_addr_v[stg];
                uint32_t bm = sn->buf_base_v[stg] | sn->buf_addr_v[stg];
                while (bm) {
                    uint32_t idx = (uint32_t)__builtin_ctz(bm);
                    bm &= (bm - 1u);
                    arg_bases[stg][idx] = sn->buf_base[stg][idx];
                    if (sn->buf_addr_v[stg] & (1u << idx)) {
                        arg_addrs[stg][idx] = sn->buf_addr[stg][idx];
                        fnArgAddr(arg_tbls[stg], selArgAddr, (MTLGPUAddress)sn->buf_addr[stg][idx], idx);
                        loc_binds++;
                    }
                }
                for (uint32_t tw = 0; tw < 2u; tw++) {
                    tex_v[stg][tw] = sn->tex_v[stg][tw];
                    uint64_t tm = sn->tex_v[stg][tw];
                    while (tm) {
                        uint32_t b = (uint32_t)__builtin_ctzll(tm);
                        tm &= (tm - 1ull);
                        uint32_t idx = (tw << 6) | b;
                        arg_texs[stg][idx] = sn->tex_id[stg][idx];
                        MTLResourceID rid = { sn->tex_id[stg][idx] };
                        fnArgTex(arg_tbls[stg], selArgTex, rid, idx);
                        loc_binds++;
                    }
                }
                smp_v[stg] = sn->smp_v[stg];
                uint32_t sm = sn->smp_v[stg];
                while (sm) {
                    uint32_t idx = (uint32_t)__builtin_ctz(sm);
                    sm &= (sm - 1u);
                    arg_smps[stg][idx] = sn->smp_id[stg][idx];
                    MTLResourceID rid = { sn->smp_id[stg][idx] };
                    fnArgSmp(arg_tbls[stg], selArgSmp, rid, idx);
                    loc_binds++;
                }
            }
        }

        const uint8_t *p = ctx->seg_start[tid];
        const uint8_t *const end = ctx->seg_end[tid];
        while (p < end) {
            const DeckMTL4CmdHeader *rh = (const DeckMTL4CmdHeader *)p;
            uint32_t rsz = rh->size;
            switch (rh->op) {
            case DECK_MTL4_OP_RENDER_SET_PSO: {
                const DeckMTL4CmdSetPSO *rc = (const DeckMTL4CmdSetPSO *)rh;
                uint64_t pso_h = rc->pso;
                if (dedup && cur_rpso == pso_h) { loc_dedup++; break; }
                cur_rpso = pso_h;
                fnRencPso(renc_u, selRencPso, DECK_MTL4_HANDLE_OBJ(pso_h));
                break;
            }
            case DECK_MTL4_OP_RENDER_SET_BUFFER_OFFSET: {
                const DeckMTL4CmdSetBufferOffset *rc = (const DeckMTL4CmdSetBufferOffset *)rh;
                uint32_t idx = rc->index;
                uint32_t stg = (rc->stage == 1u) ? 1u : 0u;
                uint32_t bit = 1u << idx;
                if (__builtin_expect((buf_base_v[stg] & bit) != 0, 1)) {
                    uint64_t addr = arg_bases[stg][idx] + rc->offset;
                    if (dedup && (buf_addr_v[stg] & bit) && arg_addrs[stg][idx] == addr) {
                        loc_dedup++; break;
                    }
                    buf_addr_v[stg] |= bit;
                    arg_addrs[stg][idx] = addr;
                    fnArgAddr(arg_tbls[stg], selArgAddr, (MTLGPUAddress)addr, idx);
                    loc_binds++;
                }
                break;
            }
            case DECK_MTL4_OP_RENDER_DRAW: {
                const DeckMTL4CmdDraw *rc = (const DeckMTL4CmdDraw *)rh;
                uint32_t inst = rc->instance_count;
                if (__builtin_expect((inst <= 1u) & (rc->base_instance == 0u), 1)) {
                    fnRencDr1(renc_u, selRencDr1, (MTLPrimitiveType)rc->primitive_type,
                              (NSUInteger)rc->vertex_start, (NSUInteger)rc->vertex_count);
                } else {
                    fnRencDrw(renc_u, selRencDrw, (MTLPrimitiveType)rc->primitive_type,
                              (NSUInteger)rc->vertex_start, (NSUInteger)rc->vertex_count,
                              (NSUInteger)(inst ? inst : 1u), (NSUInteger)rc->base_instance);
                }
                loc_draws++;
                break;
            }
            case DECK_MTL4_OP_RENDER_SET_BUFFER: {
                const DeckMTL4CmdSetBuffer *rc = (const DeckMTL4CmdSetBuffer *)rh;
                uint32_t idx = rc->index;
                uint32_t stg = (rc->stage == 1u) ? 1u : 0u;
                uint64_t base = rc->gpu_address;
                if (!base && rc->buffer_handle) {
                    DECK_MTL4_UNRETAINED id<MTLBuffer> buf = DECK_MTL4_HANDLE_OBJ(rc->buffer_handle);
                    base = [buf gpuAddress];
                }
                uint32_t bit = 1u << idx;
                arg_bases[stg][idx] = base;
                if (base) buf_base_v[stg] |= bit; else buf_base_v[stg] &= ~bit;
                uint64_t addr = base + rc->offset;
                if (dedup && (buf_addr_v[stg] & bit) && arg_addrs[stg][idx] == addr) {
                    loc_dedup++; break;
                }
                buf_addr_v[stg] |= bit;
                arg_addrs[stg][idx] = addr;
                fnArgAddr(arg_tbls[stg], selArgAddr, (MTLGPUAddress)addr, idx);
                loc_binds++;
                break;
            }
            case DECK_MTL4_OP_RENDER_SET_TEXTURE: {
                const DeckMTL4CmdSetTexture *rc = (const DeckMTL4CmdSetTexture *)rh;
                uint32_t idx = rc->index;
                uint32_t stg = (rc->stage == 1u) ? 1u : 0u;
                MTLResourceID rid = { rc->resource_id };
                if (!rid._impl && rc->texture_handle) {
                    DECK_MTL4_UNRETAINED id<MTLTexture> tex = DECK_MTL4_HANDLE_OBJ(rc->texture_handle);
                    rid = [tex gpuResourceID];
                }
                uint64_t tbit = 1ull << (idx & 63u);
                uint32_t tw = idx >> 6;
                if (dedup && (tex_v[stg][tw] & tbit) && arg_texs[stg][idx] == rid._impl) {
                    loc_dedup++; break;
                }
                tex_v[stg][tw] |= tbit;
                arg_texs[stg][idx] = rid._impl;
                fnArgTex(arg_tbls[stg], selArgTex, rid, idx);
                loc_binds++;
                break;
            }
            case DECK_MTL4_OP_RENDER_SET_SAMPLER: {
                const DeckMTL4CmdSetSampler *rc = (const DeckMTL4CmdSetSampler *)rh;
                uint32_t idx = rc->index;
                uint32_t stg = (rc->stage == 1u) ? 1u : 0u;
                MTLResourceID rid = { rc->resource_id };
                if (!rid._impl && rc->sampler_handle) {
                    DECK_MTL4_UNRETAINED id<MTLSamplerState> smp = DECK_MTL4_HANDLE_OBJ(rc->sampler_handle);
                    rid = [smp gpuResourceID];
                }
                uint16_t sbit = (uint16_t)(1u << idx);
                if (dedup && (smp_v[stg] & sbit) && arg_smps[stg][idx] == rid._impl) {
                    loc_dedup++; break;
                }
                smp_v[stg] |= sbit;
                arg_smps[stg][idx] = rid._impl;
                fnArgSmp(arg_tbls[stg], selArgSmp, rid, idx);
                loc_binds++;
                break;
            }
            case DECK_MTL4_OP_RENDER_DRAW_INDEXED: {
                const DeckMTL4CmdDrawIndexed *rc = (const DeckMTL4CmdDrawIndexed *)rh;
                MTLGPUAddress ib_addr = rc->index_gpu_address + rc->index_buffer_offset;
                NSUInteger ib_len = (NSUInteger)rc->index_buffer_length;
                if (rc->index_buffer_handle && (!rc->index_gpu_address || !ib_len)) {
                    DECK_MTL4_UNRETAINED id<MTLBuffer> ib = DECK_MTL4_HANDLE_OBJ(rc->index_buffer_handle);
                    if (!rc->index_gpu_address) ib_addr = [ib gpuAddress] + rc->index_buffer_offset;
                    if (!ib_len && [ib length] > rc->index_buffer_offset)
                        ib_len = (NSUInteger)([ib length] - rc->index_buffer_offset);
                }
                NSUInteger align_mask = (rc->index_type == MTLIndexTypeUInt32) ? 3u : 1u;
                ib_len &= ~align_mask;
                fnRencIdx(renc_u, selRencIdx, (MTLPrimitiveType)rc->primitive_type,
                          (NSUInteger)rc->index_count, (MTLIndexType)rc->index_type,
                          ib_addr, ib_len,
                          (NSUInteger)(rc->instance_count ? rc->instance_count : 1u),
                          (NSInteger)rc->base_vertex, (NSUInteger)rc->base_instance);
                loc_draws++;
                break;
            }
            case DECK_MTL4_OP_RENDER_DRAW_INDIRECT: {
                const DeckMTL4CmdDrawIndirect *rc = (const DeckMTL4CmdDrawIndirect *)rh;
                MTLGPUAddress addr = rc->indirect_gpu_address + rc->indirect_offset;
                if (!rc->indirect_gpu_address && rc->indirect_buffer_handle) {
                    DECK_MTL4_UNRETAINED id<MTLBuffer> b = DECK_MTL4_HANDLE_OBJ(rc->indirect_buffer_handle);
                    addr = [b gpuAddress] + rc->indirect_offset;
                }
                fnRencDrwInd(renc_u, selRencDrwInd, (MTLPrimitiveType)rc->primitive_type, addr);
                loc_draws++;
                loc_ind_draws++;
                break;
            }
            case DECK_MTL4_OP_RENDER_DRAW_INDEXED_IND: {
                const DeckMTL4CmdDrawIndexedIndirect *rc = (const DeckMTL4CmdDrawIndexedIndirect *)rh;
                MTLGPUAddress ib_addr = rc->index_gpu_address + rc->index_buffer_offset;
                NSUInteger ib_len = (NSUInteger)rc->index_buffer_length;
                if (rc->index_buffer_handle && (!rc->index_gpu_address || !ib_len)) {
                    DECK_MTL4_UNRETAINED id<MTLBuffer> ib = DECK_MTL4_HANDLE_OBJ(rc->index_buffer_handle);
                    if (!rc->index_gpu_address) ib_addr = [ib gpuAddress] + rc->index_buffer_offset;
                    if (!ib_len && [ib length] > rc->index_buffer_offset)
                        ib_len = (NSUInteger)([ib length] - rc->index_buffer_offset);
                }
                NSUInteger align_mask = (rc->index_type == MTLIndexTypeUInt32) ? 3u : 1u;
                ib_len &= ~align_mask;
                MTLGPUAddress ind_addr = rc->indirect_gpu_address + rc->indirect_offset;
                if (!rc->indirect_gpu_address && rc->indirect_buffer_handle) {
                    DECK_MTL4_UNRETAINED id<MTLBuffer> b = DECK_MTL4_HANDLE_OBJ(rc->indirect_buffer_handle);
                    ind_addr = [b gpuAddress] + rc->indirect_offset;
                }
                fnRencIdxInd(renc_u, selRencIdxInd, (MTLPrimitiveType)rc->primitive_type,
                             (MTLIndexType)rc->index_type, ib_addr, ib_len, ind_addr);
                loc_draws++;
                loc_ind_draws++;
                break;
            }
            case DECK_MTL4_OP_RENDER_SET_VIEWPORT: {
                const DeckMTL4CmdViewport *rc = (const DeckMTL4CmdViewport *)rh;
                if (dedup && has_vp &&
                    cur_vp[0] == rc->origin_x && cur_vp[1] == rc->origin_y &&
                    cur_vp[2] == rc->width    && cur_vp[3] == rc->height &&
                    cur_vp[4] == rc->znear    && cur_vp[5] == rc->zfar) {
                    loc_dedup++; break;
                }
                cur_vp[0] = rc->origin_x; cur_vp[1] = rc->origin_y;
                cur_vp[2] = rc->width;    cur_vp[3] = rc->height;
                cur_vp[4] = rc->znear;    cur_vp[5] = rc->zfar;
                has_vp = 1;
                MTLViewport vp = { rc->origin_x, rc->origin_y, rc->width, rc->height, rc->znear, rc->zfar };
                fnRencVp(renc_u, selRencVp, vp);
                break;
            }
            case DECK_MTL4_OP_RENDER_SET_SCISSOR: {
                const DeckMTL4CmdScissor *rc = (const DeckMTL4CmdScissor *)rh;
                if (dedup && has_sc &&
                    cur_sc[0] == rc->x && cur_sc[1] == rc->y &&
                    cur_sc[2] == rc->width && cur_sc[3] == rc->height) {
                    loc_dedup++; break;
                }
                cur_sc[0] = rc->x; cur_sc[1] = rc->y; cur_sc[2] = rc->width; cur_sc[3] = rc->height;
                has_sc = 1;
                MTLScissorRect sc = { (NSUInteger)rc->x, (NSUInteger)rc->y, (NSUInteger)rc->width, (NSUInteger)rc->height };
                fnRencSc(renc_u, selRencSc, sc);
                break;
            }
            case DECK_MTL4_OP_RENDER_SET_RASTERIZER: {
                const DeckMTL4CmdRasterizer *rc = (const DeckMTL4CmdRasterizer *)rh;
                if (dedup && has_rast &&
                    cur_rast.fill_mode == rc->fill_mode && cur_rast.cull_mode == rc->cull_mode &&
                    cur_rast.depth_clip_mode == rc->depth_clip_mode && cur_rast.winding == rc->winding &&
                    cur_rast.depth_bias == rc->depth_bias && cur_rast.slope_scale == rc->slope_scale &&
                    cur_rast.depth_bias_clamp == rc->depth_bias_clamp) {
                    loc_dedup++; break;
                }
                if (!has_rast || cur_rast.fill_mode != rc->fill_mode) [renc_u setTriangleFillMode:(MTLTriangleFillMode)rc->fill_mode];
                if (!has_rast || cur_rast.cull_mode != rc->cull_mode) [renc_u setCullMode:(MTLCullMode)rc->cull_mode];
                if (!has_rast || cur_rast.depth_clip_mode != rc->depth_clip_mode) [renc_u setDepthClipMode:(MTLDepthClipMode)rc->depth_clip_mode];
                if (!has_rast || cur_rast.depth_bias != rc->depth_bias || cur_rast.slope_scale != rc->slope_scale || cur_rast.depth_bias_clamp != rc->depth_bias_clamp)
                    [renc_u setDepthBias:rc->depth_bias slopeScale:rc->slope_scale clamp:rc->depth_bias_clamp];
                if (!has_rast || cur_rast.winding != rc->winding) [renc_u setFrontFacingWinding:(MTLWinding)rc->winding];
                cur_rast = *rc; has_rast = 1;
                break;
            }
            case DECK_MTL4_OP_RENDER_SET_DSSO: {
                const DeckMTL4CmdDSSO *rc = (const DeckMTL4CmdDSSO *)rh;
                int did = 0;
                if (!dedup || !has_dsso || cur_dsso != rc->dsso) {
                    fnRencDsso(renc_u, selRencDsso, DECK_MTL4_HANDLE_OBJ(rc->dsso));
                    cur_dsso = rc->dsso; has_dsso = 1; did = 1;
                }
                if (rc->set_stencil_ref && (!dedup || !has_stref || cur_stref != rc->stencil_ref)) {
                    fnRencStRef(renc_u, selRencStRef, rc->stencil_ref);
                    cur_stref = rc->stencil_ref; has_stref = 1; did = 1;
                }
                if (!did) loc_dedup++;
                break;
            }
            case DECK_MTL4_OP_RENDER_SET_BLEND_COLOR: {
                const DeckMTL4CmdBlendColor *rc = (const DeckMTL4CmdBlendColor *)rh;
                int did = 0;
                if (!dedup || !has_blend || cur_blend[0] != rc->r || cur_blend[1] != rc->g ||
                    cur_blend[2] != rc->b || cur_blend[3] != rc->a) {
                    [renc_u setBlendColorRed:rc->r green:rc->g blue:rc->b alpha:rc->a];
                    cur_blend[0] = rc->r; cur_blend[1] = rc->g; cur_blend[2] = rc->b; cur_blend[3] = rc->a;
                    has_blend = 1; did = 1;
                }
                if (rc->set_stencil_ref && (!dedup || !has_stref || cur_stref != rc->stencil_ref)) {
                    fnRencStRef(renc_u, selRencStRef, rc->stencil_ref);
                    cur_stref = rc->stencil_ref; has_stref = 1; did = 1;
                }
                if (!did) loc_dedup++;
                break;
            }
            default:
                break;
            }
            p += rsz;
        }

        if (tid == ctx->num_threads - 1u && ctx->end_cmd && ctx->end_cmd->prod_after_stages) {
            deck_mtl4_queue_barrier(renc_u, 1, ctx->end_cmd->prod_after_stages,
                                    ctx->end_cmd->prod_before_queue_stages ? ctx->end_cmd->prod_before_queue_stages : DECK_MTL4_STAGE_ALL,
                                    ctx->end_cmd->prod_visibility ? ctx->end_cmd->prod_visibility : DECK_MTL4_VIS_DEVICE);
        }
        [renc endEncoding];
        [cb endCommandBuffer];

        wout->draws = loc_draws;
        wout->ind_draws = loc_ind_draws;
        wout->binds = loc_binds;
        wout->dedup = loc_dedup;
    }
}

/* Returns -1 if not eligible for parallel split (caller runs normal single-pass),
 * 1 if executed & committed on Metal 4 in parallel, or 0 on fatal error.
 * Called with q->lock HELD; unlocks q->lock on return != -1. */
static API_AVAILABLE(ios(26.0), macos(26.0))
int deck_mtl4_try_parallel_render_locked(DeckMTL4Queue *q, DeckMTL4BatchReq *req, uint64_t t_cpu0) {
    const uint8_t *const cmds = (const uint8_t *)(uintptr_t)req->cmds_ptr;
    const uint64_t cmds_bytes = req->cmds_bytes;
    if (cmds_bytes < DECK_MTL4_PAR_MIN_BYTES || q->slot_count < 4u || !q->imp.renc_cls)
        return -1;
    if (req->flags & (DECK_MTL4_BATCH_FLAG_ROUND_ROBIN | DECK_MTL4_BATCH_FLAG_AUTO_RESIDENCY | DECK_MTL4_BATCH_FLAG_NO_PARALLEL))
        return -1;
    if (cmds_bytes < sizeof(DeckMTL4CmdBeginRenderPass) + sizeof(DeckMTL4CmdEndPass))
        return -1;

    const DeckMTL4CmdHeader *h0 = (const DeckMTL4CmdHeader *)cmds;
    if (h0->op != DECK_MTL4_OP_BEGIN_RENDER_PASS || h0->size < sizeof(DeckMTL4CmdBeginRenderPass) ||
        (h0->size & 7u) != 0 || h0->size > cmds_bytes)
        return -1;
    const DeckMTL4CmdBeginRenderPass *rp = (const DeckMTL4CmdBeginRenderPass *)h0;
    if (rp->visibility_buffer != 0)
        return -1;
    int has_resolve = 0;
    for (int i = 0; i < 8; i++) {
        if (rp->colors[i].texture && rp->colors[i].store_action == MTLStoreActionUnknown) return -1;
        if (rp->colors[i].resolve_texture) has_resolve = 1;
    }
    if ((rp->depth.texture && rp->depth.store_action == MTLStoreActionUnknown) ||
        (rp->stencil.texture && rp->stencil.store_action == MTLStoreActionUnknown))
        return -1;
    if (rp->depth.resolve_texture || rp->stencil.resolve_texture) has_resolve = 1;

    const uint32_t K = (q->slot_count >= 8u) ? DECK_MTL4_PAR_MAX_THREADS : 2u;
    const uint8_t *const body0 = cmds + h0->size;
    const uint8_t *const end = cmds + cmds_bytes;
    const uint64_t body_len = (uint64_t)(end - body0);
    const uint8_t *targets[DECK_MTL4_PAR_MAX_THREADS];
    for (uint32_t t = 1; t < K; t++) targets[t] = body0 + (body_len * t) / K;

    DeckMTL4ParCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.imp = &q->imp;
    ctx.rp_cmd = rp;
    ctx.num_threads = K;
    ctx.dedup = (req->flags & DECK_MTL4_BATCH_FLAG_NO_DEDUP) == 0;
    ctx.prevalidated = (req->flags & DECK_MTL4_BATCH_FLAG_PREVALIDATED) != 0;
    ctx.seg_start[0] = body0;

    DeckMTL4ParSnap cur;
    memset(&cur, 0, sizeof(cur));
    uint32_t next_seg = 1u;
    uint32_t total_draws = 0;
    uint32_t tex_smp_ops = 0;
    const uint8_t *p = body0;
    const DeckMTL4CmdEndPass *end_cmd = NULL;

    while (p < end) {
        uint64_t rem = (uint64_t)(end - p);
        if (__builtin_expect(rem < sizeof(DeckMTL4CmdHeader), 0)) return -1;
        const DeckMTL4CmdHeader *h = (const DeckMTL4CmdHeader *)p;
        uint32_t sz = h->size;
        if (__builtin_expect(sz < sizeof(DeckMTL4CmdHeader) || (sz & 7u) != 0 || sz > rem, 0)) return -1;

        if (h->op == DECK_MTL4_OP_END_RENDER_PASS) {
            if (sz < sizeof(DeckMTL4CmdEndPass) || p + sz != end) return -1;
            end_cmd = (const DeckMTL4CmdEndPass *)h;
            break;
        }
        if (next_seg < K && p >= targets[next_seg]) {
            ctx.seg_end[next_seg - 1u] = p;
            ctx.seg_start[next_seg] = p;
            ctx.snaps[next_seg] = cur;
            next_seg++;
        }

        switch (h->op) {
        case DECK_MTL4_OP_NOP:
            break;
        case DECK_MTL4_OP_RENDER_SET_PSO: {
            if (sz < sizeof(DeckMTL4CmdSetPSO)) return -1;
            const DeckMTL4CmdSetPSO *c = (const DeckMTL4CmdSetPSO *)h;
            if (!c->pso) return -1;
            cur.pso = c->pso;
            break;
        }
        case DECK_MTL4_OP_RENDER_SET_BUFFER_OFFSET: {
            if (sz < sizeof(DeckMTL4CmdSetBufferOffset)) return -1;
            const DeckMTL4CmdSetBufferOffset *c = (const DeckMTL4CmdSetBufferOffset *)h;
            if (c->index >= DECK_MTL4_MAX_ARG_BUFFERS) return -1;
            uint32_t stg = (c->stage == 1u) ? 1u : 0u;
            uint32_t bit = 1u << c->index;
            if (cur.buf_base_v[stg] & bit) {
                cur.buf_addr[stg][c->index] = cur.buf_base[stg][c->index] + c->offset;
                cur.buf_addr_v[stg] |= bit;
            }
            break;
        }
        case DECK_MTL4_OP_RENDER_SET_BUFFER: {
            if (sz < sizeof(DeckMTL4CmdSetBuffer)) return -1;
            const DeckMTL4CmdSetBuffer *c = (const DeckMTL4CmdSetBuffer *)h;
            if (c->index >= DECK_MTL4_MAX_ARG_BUFFERS) return -1;
            uint32_t stg = (c->stage == 1u) ? 1u : 0u;
            uint64_t base = c->gpu_address;
            if (!base && c->buffer_handle) {
                DECK_MTL4_UNRETAINED id<MTLBuffer> buf = DECK_MTL4_HANDLE_OBJ(c->buffer_handle);
                base = [buf gpuAddress];
            }
            uint32_t bit = 1u << c->index;
            cur.buf_base[stg][c->index] = base;
            if (base) cur.buf_base_v[stg] |= bit; else cur.buf_base_v[stg] &= ~bit;
            cur.buf_addr[stg][c->index] = base + c->offset;
            cur.buf_addr_v[stg] |= bit;
            break;
        }
        case DECK_MTL4_OP_RENDER_SET_TEXTURE: {
            if (++tex_smp_ops > 64u) return -1;
            if (sz < sizeof(DeckMTL4CmdSetTexture)) return -1;
            const DeckMTL4CmdSetTexture *c = (const DeckMTL4CmdSetTexture *)h;
            if (c->index >= DECK_MTL4_MAX_ARG_TEXTURES) return -1;
            uint32_t stg = (c->stage == 1u) ? 1u : 0u;
            uint64_t rid = c->resource_id;
            if (!rid && c->texture_handle) {
                DECK_MTL4_UNRETAINED id<MTLTexture> tx = DECK_MTL4_HANDLE_OBJ(c->texture_handle);
                rid = [tx gpuResourceID]._impl;
            }
            cur.tex_id[stg][c->index] = rid;
            cur.tex_v[stg][c->index >> 6] |= (1ull << (c->index & 63u));
            break;
        }
        case DECK_MTL4_OP_RENDER_SET_SAMPLER: {
            if (++tex_smp_ops > 64u) return -1;
            if (sz < sizeof(DeckMTL4CmdSetSampler)) return -1;
            const DeckMTL4CmdSetSampler *c = (const DeckMTL4CmdSetSampler *)h;
            if (c->index >= DECK_MTL4_MAX_ARG_SAMPLERS) return -1;
            uint32_t stg = (c->stage == 1u) ? 1u : 0u;
            uint64_t rid = c->resource_id;
            if (!rid && c->sampler_handle) {
                DECK_MTL4_UNRETAINED id<MTLSamplerState> sm = DECK_MTL4_HANDLE_OBJ(c->sampler_handle);
                rid = [sm gpuResourceID]._impl;
                if (!ctx.prevalidated && !rid) return -1;
            }
            cur.smp_id[stg][c->index] = rid;
            cur.smp_v[stg] |= (uint16_t)(1u << c->index);
            break;
        }
        case DECK_MTL4_OP_RENDER_DRAW:
            if (sz < sizeof(DeckMTL4CmdDraw)) return -1;
            total_draws++;
            break;
        case DECK_MTL4_OP_RENDER_DRAW_INDEXED: {
            if (sz < sizeof(DeckMTL4CmdDrawIndexed)) return -1;
            const DeckMTL4CmdDrawIndexed *c = (const DeckMTL4CmdDrawIndexed *)h;
            if (!c->index_buffer_handle && !c->index_gpu_address) return -1;
            total_draws++;
            break;
        }
        case DECK_MTL4_OP_RENDER_DRAW_INDIRECT: {
            if (sz < sizeof(DeckMTL4CmdDrawIndirect)) return -1;
            const DeckMTL4CmdDrawIndirect *c = (const DeckMTL4CmdDrawIndirect *)h;
            if (!c->indirect_buffer_handle && !c->indirect_gpu_address) return -1;
            if ((c->indirect_offset & 3u) != 0) return -1;
            total_draws++;
            break;
        }
        case DECK_MTL4_OP_RENDER_DRAW_INDEXED_IND: {
            if (sz < sizeof(DeckMTL4CmdDrawIndexedIndirect)) return -1;
            const DeckMTL4CmdDrawIndexedIndirect *c = (const DeckMTL4CmdDrawIndexedIndirect *)h;
            if ((!c->index_buffer_handle && !c->index_gpu_address) ||
                (!c->indirect_buffer_handle && !c->indirect_gpu_address) ||
                (c->indirect_offset & 3u) != 0) return -1;
            total_draws++;
            break;
        }
        case DECK_MTL4_OP_RENDER_SET_VIEWPORT: {
            if (sz < sizeof(DeckMTL4CmdViewport)) return -1;
            const DeckMTL4CmdViewport *c = (const DeckMTL4CmdViewport *)h;
            cur.vp[0] = c->origin_x; cur.vp[1] = c->origin_y;
            cur.vp[2] = c->width;    cur.vp[3] = c->height;
            cur.vp[4] = c->znear;    cur.vp[5] = c->zfar;
            cur.has_vp = 1;
            break;
        }
        case DECK_MTL4_OP_RENDER_SET_SCISSOR: {
            if (sz < sizeof(DeckMTL4CmdScissor)) return -1;
            const DeckMTL4CmdScissor *c = (const DeckMTL4CmdScissor *)h;
            cur.sc[0] = c->x; cur.sc[1] = c->y; cur.sc[2] = c->width; cur.sc[3] = c->height;
            cur.has_sc = 1;
            break;
        }
        case DECK_MTL4_OP_RENDER_SET_RASTERIZER: {
            if (sz < sizeof(DeckMTL4CmdRasterizer)) return -1;
            cur.rast = *(const DeckMTL4CmdRasterizer *)h;
            cur.has_rast = 1;
            break;
        }
        case DECK_MTL4_OP_RENDER_SET_DSSO: {
            if (sz < sizeof(DeckMTL4CmdDSSO)) return -1;
            const DeckMTL4CmdDSSO *c = (const DeckMTL4CmdDSSO *)h;
            cur.dsso = c->dsso; cur.has_dsso = 1;
            if (c->set_stencil_ref) { cur.stref = c->stencil_ref; cur.has_stref = 1; }
            break;
        }
        case DECK_MTL4_OP_RENDER_SET_BLEND_COLOR: {
            if (sz < sizeof(DeckMTL4CmdBlendColor)) return -1;
            const DeckMTL4CmdBlendColor *c = (const DeckMTL4CmdBlendColor *)h;
            cur.blend[0] = c->r; cur.blend[1] = c->g; cur.blend[2] = c->b; cur.blend[3] = c->a;
            cur.has_blend = 1;
            if (c->set_stencil_ref) { cur.stref = c->stencil_ref; cur.has_stref = 1; }
            break;
        }
        default:
            return -1;
        }
        p += sz;
    }

    if (!end_cmd || next_seg != K || total_draws < DECK_MTL4_PAR_MIN_DRAWS)
        return -1;
    ctx.seg_end[K - 1u] = (const uint8_t *)end_cmd;
    ctx.end_cmd = end_cmd;

    /* Acquire K distinct slots from the allocator pool */
    uint32_t acquired = 0;
    for (uint32_t t = 0; t < K; t++) {
        uint32_t serr = 0;
        DeckMTL4Slot *s = deck_mtl4_acquire_slot_locked(q, req->flags, &serr);
        if (!s) {
            for (uint32_t j = 0; j < acquired; j++) ctx.slots[j]->in_flight_serial = 0;
            q->stats.batches_fallback++;
            q->stats.last_fallback_reason = serr;
            pthread_mutex_unlock(&q->lock);
            req->out_fallback_reason = serr;
            return 0;
        }
        s->in_flight_serial = UINT64_MAX; /* reserve so next pick is distinct */
        ctx.slots[acquired++] = s;
        deck_mtl4_populate_rp_desc(s, rp);
    }

    DeckMTL4ParCtx *ctx_ptr = &ctx;
    dispatch_apply(K, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        deck_mtl4_par_encode_worker(ctx_ptr, (uint32_t)tid);
    });

    uint32_t any_fail = 0, any_bad = 0;
    for (uint32_t t = 0; t < K; t++) {
        if (ctx.out[t].failed) { any_fail = ctx.out[t].failed; any_bad = ctx.out[t].bad_op; break; }
    }
    if (any_fail) {
        for (uint32_t t = 0; t < K; t++) {
            [(id<MTL4CommandAllocator>)DECK_MTL4_BORROW(ctx.slots[t]->allocator) reset];
            ctx.slots[t]->in_flight_serial = 0;
        }
        q->stats.batches_fallback++;
        q->stats.last_fallback_reason = any_fail;
        q->stats.last_unsupported_op = any_bad;
        pthread_mutex_unlock(&q->lock);
        req->out_fallback_reason = any_fail;
        req->out_unsupported_op = any_bad;
        return 0;
    }

    const int measure_gpu   = (req->flags & DECK_MTL4_BATCH_FLAG_MEASURE_GPU) != 0;
    const int wait_complete = (req->flags & DECK_MTL4_BATCH_FLAG_WAIT_COMPLETE) != 0;
    DECK_MTL4_UNRETAINED id<MTLSharedEvent> iev = DECK_MTL4_BORROW(q->internal_event);
    DECK_MTL4_UNRETAINED id<MTL4CommandQueue> m4q = DECK_MTL4_BORROW(q->queue);
    dispatch_semaphore_t fb_sem = nil;
    uint32_t fb_ring_idx = 0;
    uint64_t serial = 0;

    @autoreleasepool {
        if (req->wait_event_handle && req->wait_value) {
            [m4q waitForEvent:DECK_MTL4_HANDLE_OBJ(req->wait_event_handle) value:req->wait_value];
        }
        id<MTL4CommandBuffer> cb_arr[DECK_MTL4_PAR_MAX_THREADS];
        for (uint32_t t = 0; t < K; t++) cb_arr[t] = DECK_MTL4_BORROW(ctx.slots[t]->cmdbuf);
        serial = ++q->next_serial;
        if (measure_gpu) fb_sem = dispatch_semaphore_create(0);
        fb_ring_idx = deck_mtl4_commit_with_feedback_locked(
            q, m4q, cb_arr, K,
            req->signal_value, serial, req->wait_value, 1u,
            deck_mtl4_ev_signaled_safe(req->wait_event_handle), fb_sem);
        [m4q signalEvent:iev value:serial];
        for (uint32_t t = 0; t < K; t++) ctx.slots[t]->in_flight_serial = serial;
        q->next_slot += K;
        if (req->signal_event_handle && req->signal_value) {
            [m4q signalEvent:DECK_MTL4_HANDLE_OBJ(req->signal_event_handle) value:req->signal_value];
        }
    }

    q->stats.render_encoders++;
    if (rp->wait_queue_stages) q->stats.queue_barriers++;
    if (end_cmd->prod_after_stages) q->stats.queue_barriers++;
    if (has_resolve) q->stats.msaa_resolves++;
    for (uint32_t t = 0; t < K; t++) {
        q->stats.draw_calls       += ctx.out[t].draws;
        q->stats.indirect_draws   += ctx.out[t].ind_draws;
        q->stats.arg_table_binds  += ctx.out[t].binds;
        q->stats.state_dedup_hits += ctx.out[t].dedup;
    }
    q->stats.batches_submitted++;

    uint64_t t_cpu1 = deck_mtl4_now_ns();
    q->stats.total_cpu_encode_ns += (t_cpu1 - t_cpu0);
    pthread_mutex_unlock(&q->lock);

    req->out_completion_serial = serial;
    if (wait_complete || measure_gpu) {
        [iev waitUntilSignaledValue:serial timeoutMS:10000u];
        if (measure_gpu && fb_sem) {
            long waited = dispatch_semaphore_wait(fb_sem, dispatch_time(DISPATCH_TIME_NOW, 10LL * NSEC_PER_SEC));
            if (waited == 0 && q->fb) {
                os_unfair_lock_lock(&q->fb->ring_lock);
                const DeckMTL4SubmitTrace *e = &q->fb->ring[fb_ring_idx];
                if (e->internal_serial == serial && e->done) {
                    req->out_gpu_start_s = e->gpu_start_s;
                    req->out_gpu_end_s = e->gpu_end_s;
                }
                os_unfair_lock_unlock(&q->fb->ring_lock);
            }
        }
    }
    if (fb_sem) DECK_MTL4_LOCAL_RELEASE(fb_sem);
    return 1;
}

#endif /* __IPHONE_26_0 || __MAC_26_0 */

/* ---- Queue Lifecycle API ------------------------------------------------ */
static DeckMTL4Queue *deck_mtl4_queue_create(id<MTLDevice> device,
                                             id external_residency_set,
                                             uint32_t allocator_count,
                                             uint32_t scratch_bytes) {
    if (!deck_mtl4_available(device)) return NULL;
#if defined(__IPHONE_26_0) || defined(__MAC_26_0)
    if (@available(iOS 26.0, macOS 26.0, *)) {
        if (allocator_count < 2) allocator_count = DECK_MTL4_ALLOCATOR_SLOTS;
        if (allocator_count > DECK_MTL4_ALLOCATOR_SLOTS) allocator_count = DECK_MTL4_ALLOCATOR_SLOTS;
        if (scratch_bytes == 0) scratch_bytes = DECK_MTL4_SCRATCH_DEFAULT;
        if (scratch_bytes > DECK_MTL4_SCRATCH_MAX) scratch_bytes = DECK_MTL4_SCRATCH_MAX;

        DeckMTL4Queue *q = (DeckMTL4Queue *)calloc(1, sizeof(DeckMTL4Queue));
        if (!q) return NULL;
        q->magic = DECK_MTL4_QUEUE_MAGIC;
        pthread_mutex_init(&q->lock, NULL);
        pthread_mutex_init(&q->imp_lock, NULL);
        pthread_mutex_init(&q->bb_lock, NULL);
        q->device = DECK_MTL4_STORE_RETAIN(device);
        q->slot_count = allocator_count;
        q->next_prep_gen = 1u;
        q->fb = deck_mtl4_fb_create();
        if (!q->fb) {
            DECK_MTL4_RELEASE_PTR(q->device);
            pthread_mutex_destroy(&q->bb_lock);
            pthread_mutex_destroy(&q->imp_lock);
            pthread_mutex_destroy(&q->lock);
            free(q);
            return NULL;
        }

        @autoreleasepool {
            NSError *err = nil;
            MTL4CommandQueueDescriptor *qdesc = [[MTL4CommandQueueDescriptor alloc] init];
            qdesc.label = @"GLaDiOS.DeckMTL4Queue";
            /* Leave feedbackQueue = nil: MTL4CommandQueueDescriptor declares it
             * `assign` (non-retaining) yet dealloc releases it, causing libdispatch
             * over-release crashes; nil lets Metal manage its internal serial queue. */
            id<MTL4CommandQueue> mq = [device newMTL4CommandQueueWithDescriptor:qdesc error:&err];
            DECK_MTL4_LOCAL_RELEASE(qdesc);
            if (!mq) goto fail;
            q->queue = DECK_MTL4_STORE_RETAIN(mq);
            DECK_MTL4_LOCAL_RELEASE(mq);

            id<MTLSharedEvent> ev = [device newSharedEvent];
            if (!ev) goto fail;
            q->internal_event = DECK_MTL4_STORE_RETAIN(ev);
            DECK_MTL4_LOCAL_RELEASE(ev);

            MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
            rsd.label = @"GLaDiOS.DeckMTL4InternalResidency";
            rsd.initialCapacity = allocator_count + 64;
            id<MTLResidencySet> rset = [device newResidencySetWithDescriptor:rsd error:&err];
            DECK_MTL4_LOCAL_RELEASE(rsd);
            if (!rset) goto fail;
            q->internal_rset = DECK_MTL4_STORE_RETAIN(rset);
            DECK_MTL4_LOCAL_RELEASE(rset);

            MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor alloc] init];
            atd.maxBufferBindCount = DECK_MTL4_MAX_ARG_BUFFERS;
            atd.maxTextureBindCount = DECK_MTL4_MAX_ARG_TEXTURES;
            atd.maxSamplerStateBindCount = DECK_MTL4_MAX_ARG_SAMPLERS;
            atd.initializeBindings = NO;
            atd.supportAttributeStrides = NO;

            id<MTLResidencySet> irset = DECK_MTL4_BORROW(q->internal_rset);
            for (uint32_t i = 0; i < allocator_count; i++) {
                DeckMTL4Slot *s = &q->slots[i];
                MTL4CommandAllocatorDescriptor *ad = [[MTL4CommandAllocatorDescriptor alloc] init];
                ad.label = [NSString stringWithFormat:@"GLaDiOS.MTL4Alloc.%u", i];
                id<MTL4CommandAllocator> alloc = [device newCommandAllocatorWithDescriptor:ad error:&err];
                DECK_MTL4_LOCAL_RELEASE(ad);
                if (!alloc) { DECK_MTL4_LOCAL_RELEASE(atd); goto fail; }
                s->allocator = DECK_MTL4_STORE_RETAIN(alloc);
                DECK_MTL4_LOCAL_RELEASE(alloc);

                id<MTL4CommandBuffer> cb = [device newCommandBuffer];
                if (!cb) { DECK_MTL4_LOCAL_RELEASE(atd); goto fail; }
                s->cmdbuf = DECK_MTL4_STORE_RETAIN(cb);
                DECK_MTL4_LOCAL_RELEASE(cb);

                atd.label = [NSString stringWithFormat:@"GLaDiOS.MTL4ArgVS.%u", i];
                id<MTL4ArgumentTable> vt = [device newArgumentTableWithDescriptor:atd error:&err];
                atd.label = [NSString stringWithFormat:@"GLaDiOS.MTL4ArgFS.%u", i];
                id<MTL4ArgumentTable> ft = [device newArgumentTableWithDescriptor:atd error:&err];
                atd.label = [NSString stringWithFormat:@"GLaDiOS.MTL4ArgCS.%u", i];
                id<MTL4ArgumentTable> ct = [device newArgumentTableWithDescriptor:atd error:&err];
                if (!vt || !ft || !ct) {
                    if (vt) DECK_MTL4_LOCAL_RELEASE(vt);
                    if (ft) DECK_MTL4_LOCAL_RELEASE(ft);
                    if (ct) DECK_MTL4_LOCAL_RELEASE(ct);
                    DECK_MTL4_LOCAL_RELEASE(atd);
                    goto fail;
                }
                s->vs_arg_table = DECK_MTL4_STORE_RETAIN(vt);
                s->fs_arg_table = DECK_MTL4_STORE_RETAIN(ft);
                s->cs_arg_table = DECK_MTL4_STORE_RETAIN(ct);
                DECK_MTL4_LOCAL_RELEASE(vt);
                DECK_MTL4_LOCAL_RELEASE(ft);
                DECK_MTL4_LOCAL_RELEASE(ct);

                MTL4RenderPassDescriptor *rpd = [[MTL4RenderPassDescriptor alloc] init];
                if (!rpd) { DECK_MTL4_LOCAL_RELEASE(atd); goto fail; }
                s->rp_desc = DECK_MTL4_STORE_RETAIN(rpd);
                s->rp_dirty_colors = 0xFFu;
                s->rp_dirty_depth = 1u;
                s->rp_dirty_stencil = 1u;
                s->rp_dirty_dims = 1u;
                s->rp_dirty_vis = 1u;
                DECK_MTL4_LOCAL_RELEASE(rpd);

                id<MTLBuffer> sb = [device newBufferWithLength:scratch_bytes options:MTLResourceStorageModeShared];
                if (!sb) { DECK_MTL4_LOCAL_RELEASE(atd); goto fail; }
                s->scratch_buf = DECK_MTL4_STORE_RETAIN(sb);
                s->scratch_cpu = (uint8_t *)[sb contents];
                s->scratch_gpu = [sb gpuAddress];
                s->scratch_cap = scratch_bytes;
                [irset addAllocation:sb];
                DECK_MTL4_LOCAL_RELEASE(sb);
            }
            DECK_MTL4_LOCAL_RELEASE(atd);
            deck_mtl4_cache_arg_imps(q, DECK_MTL4_BORROW(q->slots[0].vs_arg_table));

            [irset commit];
            [irset requestResidency];
            id<MTL4CommandQueue> m4q = DECK_MTL4_BORROW(q->queue);
            [m4q addResidencySet:irset];

            if (external_residency_set) {
                id<MTLResidencySet> ers = (id<MTLResidencySet>)external_residency_set;
                [m4q addResidencySet:ers];
                q->ext_rsets[q->ext_rset_count++] = DECK_MTL4_STORE_RETAIN(ers);
            }
        }
        return q;

    fail:
        for (uint32_t i = 0; i < allocator_count; i++) {
            DECK_MTL4_RELEASE_PTR(q->slots[i].scratch_buf);
            DECK_MTL4_RELEASE_PTR(q->slots[i].rp_desc);
            DECK_MTL4_RELEASE_PTR(q->slots[i].cs_arg_table);
            DECK_MTL4_RELEASE_PTR(q->slots[i].fs_arg_table);
            DECK_MTL4_RELEASE_PTR(q->slots[i].vs_arg_table);
            DECK_MTL4_RELEASE_PTR(q->slots[i].cmdbuf);
            DECK_MTL4_RELEASE_PTR(q->slots[i].allocator);
        }
        DECK_MTL4_RELEASE_PTR(q->internal_rset);
        DECK_MTL4_RELEASE_PTR(q->internal_event);
        DECK_MTL4_RELEASE_PTR(q->queue);
        deck_mtl4_fb_release(q->fb);
        q->fb = NULL;
        DECK_MTL4_RELEASE_PTR(q->device);
        pthread_mutex_destroy(&q->bb_lock);
        pthread_mutex_destroy(&q->imp_lock);
        pthread_mutex_destroy(&q->lock);
        free(q);
        return NULL;
    }
#endif
    (void)external_residency_set;
    (void)allocator_count;
    (void)scratch_bytes;
    return NULL;
}

static int deck_mtl4_queue_wait_serial(DeckMTL4Queue *q, uint64_t serial, uint32_t timeout_ms) {
    if (!q || q->magic != DECK_MTL4_QUEUE_MAGIC) return 0;
#if defined(__IPHONE_26_0) || defined(__MAC_26_0)
    if (@available(iOS 26.0, macOS 26.0, *)) {
        pthread_mutex_lock(&q->lock);
        uint64_t target = serial ? serial : q->next_serial;
        id<MTLSharedEvent> ev = DECK_MTL4_BORROW(q->internal_event);
        pthread_mutex_unlock(&q->lock);
        if (target == 0) return 1;
        if ([ev signaledValue] >= target) return 1;
        return [ev waitUntilSignaledValue:target timeoutMS:timeout_ms ? timeout_ms : 10000u] ? 1 : 0;
    }
#endif
    (void)serial;
    (void)timeout_ms;
    return 0;
}

static DECK_MTL4_UNUSED int deck_mtl4_queue_wait_idle(DeckMTL4Queue *q, uint32_t timeout_ms) {
    return deck_mtl4_queue_wait_serial(q, 0, timeout_ms);
}

/* Wait for in-flight GPU work and async MTL4CommitFeedback blocks so final
 * counters are settled before retiring a detached queue's telemetry. */
static DECK_MTL4_UNUSED int deck_mtl4_queue_drain_feedback(DeckMTL4Queue *q, uint32_t gpu_timeout_ms, uint32_t fb_timeout_ms) {
    if (!q || q->magic != DECK_MTL4_QUEUE_MAGIC) return 0;
    int idle_ok = deck_mtl4_queue_wait_idle(q, gpu_timeout_ms ? gpu_timeout_ms : 10000u);
    uint32_t ref = 1u;
    if (q->fb) {
        uint64_t wait_limit_ns = (uint64_t)(fb_timeout_ms ? fb_timeout_ms : 2000u) * 1000000ull;
        uint64_t t0 = deck_mtl4_now_ns();
        for (;;) {
            ref = atomic_load_explicit(&q->fb->refcount, memory_order_acquire);
            if (ref <= 1u) break;
            if ((deck_mtl4_now_ns() - t0) >= wait_limit_ns) break;
            usleep(1000u);
        }
    }
    if (!idle_ok || ref > 1u) {
        fprintf(stderr, "[mtl4-destroy-timeout] idle_ok=%d fb_ref=%u\n", idle_ok, ref);
        return 0;
    }
    return 1;
}

static DECK_MTL4_UNUSED int deck_mtl4_queue_add_residency_set(DeckMTL4Queue *q, id residency_set) {
    if (!q || q->magic != DECK_MTL4_QUEUE_MAGIC || !residency_set) return 0;
#if defined(__IPHONE_26_0) || defined(__MAC_26_0)
    if (@available(iOS 26.0, macOS 26.0, *)) {
        pthread_mutex_lock(&q->lock);
        id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set;
        for (uint32_t i = 0; i < q->ext_rset_count; i++) {
            if (DECK_MTL4_BORROW(q->ext_rsets[i]) == rset) {
                pthread_mutex_unlock(&q->lock);
                return 1;
            }
        }
        if (q->ext_rset_count >= DECK_MTL4_MAX_EXT_RESSETS) {
            pthread_mutex_unlock(&q->lock);
            return 0;
        }
        id<MTL4CommandQueue> m4q = DECK_MTL4_BORROW(q->queue);
        [m4q addResidencySet:rset];
        q->ext_rsets[q->ext_rset_count++] = DECK_MTL4_STORE_RETAIN(rset);
        pthread_mutex_unlock(&q->lock);
        return 1;
    }
#endif
    return 0;
}

static DECK_MTL4_UNUSED int deck_mtl4_queue_remove_residency_set(DeckMTL4Queue *q, id residency_set) {
    if (!q || q->magic != DECK_MTL4_QUEUE_MAGIC || !residency_set) return 0;
#if defined(__IPHONE_26_0) || defined(__MAC_26_0)
    if (@available(iOS 26.0, macOS 26.0, *)) {
        pthread_mutex_lock(&q->lock);
        id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set;
        for (uint32_t i = 0; i < q->ext_rset_count; i++) {
            if (DECK_MTL4_BORROW(q->ext_rsets[i]) == rset) {
                id<MTL4CommandQueue> m4q = DECK_MTL4_BORROW(q->queue);
                [m4q removeResidencySet:rset];
                DECK_MTL4_RELEASE_PTR(q->ext_rsets[i]);
                q->ext_rsets[i] = q->ext_rsets[--q->ext_rset_count];
                q->ext_rsets[q->ext_rset_count] = NULL;
                pthread_mutex_unlock(&q->lock);
                return 1;
            }
        }
        pthread_mutex_unlock(&q->lock);
        return 1;
    }
#endif
    return 0;
}

static void deck_mtl4_queue_destroy(DeckMTL4Queue *q) {
    if (!q || q->magic != DECK_MTL4_QUEUE_MAGIC) return;
    deck_mtl4_queue_wait_idle(q, 10000u);
#if defined(__IPHONE_26_0) || defined(__MAC_26_0)
    if (@available(iOS 26.0, macOS 26.0, *)) {
        @autoreleasepool {
            pthread_mutex_lock(&q->lock);
            id<MTL4CommandQueue> m4q = DECK_MTL4_BORROW(q->queue);
            for (uint32_t i = 0; i < q->ext_rset_count; i++) {
                if (q->ext_rsets[i]) {
                    [m4q removeResidencySet:DECK_MTL4_BORROW(q->ext_rsets[i])];
                    DECK_MTL4_RELEASE_PTR(q->ext_rsets[i]);
                }
            }
            if (q->internal_rset) {
                id<MTLResidencySet> irset = DECK_MTL4_BORROW(q->internal_rset);
                [m4q removeResidencySet:irset];
                [irset endResidency];
            }
            for (uint32_t i = 0; i < DECK_MTL4_MAX_PREPARED; i++) {
                if (q->prepared[i].gen) {
                    uint32_t sidx = q->prepared[i].slot_idx;
                    if (sidx < q->slot_count && q->slots[sidx].allocator) {
                        [(id<MTL4CommandAllocator>)DECK_MTL4_BORROW(q->slots[sidx].allocator) reset];
                        q->slots[sidx].in_flight_serial = 0;
                    }
                    memset(&q->prepared[i], 0, sizeof(q->prepared[i]));
                }
            }
            for (uint32_t i = 0; i < DECK_MTL4_FX_CACHE_SLOTS; i++) {
                DECK_MTL4_RELEASE_PTR(q->fx_cache[i].scaler);
                memset(&q->fx_cache[i], 0, sizeof(q->fx_cache[i]));
            }
            DECK_MTL4_RELEASE_PTR(q->fx_compiler);
            for (uint32_t i = 0; i < q->slot_count; i++) {
                DECK_MTL4_RELEASE_PTR(q->slots[i].scratch_buf);
                DECK_MTL4_RELEASE_PTR(q->slots[i].rp_desc);
                DECK_MTL4_RELEASE_PTR(q->slots[i].cs_arg_table);
                DECK_MTL4_RELEASE_PTR(q->slots[i].fs_arg_table);
                DECK_MTL4_RELEASE_PTR(q->slots[i].vs_arg_table);
                DECK_MTL4_RELEASE_PTR(q->slots[i].cmdbuf);
                DECK_MTL4_RELEASE_PTR(q->slots[i].allocator);
            }
            DECK_MTL4_RELEASE_PTR(q->internal_rset);
            DECK_MTL4_RELEASE_PTR(q->internal_event);
            DECK_MTL4_RELEASE_PTR(q->queue);
            DECK_MTL4_RELEASE_PTR(q->device);
            q->magic = 0;
            pthread_mutex_unlock(&q->lock);
        }
    }
#endif
    deck_mtl4_fb_release(q->fb);
    q->fb = NULL;
    pthread_mutex_lock(&q->bb_lock);
    for (uint32_t i = 0; i < DECK_MTL4_BB_POOL_SIZE; i++) {
        if (q->bb_pool[i].buf) {
            free(q->bb_pool[i].buf);
            q->bb_pool[i].buf = NULL;
            q->bb_pool[i].cap = 0;
        }
    }
    pthread_mutex_unlock(&q->bb_lock);
    pthread_mutex_destroy(&q->bb_lock);
    pthread_mutex_destroy(&q->imp_lock);
    pthread_mutex_destroy(&q->lock);
    free(q);
}

static DECK_MTL4_UNUSED void deck_mtl4_queue_trim_pools(DeckMTL4Queue *q) {
    if (!q || q->magic != DECK_MTL4_QUEUE_MAGIC) return;
    pthread_mutex_lock(&q->bb_lock);
    for (uint32_t i = 0; i < DECK_MTL4_BB_POOL_SIZE; i++) {
        if (!q->bb_pool[i].in_use && q->bb_pool[i].buf) {
            free(q->bb_pool[i].buf);
            q->bb_pool[i].buf = NULL;
            q->bb_pool[i].cap = 0;
        }
    }
    pthread_mutex_unlock(&q->bb_lock);
}

static void deck_mtl4_queue_get_stats(DeckMTL4Queue *q, DeckMTL4Stats *out) {
    if (!q || q->magic != DECK_MTL4_QUEUE_MAGIC || !out) return;
    pthread_mutex_lock(&q->lock);
    *out = q->stats;
    if (q->fb) out->total_gpu_ns = atomic_load_explicit(&q->fb->total_gpu_ns, memory_order_relaxed);
    pthread_mutex_unlock(&q->lock);
}

static void deck_mtl4_queue_reset_stats(DeckMTL4Queue *q) {
    if (!q || q->magic != DECK_MTL4_QUEUE_MAGIC) return;
    pthread_mutex_lock(&q->lock);
    memset(&q->stats, 0, sizeof(q->stats));
    if (q->fb) {
        atomic_store_explicit(&q->fb->batches_completed, 0ull, memory_order_relaxed);
        atomic_store_explicit(&q->fb->batches_gpu_errors, 0ull, memory_order_relaxed);
        atomic_store_explicit(&q->fb->batches_gpu_timeouts, 0ull, memory_order_relaxed);
        atomic_store_explicit(&q->fb->batches_gpu_revoked, 0ull, memory_order_relaxed);
        atomic_store_explicit(&q->fb->batches_gpu_timed, 0ull, memory_order_relaxed);
        atomic_store_explicit(&q->fb->batches_silent_stalls, 0ull, memory_order_relaxed);
        atomic_store_explicit(&q->fb->total_gpu_ns, 0ull, memory_order_relaxed);
    }
    pthread_mutex_unlock(&q->lock);
}

/* ---- Pre-flight Validator (slow-path / scratch-growth / explicit probe) - */
#if defined(__IPHONE_26_0) || defined(__MAC_26_0)
static DECK_MTL4_UNUSED API_AVAILABLE(ios(26.0), macos(26.0))
uint32_t deck_mtl4_validate_batch(const uint8_t *cmds,
                                  uint64_t cmds_bytes,
                                  uint32_t *out_scratch_need,
                                  uint32_t *out_bad_op) {
    uint64_t off = 0;
    uint32_t scratch_need = 0;
    *out_scratch_need = 0;
    *out_bad_op = 0;
    if (!cmds || cmds_bytes == 0) return DECK_MTL4_FB_INVALID_ARGS;

    while (off < cmds_bytes) {
        if (cmds_bytes - off < sizeof(DeckMTL4CmdHeader))
            return DECK_MTL4_FB_INVALID_ARGS;
        const DeckMTL4CmdHeader *h = (const DeckMTL4CmdHeader *)(cmds + off);
        if (h->size < sizeof(DeckMTL4CmdHeader) || (h->size & 7u) != 0 || h->size > cmds_bytes - off)
            return DECK_MTL4_FB_INVALID_ARGS;

        switch (h->op) {
        case DECK_MTL4_OP_NOP:
            break;
        case DECK_MTL4_OP_BEGIN_RENDER_PASS: {
            if (h->size < sizeof(DeckMTL4CmdBeginRenderPass)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdBeginRenderPass *c = (const DeckMTL4CmdBeginRenderPass *)h;
            for (int i = 0; i < 8; i++) {
                if (c->colors[i].texture && c->colors[i].store_action == MTLStoreActionUnknown) {
                    *out_bad_op = h->op;
                    return DECK_MTL4_FB_STORE_UNKNOWN;
                }
            }
            if ((c->depth.texture && c->depth.store_action == MTLStoreActionUnknown) ||
                (c->stencil.texture && c->stencil.store_action == MTLStoreActionUnknown)) {
                *out_bad_op = h->op;
                return DECK_MTL4_FB_STORE_UNKNOWN;
            }
            break;
        }
        case DECK_MTL4_OP_END_RENDER_PASS:
        case DECK_MTL4_OP_END_COMPUTE_PASS:
            if (h->size < sizeof(DeckMTL4CmdEndPass)) return DECK_MTL4_FB_INVALID_ARGS;
            break;
        case DECK_MTL4_OP_RENDER_SET_PSO:
        case DECK_MTL4_OP_COMPUTE_SET_PSO: {
            if (h->size < sizeof(DeckMTL4CmdSetPSO)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdSetPSO *c = (const DeckMTL4CmdSetPSO *)h;
            if (!c->pso) { *out_bad_op = h->op; return DECK_MTL4_FB_INVALID_RESOURCE; }
            break;
        }
        case DECK_MTL4_OP_RENDER_SET_VIEWPORT:
            if (h->size < sizeof(DeckMTL4CmdViewport)) return DECK_MTL4_FB_INVALID_ARGS;
            break;
        case DECK_MTL4_OP_RENDER_SET_VIEWPORTS: {
            if (h->size < sizeof(DeckMTL4CmdViewports)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdViewports *c = (const DeckMTL4CmdViewports *)h;
            if (!c->count || h->size < sizeof(*c) + (uint64_t)c->count * sizeof(MTLViewport))
                return DECK_MTL4_FB_INVALID_ARGS;
            break;
        }
        case DECK_MTL4_OP_RENDER_SET_SCISSOR:
            if (h->size < sizeof(DeckMTL4CmdScissor)) return DECK_MTL4_FB_INVALID_ARGS;
            break;
        case DECK_MTL4_OP_RENDER_SET_SCISSORS: {
            if (h->size < sizeof(DeckMTL4CmdScissors)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdScissors *c = (const DeckMTL4CmdScissors *)h;
            if (!c->count || h->size < sizeof(*c) + (uint64_t)c->count * sizeof(MTLScissorRect))
                return DECK_MTL4_FB_INVALID_ARGS;
            break;
        }
        case DECK_MTL4_OP_RENDER_SET_RASTERIZER:
            if (h->size < sizeof(DeckMTL4CmdRasterizer)) return DECK_MTL4_FB_INVALID_ARGS;
            break;
        case DECK_MTL4_OP_RENDER_SET_DSSO:
            if (h->size < sizeof(DeckMTL4CmdDSSO)) return DECK_MTL4_FB_INVALID_ARGS;
            break;
        case DECK_MTL4_OP_RENDER_SET_BLEND_COLOR:
            if (h->size < sizeof(DeckMTL4CmdBlendColor)) return DECK_MTL4_FB_INVALID_ARGS;
            break;
        case DECK_MTL4_OP_RENDER_SET_VISIBILITY:
            if (h->size < sizeof(DeckMTL4CmdVisibility)) return DECK_MTL4_FB_INVALID_ARGS;
            break;
        case DECK_MTL4_OP_RENDER_SET_BUFFER:
        case DECK_MTL4_OP_COMPUTE_SET_BUFFER: {
            if (h->size < sizeof(DeckMTL4CmdSetBuffer)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdSetBuffer *c = (const DeckMTL4CmdSetBuffer *)h;
            if (c->index >= DECK_MTL4_MAX_ARG_BUFFERS) {
                *out_bad_op = h->op;
                return DECK_MTL4_FB_BIND_OUT_OF_RANGE;
            }
            break;
        }
        case DECK_MTL4_OP_RENDER_SET_BUFFER_OFFSET:
        case DECK_MTL4_OP_COMPUTE_SET_BUFFER_OFFSET: {
            if (h->size < sizeof(DeckMTL4CmdSetBufferOffset)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdSetBufferOffset *c = (const DeckMTL4CmdSetBufferOffset *)h;
            if (c->index >= DECK_MTL4_MAX_ARG_BUFFERS) {
                *out_bad_op = h->op;
                return DECK_MTL4_FB_BIND_OUT_OF_RANGE;
            }
            break;
        }
        case DECK_MTL4_OP_RENDER_SET_BYTES:
        case DECK_MTL4_OP_COMPUTE_SET_BYTES: {
            if (h->size < sizeof(DeckMTL4CmdSetBytes)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdSetBytes *c = (const DeckMTL4CmdSetBytes *)h;
            if (c->index >= DECK_MTL4_MAX_ARG_BUFFERS) {
                *out_bad_op = h->op;
                return DECK_MTL4_FB_BIND_OUT_OF_RANGE;
            }
            if (h->size < sizeof(*c) + (uint64_t)c->length) return DECK_MTL4_FB_INVALID_ARGS;
            uint32_t aligned = (c->length + 15u) & ~15u;
            if (!aligned) aligned = 16u;
            if (aligned > DECK_MTL4_SCRATCH_MAX || scratch_need > DECK_MTL4_SCRATCH_MAX - aligned) {
                *out_bad_op = h->op;
                return DECK_MTL4_FB_SCRATCH_OVERFLOW;
            }
            scratch_need += aligned;
            break;
        }
        case DECK_MTL4_OP_RENDER_SET_TEXTURE:
        case DECK_MTL4_OP_COMPUTE_SET_TEXTURE: {
            if (h->size < sizeof(DeckMTL4CmdSetTexture)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdSetTexture *c = (const DeckMTL4CmdSetTexture *)h;
            if (c->index >= DECK_MTL4_MAX_ARG_TEXTURES) {
                *out_bad_op = h->op;
                return DECK_MTL4_FB_BIND_OUT_OF_RANGE;
            }
            break;
        }
        case DECK_MTL4_OP_RENDER_SET_SAMPLER:
        case DECK_MTL4_OP_COMPUTE_SET_SAMPLER: {
            if (h->size < sizeof(DeckMTL4CmdSetSampler)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdSetSampler *c = (const DeckMTL4CmdSetSampler *)h;
            if (c->index >= DECK_MTL4_MAX_ARG_SAMPLERS) {
                *out_bad_op = h->op;
                return DECK_MTL4_FB_BIND_OUT_OF_RANGE;
            }
            if (c->sampler_handle) {
                id<MTLSamplerState> smp = DECK_MTL4_HANDLE_OBJ(c->sampler_handle);
                if (smp.gpuResourceID._impl == 0) {
                    *out_bad_op = h->op;
                    return DECK_MTL4_FB_INVALID_RESOURCE;
                }
            }
            break;
        }
        case DECK_MTL4_OP_RENDER_DRAW:
            if (h->size < sizeof(DeckMTL4CmdDraw)) return DECK_MTL4_FB_INVALID_ARGS;
            break;
        case DECK_MTL4_OP_RENDER_DRAW_INDEXED: {
            if (h->size < sizeof(DeckMTL4CmdDrawIndexed)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdDrawIndexed *c = (const DeckMTL4CmdDrawIndexed *)h;
            if (!c->index_buffer_handle && !c->index_gpu_address) {
                *out_bad_op = h->op;
                return DECK_MTL4_FB_INVALID_RESOURCE;
            }
            break;
        }
        case DECK_MTL4_OP_RENDER_DRAW_INDIRECT: {
            if (h->size < sizeof(DeckMTL4CmdDrawIndirect)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdDrawIndirect *c = (const DeckMTL4CmdDrawIndirect *)h;
            if (!c->indirect_buffer_handle && !c->indirect_gpu_address) {
                *out_bad_op = h->op;
                return DECK_MTL4_FB_INVALID_RESOURCE;
            }
            break;
        }
        case DECK_MTL4_OP_RENDER_DRAW_INDEXED_IND: {
            if (h->size < sizeof(DeckMTL4CmdDrawIndexedIndirect)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdDrawIndexedIndirect *c = (const DeckMTL4CmdDrawIndexedIndirect *)h;
            if ((!c->index_buffer_handle && !c->index_gpu_address) ||
                (!c->indirect_buffer_handle && !c->indirect_gpu_address)) {
                *out_bad_op = h->op;
                return DECK_MTL4_FB_INVALID_RESOURCE;
            }
            break;
        }
        case DECK_MTL4_OP_RENDER_BARRIER:
        case DECK_MTL4_OP_COMPUTE_BARRIER:
            if (h->size < sizeof(DeckMTL4CmdBarrier)) return DECK_MTL4_FB_INVALID_ARGS;
            break;
        case DECK_MTL4_OP_RENDER_FENCE:
        case DECK_MTL4_OP_COMPUTE_FENCE:
            if (h->size < sizeof(DeckMTL4CmdFence)) return DECK_MTL4_FB_INVALID_ARGS;
            break;
        case DECK_MTL4_OP_RENDER_SET_STORE_ACTION: {
            if (h->size < sizeof(DeckMTL4CmdSetStoreAction)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdSetStoreAction *c = (const DeckMTL4CmdSetStoreAction *)h;
            if (c->attachment > 9u) return DECK_MTL4_FB_INVALID_ARGS;
            if (c->store_action == MTLStoreActionUnknown) { *out_bad_op = h->op; return DECK_MTL4_FB_STORE_UNKNOWN; }
            break;
        }
        case DECK_MTL4_OP_SYNC_CALLBACK: {
            if (h->size < sizeof(DeckMTL4CmdSyncCallback)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdSyncCallback *c = (const DeckMTL4CmdSyncCallback *)h;
            if (!c->fn_ptr) { *out_bad_op = h->op; return DECK_MTL4_FB_INVALID_ARGS; }
            break;
        }
        case DECK_MTL4_OP_FX_TEMPORAL: {
            if (h->size < sizeof(DeckMTL4CmdFXTemporal)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdFXTemporal *c = (const DeckMTL4CmdFXTemporal *)h;
            if (!c->seg.color_tex || !c->seg.depth_tex || !c->seg.motion_tex || !c->seg.output_tex ||
                !c->seg.input_width || !c->seg.input_height || !c->seg.output_width || !c->seg.output_height) {
                *out_bad_op = h->op;
                return DECK_MTL4_FB_INVALID_ARGS;
            }
            break;
        }
        case DECK_MTL4_OP_BEGIN_COMPUTE_PASS:
            if (h->size < sizeof(DeckMTL4CmdBeginComputePass)) return DECK_MTL4_FB_INVALID_ARGS;
            break;
        case DECK_MTL4_OP_COMPUTE_DISPATCH:
        case DECK_MTL4_OP_COMPUTE_DISPATCH_THREADS:
            if (h->size < sizeof(DeckMTL4CmdDispatch)) return DECK_MTL4_FB_INVALID_ARGS;
            break;
        case DECK_MTL4_OP_COMPUTE_DISPATCH_INDIRECT: {
            if (h->size < sizeof(DeckMTL4CmdDispatchIndirect)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdDispatchIndirect *c = (const DeckMTL4CmdDispatchIndirect *)h;
            if (!c->indirect_buffer_handle && !c->indirect_gpu_address) {
                *out_bad_op = h->op;
                return DECK_MTL4_FB_INVALID_RESOURCE;
            }
            break;
        }
        case DECK_MTL4_OP_COPY_BUFFER_TO_BUFFER: {
            if (h->size < sizeof(DeckMTL4CmdCopyB2B)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdCopyB2B *c = (const DeckMTL4CmdCopyB2B *)h;
            if (!c->src_buffer || !c->dst_buffer) { *out_bad_op = h->op; return DECK_MTL4_FB_INVALID_RESOURCE; }
            break;
        }
        case DECK_MTL4_OP_COPY_BUFFER_TO_TEXTURE: {
            if (h->size < sizeof(DeckMTL4CmdCopyB2T)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdCopyB2T *c = (const DeckMTL4CmdCopyB2T *)h;
            if (!c->src_buffer || !c->dst_texture) { *out_bad_op = h->op; return DECK_MTL4_FB_INVALID_RESOURCE; }
            break;
        }
        case DECK_MTL4_OP_COPY_TEXTURE_TO_BUFFER: {
            if (h->size < sizeof(DeckMTL4CmdCopyT2B)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdCopyT2B *c = (const DeckMTL4CmdCopyT2B *)h;
            if (!c->src_texture || !c->dst_buffer) { *out_bad_op = h->op; return DECK_MTL4_FB_INVALID_RESOURCE; }
            break;
        }
        case DECK_MTL4_OP_COPY_TEXTURE_TO_TEXTURE: {
            if (h->size < sizeof(DeckMTL4CmdCopyT2T)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdCopyT2T *c = (const DeckMTL4CmdCopyT2T *)h;
            if (!c->src_texture || !c->dst_texture) { *out_bad_op = h->op; return DECK_MTL4_FB_INVALID_RESOURCE; }
            break;
        }
        case DECK_MTL4_OP_FILL_BUFFER: {
            if (h->size < sizeof(DeckMTL4CmdFillBuffer)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdFillBuffer *c = (const DeckMTL4CmdFillBuffer *)h;
            if (!c->buffer || !c->length) { *out_bad_op = h->op; return DECK_MTL4_FB_INVALID_RESOURCE; }
            break;
        }
        case DECK_MTL4_OP_GENERATE_MIPMAPS: {
            if (h->size < sizeof(DeckMTL4CmdGenMipmaps)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdGenMipmaps *c = (const DeckMTL4CmdGenMipmaps *)h;
            if (!c->texture) { *out_bad_op = h->op; return DECK_MTL4_FB_INVALID_RESOURCE; }
            break;
        }
        case DECK_MTL4_OP_OPTIMIZE_TEXTURE: {
            if (h->size < sizeof(DeckMTL4CmdOptimizeTex)) return DECK_MTL4_FB_INVALID_ARGS;
            const DeckMTL4CmdOptimizeTex *c = (const DeckMTL4CmdOptimizeTex *)h;
            if (!c->texture) { *out_bad_op = h->op; return DECK_MTL4_FB_INVALID_RESOURCE; }
            break;
        }
        case DECK_MTL4_OP_FALLBACK_MARKER: {
            const DeckMTL4CmdFallbackMarker *c = (const DeckMTL4CmdFallbackMarker *)h;
            *out_bad_op = (h->size >= sizeof(*c) && c->original_op) ? c->original_op : h->op;
            return (h->size >= sizeof(*c) && c->reason) ? c->reason : DECK_MTL4_FB_UNSUPPORTED_OP;
        }
        default:
            *out_bad_op = h->op;
            return DECK_MTL4_FB_UNSUPPORTED_OP;
        }

        off += h->size;
    }

    *out_scratch_need = scratch_need;
    return DECK_MTL4_FB_NONE;
}
#endif

/* ---- Native MTL4FXTemporalScaler LRU Cache (Zero Split Execution) ------- */
#if defined(DECK_MTL4_ENABLE_METALFX) && (defined(__IPHONE_26_0) || defined(__MAC_26_0)) && __has_include(<MetalFX/MTL4FXTemporalScaler.h>)
static API_AVAILABLE(ios(26.0), macos(26.0))
id<MTL4FXTemporalScaler> deck_mtl4_get_or_create_fx_temporal_locked(DeckMTL4Queue *q,
                                                                     const DeckMTL4FXTemporalSeg *seg) {
    if (!q || !seg) return nil;
    if (!seg->color_tex || !seg->depth_tex || !seg->motion_tex || !seg->output_tex) return nil;
    if (!seg->color_format || !seg->depth_format || !seg->motion_format || !seg->output_format) return nil;
    if (!seg->input_width || !seg->input_height || !seg->output_width || !seg->output_height) return nil;

    const int wants_out_motion = (seg->flags & DECK_MTL4_FX_FLAG_OUTPUT_MOTION) != 0;
    const int wants_jittered   = (seg->flags & DECK_MTL4_FX_FLAG_JITTERED) != 0;
    const int auto_exposure    = (seg->flags & DECK_MTL4_FX_FLAG_AUTO_EXPOSURE) != 0;
    const int has_mask         = (seg->mask_tex != 0 && seg->mask_format != 0);
    const uint32_t icw = seg->input_content_width ? seg->input_content_width : seg->input_width;
    const uint32_t ich = seg->input_content_height ? seg->input_content_height : seg->input_height;
    const int dyn_content = (icw != seg->input_width || ich != seg->input_height);

    if (wants_out_motion || wants_jittered) {
#if defined(__IPHONE_27_0) || defined(__MAC_27_0)
        if (@available(iOS 27.0, macOS 27.0, *)) {
            if (wants_out_motion && ![MTLFXTemporalScalerDescriptor instancesRespondToSelector:@selector(setOutputResolutionMotionVectorsEnabled:)])
                return nil;
            if (wants_jittered && ![MTLFXTemporalScalerDescriptor instancesRespondToSelector:@selector(setJitteredMotionVectorsEnabled:)])
                return nil;
        } else {
            return nil;
        }
#else
        return nil;
#endif
    }

    DeckMTL4FXCacheKey key;
    memset(&key, 0, sizeof(key));
    key.color_format = seg->color_format;
    key.depth_format = seg->depth_format;
    key.motion_format = seg->motion_format;
    key.output_format = seg->output_format;
    key.mask_format = has_mask ? seg->mask_format : 0u;
    key.input_width = seg->input_width;
    key.input_height = seg->input_height;
    key.output_width = seg->output_width;
    key.output_height = seg->output_height;
    key.flags_static = (auto_exposure ? DECK_MTL4_FX_FLAG_AUTO_EXPOSURE : 0u) |
                       (wants_out_motion ? DECK_MTL4_FX_FLAG_OUTPUT_MOTION : 0u) |
                       (wants_jittered ? DECK_MTL4_FX_FLAG_JITTERED : 0u) |
                       (has_mask ? (1u << 8) : 0u) |
                       (dyn_content ? (1u << 9) : 0u);

    uint32_t lru_idx = 0;
    uint64_t lru_time = UINT64_MAX;
    int free_idx = -1;
    for (uint32_t i = 0; i < DECK_MTL4_FX_CACHE_SLOTS; i++) {
        DeckMTL4FXCacheEntry *e = &q->fx_cache[i];
        if (!e->scaler) {
            if (free_idx < 0) free_idx = (int)i;
            continue;
        }
        if (memcmp(&e->key, &key, sizeof(key)) == 0) {
            e->last_used = ++q->fx_lru_clock;
            return DECK_MTL4_BORROW(e->scaler);
        }
        if (e->last_used < lru_time) {
            lru_time = e->last_used;
            lru_idx = i;
        }
    }

    id<MTLDevice> dev = DECK_MTL4_BORROW(q->device);
    if (![MTLFXTemporalScalerDescriptor supportsDevice:dev] ||
        ![MTLFXTemporalScalerDescriptor respondsToSelector:@selector(supportsMetal4FX:)] ||
        ![MTLFXTemporalScalerDescriptor supportsMetal4FX:dev] ||
        ![MTLFXTemporalScalerDescriptor instancesRespondToSelector:@selector(newTemporalScalerWithDevice:compiler:)]) {
        return nil;
    }

    if (!q->fx_compiler) {
        if (![dev respondsToSelector:@selector(newCompilerWithDescriptor:error:)])
            return nil;
        MTL4CompilerDescriptor *cd = [[MTL4CompilerDescriptor alloc] init];
        cd.label = @"GLaDiOS.MTL4FXCompiler";
        NSError *cerr = nil;
        id<MTL4Compiler> comp = [dev newCompilerWithDescriptor:cd error:&cerr];
        DECK_MTL4_LOCAL_RELEASE(cd);
        if (!comp) return nil;
        q->fx_compiler = DECK_MTL4_STORE_RETAIN(comp);
        DECK_MTL4_LOCAL_RELEASE(comp);
    }

    MTLFXTemporalScalerDescriptor *desc = [[MTLFXTemporalScalerDescriptor alloc] init];
    desc.colorTextureFormat = (MTLPixelFormat)seg->color_format;
    desc.depthTextureFormat = (MTLPixelFormat)seg->depth_format;
    desc.motionTextureFormat = (MTLPixelFormat)seg->motion_format;
    desc.outputTextureFormat = (MTLPixelFormat)seg->output_format;
    desc.inputWidth = seg->input_width;
    desc.inputHeight = seg->input_height;
    desc.outputWidth = seg->output_width;
    desc.outputHeight = seg->output_height;
    desc.autoExposureEnabled = auto_exposure ? YES : NO;
    desc.requiresSynchronousInitialization = YES;
    if (has_mask) {
        desc.reactiveMaskTextureEnabled = YES;
        desc.reactiveMaskTextureFormat = (MTLPixelFormat)seg->mask_format;
    }
    if (dyn_content) {
        desc.inputContentPropertiesEnabled = YES;
        desc.inputContentMinScale = [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:dev];
        desc.inputContentMaxScale = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:dev];
    }
#if defined(__IPHONE_27_0) || defined(__MAC_27_0)
    if (@available(iOS 27.0, macOS 27.0, *)) {
        if (wants_out_motion) desc.outputResolutionMotionVectorsEnabled = YES;
        if (wants_jittered) desc.jitteredMotionVectorsEnabled = YES;
    }
#endif

    id<MTL4Compiler> comp = DECK_MTL4_BORROW(q->fx_compiler);
    id<MTL4FXTemporalScaler> scaler = [desc newTemporalScalerWithDevice:dev compiler:comp];
    DECK_MTL4_LOCAL_RELEASE(desc);
    if (!scaler) return nil;

    uint32_t dst_idx = (free_idx >= 0) ? (uint32_t)free_idx : lru_idx;
    DeckMTL4FXCacheEntry *dst = &q->fx_cache[dst_idx];
    DECK_MTL4_RELEASE_PTR(dst->scaler);
    dst->scaler = DECK_MTL4_STORE_RETAIN(scaler);
    dst->key = key;
    dst->last_used = ++q->fx_lru_clock;
    DECK_MTL4_LOCAL_RELEASE(scaler);
    return DECK_MTL4_BORROW(dst->scaler);
}

static API_AVAILABLE(ios(26.0), macos(26.0))
int deck_mtl4_encode_fx_temporal_locked(DeckMTL4Queue *q,
                                        id<MTL4CommandBuffer> cb,
                                        const DeckMTL4FXTemporalSeg *seg) {
    id<MTL4FXTemporalScaler> scaler = deck_mtl4_get_or_create_fx_temporal_locked(q, seg);
    if (!scaler) return 0;

    id<MTLTexture> colorTex  = DECK_MTL4_HANDLE_OBJ(seg->color_tex);
    id<MTLTexture> depthTex  = DECK_MTL4_HANDLE_OBJ(seg->depth_tex);
    id<MTLTexture> motionTex = DECK_MTL4_HANDLE_OBJ(seg->motion_tex);
    id<MTLTexture> outputTex = DECK_MTL4_HANDLE_OBJ(seg->output_tex);
    if (!colorTex || !depthTex || !motionTex || !outputTex) return 0;

    scaler.colorTexture = colorTex;
    scaler.depthTexture = depthTex;
    scaler.motionTexture = motionTex;
    scaler.outputTexture = outputTex;
    if (seg->mask_tex && seg->mask_format)
        scaler.reactiveMaskTexture = DECK_MTL4_HANDLE_OBJ(seg->mask_tex);
    else
        scaler.reactiveMaskTexture = nil;
    if (!(seg->flags & DECK_MTL4_FX_FLAG_AUTO_EXPOSURE))
        scaler.exposureTexture = seg->exposure_tex ? DECK_MTL4_HANDLE_OBJ(seg->exposure_tex) : nil;

    scaler.inputContentWidth = seg->input_content_width ? seg->input_content_width : seg->input_width;
    scaler.inputContentHeight = seg->input_content_height ? seg->input_content_height : seg->input_height;
    scaler.jitterOffsetX = seg->jitter_x;
    scaler.jitterOffsetY = seg->jitter_y;
    scaler.motionVectorScaleX = seg->motion_scale_x;
    scaler.motionVectorScaleY = seg->motion_scale_y;
    scaler.preExposure = seg->pre_exposure;
    scaler.reset = (seg->flags & DECK_MTL4_FX_FLAG_RESET) ? YES : NO;
    scaler.depthReversed = (seg->flags & DECK_MTL4_FX_FLAG_DEPTH_REVERSED) ? YES : NO;
    [scaler encodeToCommandBuffer:cb];
    return 1;
}
#endif

/* ---- Core Batch Execution Engine (Single-Pass + Tight Render Inner Loop) - */
static int deck_mtl4_execute_batch_impl(DeckMTL4Queue *q, DeckMTL4BatchReq *req, uint32_t *out_prep_token) {
    const int is_prepare = (out_prep_token != NULL);
    if (out_prep_token) *out_prep_token = 0;
    if (!req) return 0;
    req->out_fallback_reason = DECK_MTL4_FB_NONE;
    req->out_unsupported_op = 0;
    req->out_completion_serial = 0;
    req->out_gpu_start_s = 0.0;
    req->out_gpu_end_s = 0.0;

    if (!q || q->magic != DECK_MTL4_QUEUE_MAGIC) {
        req->out_fallback_reason = DECK_MTL4_FB_UNAVAILABLE;
        return 0;
    }
    if (q->fb && atomic_load_explicit(&q->fb->faulted, memory_order_acquire)) {
        pthread_mutex_lock(&q->lock);
        q->stats.batches_fallback++;
        q->stats.last_fallback_reason = DECK_MTL4_FB_DISABLED;
        pthread_mutex_unlock(&q->lock);
        req->out_fallback_reason = DECK_MTL4_FB_DISABLED;
        return 0;
    }
    if (deck_mtl4_effective_mode(DECK_MTL4_MODE_AUTO) == DECK_MTL4_MODE_OFF) {
        pthread_mutex_lock(&q->lock);
        q->stats.batches_fallback++;
        q->stats.last_fallback_reason = DECK_MTL4_FB_DISABLED;
        pthread_mutex_unlock(&q->lock);
        req->out_fallback_reason = DECK_MTL4_FB_DISABLED;
        return 0;
    }
    if (req->flags & DECK_MTL4_BATCH_FLAG_FORCE_FALLBACK) {
        pthread_mutex_lock(&q->lock);
        q->stats.batches_fallback++;
        q->stats.last_fallback_reason = DECK_MTL4_FB_FORCED;
        pthread_mutex_unlock(&q->lock);
        req->out_fallback_reason = DECK_MTL4_FB_FORCED;
        return 0;
    }

#if defined(__IPHONE_26_0) || defined(__MAC_26_0)
    if (@available(iOS 26.0, macOS 26.0, *)) {
        const uint8_t *const cmds = (const uint8_t *)(uintptr_t)req->cmds_ptr;
        const uint64_t cmds_bytes = req->cmds_bytes;
        if (__builtin_expect(!cmds || cmds_bytes == 0, 0)) {
            pthread_mutex_lock(&q->lock);
            q->stats.batches_fallback++;
            q->stats.last_fallback_reason = DECK_MTL4_FB_INVALID_ARGS;
            pthread_mutex_unlock(&q->lock);
            req->out_fallback_reason = DECK_MTL4_FB_INVALID_ARGS;
            return 0;
        }

        uint64_t t_cpu0 = deck_mtl4_now_ns();
        const int auto_res      = (req->flags & DECK_MTL4_BATCH_FLAG_AUTO_RESIDENCY) != 0;
        const int measure_gpu   = !is_prepare && ((req->flags & DECK_MTL4_BATCH_FLAG_MEASURE_GPU) != 0);
        const int wait_complete = !is_prepare && ((req->flags & DECK_MTL4_BATCH_FLAG_WAIT_COMPLETE) != 0);
        const int prevalidated  = (req->flags & DECK_MTL4_BATCH_FLAG_PREVALIDATED) != 0;
        const int dedup         = (req->flags & DECK_MTL4_BATCH_FLAG_NO_DEDUP) == 0;

        pthread_mutex_lock(&q->lock);
        /* Large pure render passes automatically leverage Metal 4 Suspending/Resuming
         * parallel encoding across pooled allocator slots into ONE single TBDR pass. */
        if (!is_prepare) {
            int par_rc = deck_mtl4_try_parallel_render_locked(q, req, t_cpu0);
            if (par_rc >= 0) return par_rc;
        }

        int prep_idx = -1;
        if (is_prepare) {
            for (uint32_t i = 0; i < DECK_MTL4_MAX_PREPARED; i++) {
                if (!q->prepared[i].pad && !q->prepared[i].gen) {
                    prep_idx = (int)i;
                    break;
                }
            }
            if (prep_idx < 0) {
                q->stats.batches_fallback++;
                q->stats.last_fallback_reason = DECK_MTL4_FB_ALLOCATOR_TIMEOUT;
                pthread_mutex_unlock(&q->lock);
                req->out_fallback_reason = DECK_MTL4_FB_ALLOCATOR_TIMEOUT;
                return 0;
            }
        }

        DeckMTL4Stats stats_snap = q->stats;
        uint32_t slot_err = 0;
        DeckMTL4Slot *slot = deck_mtl4_acquire_slot_locked(q, req->flags, &slot_err);
        if (!slot) {
            q->stats.batches_fallback++;
            q->stats.last_fallback_reason = slot_err;
            pthread_mutex_unlock(&q->lock);
            req->out_fallback_reason = slot_err;
            return 0;
        }
        uint32_t slot_idx = (uint32_t)(slot - q->slots);
        if (is_prepare) {
            slot->in_flight_serial = UINT64_MAX; /* reserve exclusively until commit/cancel */
            q->prepared[prep_idx].pad = 1u;      /* reserved while encoding unlocked */
            q->prepared[prep_idx].slot_idx = slot_idx;
            pthread_mutex_unlock(&q->lock);
        }

        DECK_MTL4_UNRETAINED id<MTLSharedEvent> iev = DECK_MTL4_BORROW(q->internal_event);
        DECK_MTL4_UNRETAINED id<MTL4CommandQueue> m4q = DECK_MTL4_BORROW(q->queue);
        int failed = 0;
        uint32_t bad_op = 0;
        uint64_t serial = 0;
        int retried_scratch = 0;
        int did_segment_commit = 0;
        uint64_t pending_internal_wait = 0;
        uint32_t fb_ring_idx = 0;
        dispatch_semaphore_t fb_sem = nil;

    retry_single_pass:;
        int need_scratch_grow = 0;
        int auto_res_dirty = 0;
        int cb_open = 0;
        failed = 0;
        bad_op = 0;
        deck_mtl4_hcache_reset(slot);
        int fx_post_barrier_pending = 0;

        DECK_MTL4_UNRETAINED id<MTL4CommandAllocator> alloc = DECK_MTL4_BORROW(slot->allocator);
        DECK_MTL4_UNRETAINED id<MTL4CommandBuffer> cb = DECK_MTL4_BORROW(slot->cmdbuf);
        DECK_MTL4_UNRETAINED id<MTL4ArgumentTable> vt = DECK_MTL4_BORROW(slot->vs_arg_table);
        DECK_MTL4_UNRETAINED id<MTL4ArgumentTable> ft = DECK_MTL4_BORROW(slot->fs_arg_table);
        DECK_MTL4_UNRETAINED id<MTL4ArgumentTable> ct = DECK_MTL4_BORROW(slot->cs_arg_table);
        DECK_MTL4_UNRETAINED id<MTL4ArgumentTable> arg_tbls[3] = { vt, ft, ct };
        uint64_t *arg_bases[3] = { slot->buf_base[0], slot->buf_base[1], slot->buf_base[2] };
        uint64_t *arg_addrs[3] = { slot->buf_addr[0], slot->buf_addr[1], slot->buf_addr[2] };
        uint64_t *arg_texs[3]  = { slot->tex_id[0],   slot->tex_id[1],   slot->tex_id[2] };
        uint64_t *arg_smps[3]  = { slot->smp_id[0],   slot->smp_id[1],   slot->smp_id[2] };

        /* O(1) per-slot validity bitmasks (44 bytes total vs 4.2 KB memset) */
        uint32_t buf_base_v[3] = { 0, 0, 0 };
        uint32_t buf_addr_v[3] = { 0, 0, 0 };
        uint64_t tex_v[3][2]   = { {0, 0}, {0, 0}, {0, 0} };
        uint16_t smp_v[3]      = { 0, 0, 0 };

        SEL selArgAddr = q->imp.sel_arg_addr;
        SEL selArgTex  = q->imp.sel_arg_tex;
        SEL selArgSmp  = q->imp.sel_arg_smp;
        DeckMTL4ArgSetAddrIMP fnArgAddr = q->imp.fn_arg_addr;
        DeckMTL4ArgSetResIMP  fnArgTex  = q->imp.fn_arg_tex;
        DeckMTL4ArgSetResIMP  fnArgSmp  = q->imp.fn_arg_smp;

        uint64_t loc_draws = 0, loc_ind_draws = 0, loc_disps = 0, loc_ind_disps = 0;
        uint64_t loc_copies = 0, loc_binds = 0, loc_inline = 0;
        uint64_t loc_vis = 0, loc_resolves = 0, loc_dedup = 0;
        uint64_t loc_render_enc = 0, loc_compute_enc = 0, loc_cs_coalesced = 0;
        uint64_t loc_intra_barriers = 0, loc_queue_barriers = 0;

        @autoreleasepool {
            [cb beginCommandBufferWithAllocator:alloc];
            cb_open = 1;

            id<MTL4RenderCommandEncoder> renc = nil;
            id<MTL4ComputeCommandEncoder> cenc = nil;
            uint64_t cur_cpso = 0;
            MTLSize cur_tg = MTLSizeMake(1, 1, 1);

            const uint8_t *p = cmds;
            const uint8_t *const end = cmds + cmds_bytes;

#define DECK_MTL4_AUTO_RES_TRACK(obj) do { \
    if (__builtin_expect(auto_res, 0)) { \
        if (is_prepare) pthread_mutex_lock(&q->lock); \
        auto_res_dirty |= deck_mtl4_auto_res_track(q, (obj)); \
        if (is_prepare) pthread_mutex_unlock(&q->lock); \
    } \
} while (0)

#define DECK_MTL4_ENSURE_CENC() do { \
    if (!cenc) { \
        if (renc) { [renc endEncoding]; renc = nil; } \
        cenc = [cb computeCommandEncoder]; \
        if (!cenc) { failed = DECK_MTL4_FB_ENCODER_FAILED; break; } \
        deck_mtl4_cache_cenc_imps(q, cenc); \
        loc_compute_enc++; \
        [cenc setArgumentTable:ct]; \
        cur_cpso = 0; \
        if (__builtin_expect(fx_post_barrier_pending, 0)) { \
            deck_mtl4_queue_barrier(cenc, 0, DECK_MTL4_STAGE_ALL, \
                                    DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT, \
                                    DECK_MTL4_VIS_DEVICE); \
            loc_queue_barriers++; \
            fx_post_barrier_pending = 0; \
        } \
    } \
} while (0)

            while (p < end && !failed && !need_scratch_grow) {
                uint64_t rem = (uint64_t)(end - p);
                if (__builtin_expect(rem < sizeof(DeckMTL4CmdHeader), 0)) {
                    failed = DECK_MTL4_FB_INVALID_ARGS;
                    break;
                }
                const DeckMTL4CmdHeader *h = (const DeckMTL4CmdHeader *)p;
                uint32_t sz = h->size;
                if (__builtin_expect(sz < sizeof(DeckMTL4CmdHeader) || (sz & 7u) != 0 || sz > rem, 0)) {
                    failed = DECK_MTL4_FB_INVALID_ARGS;
                    break;
                }

                switch (h->op) {
                case DECK_MTL4_OP_NOP:
                    p += sz;
                    break;

                case DECK_MTL4_OP_BEGIN_RENDER_PASS: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdBeginRenderPass), 0)) {
                        failed = DECK_MTL4_FB_INVALID_ARGS; break;
                    }
                    const DeckMTL4CmdBeginRenderPass *c = (const DeckMTL4CmdBeginRenderPass *)h;
                    /* Inline pre-check store_action before opening encoder */
                    for (int i = 0; i < 8; i++) {
                        if (c->colors[i].texture && c->colors[i].store_action == MTLStoreActionUnknown) {
                            failed = DECK_MTL4_FB_STORE_UNKNOWN; bad_op = h->op; break;
                        }
                    }
                    if (failed) break;
                    if ((c->depth.texture && c->depth.store_action == MTLStoreActionUnknown) ||
                        (c->stencil.texture && c->stencil.store_action == MTLStoreActionUnknown)) {
                        failed = DECK_MTL4_FB_STORE_UNKNOWN; bad_op = h->op; break;
                    }

                    if (cenc) { [cenc endEncoding]; cenc = nil; cur_cpso = 0; }
                    if (renc) { [renc endEncoding]; renc = nil; }

                    DECK_MTL4_UNRETAINED MTL4RenderPassDescriptor *rpd = DECK_MTL4_BORROW(slot->rp_desc);
                    deck_mtl4_reset_rp_desc_fast(slot, rpd);
                    uint8_t cmask = 0;
                    int has_resolve = 0;
                    for (NSUInteger i = 0; i < 8; i++) {
                        if (!c->colors[i].texture && !c->colors[i].resolve_texture) continue;
                        cmask |= (uint8_t)(1u << i);
                        MTLRenderPassColorAttachmentDescriptor *att = rpd.colorAttachments[i];
                        if (c->colors[i].texture) {
                            DECK_MTL4_UNRETAINED id<MTLTexture> tx = DECK_MTL4_HANDLE_OBJ(c->colors[i].texture);
                            att.texture = tx;
                            DECK_MTL4_AUTO_RES_TRACK(tx);
                        }
                        if (c->colors[i].resolve_texture) {
                            DECK_MTL4_UNRETAINED id<MTLTexture> rtx = DECK_MTL4_HANDLE_OBJ(c->colors[i].resolve_texture);
                            att.resolveTexture = rtx;
                            att.resolveLevel = c->colors[i].resolve_level;
                            att.resolveSlice = c->colors[i].resolve_slice;
                            att.resolveDepthPlane = c->colors[i].resolve_depth_plane;
                            DECK_MTL4_AUTO_RES_TRACK(rtx);
                            has_resolve = 1;
                        }
                        att.level = c->colors[i].level;
                        att.slice = c->colors[i].slice;
                        att.depthPlane = c->colors[i].depth_plane;
                        att.loadAction = (MTLLoadAction)c->colors[i].load_action;
                        att.storeAction = (MTLStoreAction)c->colors[i].store_action;
                        if (c->colors[i].load_action == MTLLoadActionClear) {
                            att.clearColor = MTLClearColorMake(c->colors[i].clear_r, c->colors[i].clear_g,
                                                               c->colors[i].clear_b, c->colors[i].clear_a);
                        }
                    }
                    slot->rp_dirty_colors = cmask;
                    if (c->depth.texture || c->depth.resolve_texture) {
                        slot->rp_dirty_depth = 1u;
                        MTLRenderPassDepthAttachmentDescriptor *da = rpd.depthAttachment;
                        if (c->depth.texture) {
                            DECK_MTL4_UNRETAINED id<MTLTexture> dtx = DECK_MTL4_HANDLE_OBJ(c->depth.texture);
                            da.texture = dtx;
                            DECK_MTL4_AUTO_RES_TRACK(dtx);
                        }
                        if (c->depth.resolve_texture) {
                            DECK_MTL4_UNRETAINED id<MTLTexture> drtx = DECK_MTL4_HANDLE_OBJ(c->depth.resolve_texture);
                            da.resolveTexture = drtx;
                            da.resolveLevel = c->depth.resolve_level;
                            da.resolveSlice = c->depth.resolve_slice;
                            da.resolveDepthPlane = c->depth.resolve_depth_plane;
                            da.depthResolveFilter = (MTLMultisampleDepthResolveFilter)c->depth.resolve_filter;
                            DECK_MTL4_AUTO_RES_TRACK(drtx);
                            has_resolve = 1;
                        }
                        da.level = c->depth.level;
                        da.slice = c->depth.slice;
                        da.depthPlane = c->depth.depth_plane;
                        da.loadAction = (MTLLoadAction)c->depth.load_action;
                        da.storeAction = (MTLStoreAction)c->depth.store_action;
                        da.clearDepth = c->depth.clear_depth;
                    }
                    if (c->stencil.texture || c->stencil.resolve_texture) {
                        slot->rp_dirty_stencil = 1u;
                        MTLRenderPassStencilAttachmentDescriptor *sa = rpd.stencilAttachment;
                        if (c->stencil.texture) {
                            DECK_MTL4_UNRETAINED id<MTLTexture> stx = DECK_MTL4_HANDLE_OBJ(c->stencil.texture);
                            sa.texture = stx;
                            DECK_MTL4_AUTO_RES_TRACK(stx);
                        }
                        if (c->stencil.resolve_texture) {
                            DECK_MTL4_UNRETAINED id<MTLTexture> srtx = DECK_MTL4_HANDLE_OBJ(c->stencil.resolve_texture);
                            sa.resolveTexture = srtx;
                            sa.resolveLevel = c->stencil.resolve_level;
                            sa.resolveSlice = c->stencil.resolve_slice;
                            sa.resolveDepthPlane = c->stencil.resolve_depth_plane;
                            sa.stencilResolveFilter = (MTLMultisampleStencilResolveFilter)c->stencil.resolve_filter;
                            DECK_MTL4_AUTO_RES_TRACK(srtx);
                            has_resolve = 1;
                        }
                        sa.level = c->stencil.level;
                        sa.slice = c->stencil.slice;
                        sa.depthPlane = c->stencil.depth_plane;
                        sa.loadAction = (MTLLoadAction)c->stencil.load_action;
                        sa.storeAction = (MTLStoreAction)c->stencil.store_action;
                        sa.clearStencil = c->stencil.clear_stencil;
                    }
                    if (c->render_target_width | c->render_target_height |
                        c->render_target_array_length | c->default_raster_sample_count) {
                        slot->rp_dirty_dims = 1u;
                        if (c->render_target_width) rpd.renderTargetWidth = c->render_target_width;
                        if (c->render_target_height) rpd.renderTargetHeight = c->render_target_height;
                        if (c->render_target_array_length) rpd.renderTargetArrayLength = c->render_target_array_length;
                        if (c->default_raster_sample_count) rpd.defaultRasterSampleCount = c->default_raster_sample_count;
                    }
                    if (c->visibility_buffer) {
                        slot->rp_dirty_vis = 1u;
                        DECK_MTL4_UNRETAINED id<MTLBuffer> vbuf = DECK_MTL4_HANDLE_OBJ(c->visibility_buffer);
                        rpd.visibilityResultBuffer = vbuf;
                        rpd.visibilityResultType = (c->visibility_result_type == 1u)
                            ? MTLVisibilityResultTypeAccumulate : MTLVisibilityResultTypeReset;
                        DECK_MTL4_AUTO_RES_TRACK(vbuf);
                    }
                    if (has_resolve) loc_resolves++;

                    renc = [cb renderCommandEncoderWithDescriptor:rpd];
                    if (__builtin_expect(!renc, 0)) { failed = DECK_MTL4_FB_ENCODER_FAILED; break; }
                    deck_mtl4_cache_renc_imps(q, renc);
                    loc_render_enc++;
                    [renc setArgumentTable:vt atStages:MTLRenderStageVertex];
                    [renc setArgumentTable:ft atStages:MTLRenderStageFragment];
                    if (c->wait_queue_stages || fx_post_barrier_pending) {
                        uint32_t wq = c->wait_queue_stages ? c->wait_queue_stages : DECK_MTL4_STAGE_ALL;
                        deck_mtl4_queue_barrier(renc, 0, wq,
                                                c->wait_before_stages ? c->wait_before_stages : (DECK_MTL4_STAGE_VERTEX | DECK_MTL4_STAGE_FRAGMENT),
                                                c->wait_visibility ? c->wait_visibility : DECK_MTL4_VIS_DEVICE);
                        loc_queue_barriers++;
                        fx_post_barrier_pending = 0;
                    }
                    p += sz;

                    /* ---- Tight Register-Resident Render-Pass Inner Loop ---- */
                    DECK_MTL4_UNRETAINED id<MTL4RenderCommandEncoder> renc_u = renc;
                    const SEL selRencPso    = q->imp.sel_renc_pso;
                    const SEL selRencDr1    = q->imp.sel_renc_dr1;
                    const SEL selRencDrw    = q->imp.sel_renc_drw;
                    const SEL selRencIdx    = q->imp.sel_renc_idx;
                    const SEL selRencDrwInd = q->imp.sel_renc_drw_ind;
                    const SEL selRencIdxInd = q->imp.sel_renc_idx_ind;
                    const SEL selRencVp     = q->imp.sel_renc_vp;
                    const SEL selRencSc     = q->imp.sel_renc_sc;
                    const SEL selRencDsso   = q->imp.sel_renc_dsso;
                    const SEL selRencStRef  = q->imp.sel_renc_stref;
                    const SEL selRencVis    = q->imp.sel_renc_vis;
                    const SEL selRencFill   = q->imp.sel_renc_fill;
                    const SEL selRencCull   = q->imp.sel_renc_cull;
                    const SEL selRencDClip  = q->imp.sel_renc_dclip;
                    const SEL selRencDBias  = q->imp.sel_renc_dbias;
                    const SEL selRencWind   = q->imp.sel_renc_wind;
                    const SEL selRencBlend  = q->imp.sel_renc_blend;
                    const DeckMTL4RencSetObjIMP     fnRencPso    = q->imp.fn_renc_pso;
                    const DeckMTL4RencDraw1IMP      fnRencDr1    = q->imp.fn_renc_dr1;
                    const DeckMTL4RencDrawIMP       fnRencDrw    = q->imp.fn_renc_drw;
                    const DeckMTL4RencDrawIdxIMP    fnRencIdx    = q->imp.fn_renc_idx;
                    const DeckMTL4RencDrawIndIMP    fnRencDrwInd = q->imp.fn_renc_drw_ind;
                    const DeckMTL4RencDrawIdxIndIMP fnRencIdxInd = q->imp.fn_renc_idx_ind;
                    const DeckMTL4RencVpIMP         fnRencVp     = q->imp.fn_renc_vp;
                    const DeckMTL4RencScIMP         fnRencSc     = q->imp.fn_renc_sc;
                    const DeckMTL4RencSetObjIMP     fnRencDsso   = q->imp.fn_renc_dsso;
                    const DeckMTL4RencStRefIMP      fnRencStRef  = q->imp.fn_renc_stref;
                    const DeckMTL4RencVisIMP        fnRencVis    = q->imp.fn_renc_vis;
                    const DeckMTL4RencFillIMP       fnRencFill   = q->imp.fn_renc_fill;
                    const DeckMTL4RencCullIMP       fnRencCull   = q->imp.fn_renc_cull;
                    const DeckMTL4RencDClipIMP      fnRencDClip  = q->imp.fn_renc_dclip;
                    const DeckMTL4RencDBiasIMP      fnRencDBias  = q->imp.fn_renc_dbias;
                    const DeckMTL4RencWindIMP       fnRencWind   = q->imp.fn_renc_wind;
                    const DeckMTL4RencBlendIMP      fnRencBlend  = q->imp.fn_renc_blend;

                    uint64_t cur_rpso = 0;
                    uint64_t cur_dsso = 0; int has_dsso = 0;
                    uint32_t cur_stref = 0; int has_stref = 0;
                    int has_vp = 0; double cur_vp[6] = {0};
                    int has_sc = 0; uint64_t cur_sc[4] = {0};
                    int has_rast = 0; DeckMTL4CmdRasterizer cur_rast;
                    int has_blend = 0; float cur_blend[4] = {0};
                    int has_vis = 0; uint32_t cur_vis_mode = 0; uint64_t cur_vis_off = 0;
                    uint64_t last_ib_h = 0, last_ib_addr = 0, last_ib_len = 0;
                    uint64_t last_ind_h = 0, last_ind_addr = 0;

                    int in_render = 1;
                    while (in_render && p < end) {
                        uint64_t rrem = (uint64_t)(end - p);
                        if (__builtin_expect(rrem < sizeof(DeckMTL4CmdHeader), 0)) {
                            failed = DECK_MTL4_FB_INVALID_ARGS; break;
                        }
                        const DeckMTL4CmdHeader *rh = (const DeckMTL4CmdHeader *)p;
                        uint32_t rsz = rh->size;
                        if (__builtin_expect(rsz < sizeof(DeckMTL4CmdHeader) || (rsz & 7u) != 0 || rsz > rrem, 0)) {
                            failed = DECK_MTL4_FB_INVALID_ARGS; break;
                        }

                        switch (rh->op) {
                        case DECK_MTL4_OP_RENDER_SET_PSO: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdSetPSO), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdSetPSO *rc = (const DeckMTL4CmdSetPSO *)rh;
                            uint64_t pso_h = rc->pso;
                            if (__builtin_expect(!pso_h, 0)) { failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = rh->op; in_render = 0; break; }
                            if (dedup && cur_rpso == pso_h) { loc_dedup++; p += rsz; break; }
                            cur_rpso = pso_h;
                            fnRencPso(renc_u, selRencPso, DECK_MTL4_HANDLE_OBJ(pso_h));
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_SET_BUFFER_OFFSET: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdSetBufferOffset), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdSetBufferOffset *rc = (const DeckMTL4CmdSetBufferOffset *)rh;
                            uint32_t idx = rc->index;
                            if (__builtin_expect(idx >= DECK_MTL4_MAX_ARG_BUFFERS, 0)) { failed = DECK_MTL4_FB_BIND_OUT_OF_RANGE; bad_op = rh->op; in_render = 0; break; }
                            uint32_t stg = (rc->stage == 1u) ? 1u : 0u;
                            uint32_t bit = 1u << idx;
                            if (__builtin_expect((buf_base_v[stg] & bit) != 0, 1)) {
                                uint64_t addr = arg_bases[stg][idx] + rc->offset;
                                if (dedup && (buf_addr_v[stg] & bit) && arg_addrs[stg][idx] == addr) {
                                    loc_dedup++; p += rsz; break;
                                }
                                buf_addr_v[stg] |= bit;
                                arg_addrs[stg][idx] = addr;
                                fnArgAddr(arg_tbls[stg], selArgAddr, (MTLGPUAddress)addr, idx);
                                loc_binds++;
                            }
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_DRAW: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdDraw), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdDraw *rc = (const DeckMTL4CmdDraw *)rh;
                            uint32_t inst = rc->instance_count;
                            if (__builtin_expect((inst <= 1u) & (rc->base_instance == 0u), 1)) {
                                fnRencDr1(renc_u, selRencDr1, (MTLPrimitiveType)rc->primitive_type,
                                          (NSUInteger)rc->vertex_start, (NSUInteger)rc->vertex_count);
                            } else {
                                fnRencDrw(renc_u, selRencDrw, (MTLPrimitiveType)rc->primitive_type,
                                          (NSUInteger)rc->vertex_start, (NSUInteger)rc->vertex_count,
                                          (NSUInteger)(inst ? inst : 1u), (NSUInteger)rc->base_instance);
                            }
                            loc_draws++;
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_SET_BUFFER: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdSetBuffer), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdSetBuffer *rc = (const DeckMTL4CmdSetBuffer *)rh;
                            uint32_t idx = rc->index;
                            if (__builtin_expect(idx >= DECK_MTL4_MAX_ARG_BUFFERS, 0)) { failed = DECK_MTL4_FB_BIND_OUT_OF_RANGE; bad_op = rh->op; in_render = 0; break; }
                            uint32_t stg = (rc->stage == 1u) ? 1u : 0u;
                            uint64_t base = rc->gpu_address;
                            if (rc->buffer_handle) {
                                if (!base) base = deck_mtl4_hcache_buf_addr(slot, rc->buffer_handle);
                                DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(rc->buffer_handle));
                            }
                            uint32_t bit = 1u << idx;
                            arg_bases[stg][idx] = base;
                            if (base) buf_base_v[stg] |= bit; else buf_base_v[stg] &= ~bit;
                            uint64_t addr = base + rc->offset;
                            if (dedup && (buf_addr_v[stg] & bit) && arg_addrs[stg][idx] == addr) {
                                loc_dedup++; p += rsz; break;
                            }
                            buf_addr_v[stg] |= bit;
                            arg_addrs[stg][idx] = addr;
                            fnArgAddr(arg_tbls[stg], selArgAddr, (MTLGPUAddress)addr, idx);
                            loc_binds++;
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_SET_TEXTURE: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdSetTexture), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdSetTexture *rc = (const DeckMTL4CmdSetTexture *)rh;
                            uint32_t idx = rc->index;
                            if (__builtin_expect(idx >= DECK_MTL4_MAX_ARG_TEXTURES, 0)) { failed = DECK_MTL4_FB_BIND_OUT_OF_RANGE; bad_op = rh->op; in_render = 0; break; }
                            uint32_t stg = (rc->stage == 1u) ? 1u : 0u;
                            MTLResourceID rid = { rc->resource_id };
                            if (rc->texture_handle) {
                                if (!rid._impl) rid._impl = deck_mtl4_hcache_tex_rid(slot, rc->texture_handle);
                                DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(rc->texture_handle));
                            }
                            uint64_t tbit = 1ull << (idx & 63u);
                            uint32_t tw = idx >> 6;
                            if (dedup && (tex_v[stg][tw] & tbit) && arg_texs[stg][idx] == rid._impl) {
                                loc_dedup++; p += rsz; break;
                            }
                            tex_v[stg][tw] |= tbit;
                            arg_texs[stg][idx] = rid._impl;
                            fnArgTex(arg_tbls[stg], selArgTex, rid, idx);
                            loc_binds++;
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_SET_SAMPLER: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdSetSampler), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdSetSampler *rc = (const DeckMTL4CmdSetSampler *)rh;
                            uint32_t idx = rc->index;
                            if (__builtin_expect(idx >= DECK_MTL4_MAX_ARG_SAMPLERS, 0)) { failed = DECK_MTL4_FB_BIND_OUT_OF_RANGE; bad_op = rh->op; in_render = 0; break; }
                            uint32_t stg = (rc->stage == 1u) ? 1u : 0u;
                            MTLResourceID rid = { rc->resource_id };
                            if (!rid._impl && rc->sampler_handle) {
                                rid._impl = deck_mtl4_hcache_smp_rid(slot, rc->sampler_handle);
                                if (__builtin_expect(!prevalidated && rid._impl == 0, 0)) {
                                    failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = rh->op; in_render = 0; break;
                                }
                            }
                            uint16_t sbit = (uint16_t)(1u << idx);
                            if (dedup && (smp_v[stg] & sbit) && arg_smps[stg][idx] == rid._impl) {
                                loc_dedup++; p += rsz; break;
                            }
                            smp_v[stg] |= sbit;
                            arg_smps[stg][idx] = rid._impl;
                            fnArgSmp(arg_tbls[stg], selArgSmp, rid, idx);
                            loc_binds++;
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_SET_BYTES: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdSetBytes), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdSetBytes *rc = (const DeckMTL4CmdSetBytes *)rh;
                            uint32_t idx = rc->index;
                            if (__builtin_expect(idx >= DECK_MTL4_MAX_ARG_BUFFERS, 0)) { failed = DECK_MTL4_FB_BIND_OUT_OF_RANGE; bad_op = rh->op; in_render = 0; break; }
                            if (__builtin_expect(rsz < sizeof(*rc) + (uint64_t)rc->length, 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            uint32_t stg = (rc->stage == 1u) ? 1u : 0u;
                            uint64_t gpu_addr = 0;
                            if (__builtin_expect(!deck_mtl4_slot_alloc_inline(slot, (const uint8_t *)(rc + 1), rc->length, &gpu_addr), 0)) {
                                if (!did_segment_commit && !retried_scratch && slot->scratch_cap < DECK_MTL4_SCRATCH_MAX) {
                                    need_scratch_grow = 1;
                                } else {
                                    failed = DECK_MTL4_FB_SCRATCH_OVERFLOW; bad_op = rh->op;
                                }
                                in_render = 0; break;
                            }
                            uint32_t bit = 1u << idx;
                            arg_bases[stg][idx] = gpu_addr;
                            arg_addrs[stg][idx] = gpu_addr;
                            buf_base_v[stg] |= bit;
                            buf_addr_v[stg] |= bit;
                            fnArgAddr(arg_tbls[stg], selArgAddr, (MTLGPUAddress)gpu_addr, idx);
                            loc_binds++;
                            loc_inline += rc->length;
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_DRAW_INDEXED: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdDrawIndexed), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdDrawIndexed *rc = (const DeckMTL4CmdDrawIndexed *)rh;
                            if (__builtin_expect(!rc->index_buffer_handle && !rc->index_gpu_address, 0)) {
                                failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = rh->op; in_render = 0; break;
                            }
                            MTLGPUAddress ib_addr = rc->index_gpu_address + rc->index_buffer_offset;
                            NSUInteger ib_len = (NSUInteger)rc->index_buffer_length;
                            if (rc->index_buffer_handle) {
                                if (!rc->index_gpu_address || !ib_len) {
                                    uint64_t cached_addr, cached_len;
                                    if (rc->index_buffer_handle == last_ib_h && last_ib_addr &&
                                        (ib_len || last_ib_len != 0)) {
                                        cached_addr = last_ib_addr;
                                        cached_len = last_ib_len;
                                    } else {
                                        cached_len = 0;
                                        cached_addr = deck_mtl4_hcache_buf_addr_len(slot, rc->index_buffer_handle, &cached_len);
                                        last_ib_h = rc->index_buffer_handle;
                                        last_ib_addr = cached_addr;
                                        last_ib_len = cached_len;
                                        DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(rc->index_buffer_handle));
                                    }
                                    if (!rc->index_gpu_address) ib_addr = cached_addr + rc->index_buffer_offset;
                                    if (!ib_len && cached_len > rc->index_buffer_offset)
                                        ib_len = (NSUInteger)(cached_len - rc->index_buffer_offset);
                                } else if (rc->index_buffer_handle != last_ib_h) {
                                    last_ib_h = rc->index_buffer_handle;
                                    last_ib_addr = rc->index_gpu_address;
                                    last_ib_len = 0;
                                    DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(rc->index_buffer_handle));
                                }
                            }
                            NSUInteger align_mask = (rc->index_type == MTLIndexTypeUInt32) ? 3u : 1u;
                            ib_len &= ~align_mask;
                            fnRencIdx(renc_u, selRencIdx, (MTLPrimitiveType)rc->primitive_type,
                                      (NSUInteger)rc->index_count, (MTLIndexType)rc->index_type,
                                      ib_addr, ib_len,
                                      (NSUInteger)(rc->instance_count ? rc->instance_count : 1u),
                                      (NSInteger)rc->base_vertex, (NSUInteger)rc->base_instance);
                            loc_draws++;
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_DRAW_INDIRECT: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdDrawIndirect), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdDrawIndirect *rc = (const DeckMTL4CmdDrawIndirect *)rh;
                            if (__builtin_expect(!rc->indirect_buffer_handle && !rc->indirect_gpu_address, 0)) {
                                failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = rh->op; in_render = 0; break;
                            }
                            MTLGPUAddress addr = rc->indirect_gpu_address + rc->indirect_offset;
                            if (rc->indirect_buffer_handle) {
                                if (!rc->indirect_gpu_address) {
                                    uint64_t base_addr;
                                    if (rc->indirect_buffer_handle == last_ind_h && last_ind_addr) {
                                        base_addr = last_ind_addr;
                                    } else {
                                        base_addr = deck_mtl4_hcache_buf_addr(slot, rc->indirect_buffer_handle);
                                        last_ind_h = rc->indirect_buffer_handle;
                                        last_ind_addr = base_addr;
                                        DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(rc->indirect_buffer_handle));
                                    }
                                    addr = base_addr + rc->indirect_offset;
                                } else if (rc->indirect_buffer_handle != last_ind_h) {
                                    last_ind_h = rc->indirect_buffer_handle;
                                    last_ind_addr = rc->indirect_gpu_address;
                                    DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(rc->indirect_buffer_handle));
                                }
                            }
                            if (__builtin_expect(!addr || (addr & 3u) != 0, 0)) {
                                failed = DECK_MTL4_FB_INVALID_ARGS; bad_op = rh->op; in_render = 0; break;
                            }
                            fnRencDrwInd(renc_u, selRencDrwInd, (MTLPrimitiveType)rc->primitive_type, addr);
                            loc_draws++;
                            loc_ind_draws++;
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_DRAW_INDEXED_IND: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdDrawIndexedIndirect), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdDrawIndexedIndirect *rc = (const DeckMTL4CmdDrawIndexedIndirect *)rh;
                            if (__builtin_expect((!rc->index_buffer_handle && !rc->index_gpu_address) ||
                                                 (!rc->indirect_buffer_handle && !rc->indirect_gpu_address), 0)) {
                                failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = rh->op; in_render = 0; break;
                            }
                            MTLGPUAddress ib_addr = rc->index_gpu_address + rc->index_buffer_offset;
                            NSUInteger ib_len = (NSUInteger)rc->index_buffer_length;
                            if (rc->index_buffer_handle) {
                                if (!rc->index_gpu_address || !ib_len) {
                                    uint64_t cached_addr, cached_len;
                                    if (rc->index_buffer_handle == last_ib_h && last_ib_addr &&
                                        (ib_len || last_ib_len != 0)) {
                                        cached_addr = last_ib_addr;
                                        cached_len = last_ib_len;
                                    } else {
                                        cached_len = 0;
                                        cached_addr = deck_mtl4_hcache_buf_addr_len(slot, rc->index_buffer_handle, &cached_len);
                                        last_ib_h = rc->index_buffer_handle;
                                        last_ib_addr = cached_addr;
                                        last_ib_len = cached_len;
                                        DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(rc->index_buffer_handle));
                                    }
                                    if (!rc->index_gpu_address) ib_addr = cached_addr + rc->index_buffer_offset;
                                    if (!ib_len && cached_len > rc->index_buffer_offset)
                                        ib_len = (NSUInteger)(cached_len - rc->index_buffer_offset);
                                } else if (rc->index_buffer_handle != last_ib_h) {
                                    last_ib_h = rc->index_buffer_handle;
                                    last_ib_addr = rc->index_gpu_address;
                                    last_ib_len = 0;
                                    DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(rc->index_buffer_handle));
                                }
                            }
                            NSUInteger align_mask = (rc->index_type == MTLIndexTypeUInt32) ? 3u : 1u;
                            ib_len &= ~align_mask;
                            MTLGPUAddress ind_addr = rc->indirect_gpu_address + rc->indirect_offset;
                            if (rc->indirect_buffer_handle) {
                                if (!rc->indirect_gpu_address) {
                                    uint64_t base_addr;
                                    if (rc->indirect_buffer_handle == last_ind_h && last_ind_addr) {
                                        base_addr = last_ind_addr;
                                    } else {
                                        base_addr = deck_mtl4_hcache_buf_addr(slot, rc->indirect_buffer_handle);
                                        last_ind_h = rc->indirect_buffer_handle;
                                        last_ind_addr = base_addr;
                                        DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(rc->indirect_buffer_handle));
                                    }
                                    ind_addr = base_addr + rc->indirect_offset;
                                } else if (rc->indirect_buffer_handle != last_ind_h) {
                                    last_ind_h = rc->indirect_buffer_handle;
                                    last_ind_addr = rc->indirect_gpu_address;
                                    DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(rc->indirect_buffer_handle));
                                }
                            }
                            if (__builtin_expect(!ib_addr || !ind_addr || (ib_addr & align_mask) != 0 || (ind_addr & 3u) != 0, 0)) {
                                failed = DECK_MTL4_FB_INVALID_ARGS; bad_op = rh->op; in_render = 0; break;
                            }
                            fnRencIdxInd(renc_u, selRencIdxInd, (MTLPrimitiveType)rc->primitive_type,
                                         (MTLIndexType)rc->index_type, ib_addr, ib_len, ind_addr);
                            loc_draws++;
                            loc_ind_draws++;
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_SET_VIEWPORT: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdViewport), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdViewport *rc = (const DeckMTL4CmdViewport *)rh;
                            if (dedup && has_vp &&
                                cur_vp[0] == rc->origin_x && cur_vp[1] == rc->origin_y &&
                                cur_vp[2] == rc->width    && cur_vp[3] == rc->height &&
                                cur_vp[4] == rc->znear    && cur_vp[5] == rc->zfar) {
                                loc_dedup++; p += rsz; break;
                            }
                            cur_vp[0] = rc->origin_x; cur_vp[1] = rc->origin_y;
                            cur_vp[2] = rc->width;    cur_vp[3] = rc->height;
                            cur_vp[4] = rc->znear;    cur_vp[5] = rc->zfar;
                            has_vp = 1;
                            MTLViewport vp = { rc->origin_x, rc->origin_y, rc->width, rc->height, rc->znear, rc->zfar };
                            fnRencVp(renc_u, selRencVp, vp);
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_SET_VIEWPORTS: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdViewports), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdViewports *rc = (const DeckMTL4CmdViewports *)rh;
                            if (__builtin_expect(!rc->count || rsz < sizeof(*rc) + (uint64_t)rc->count * sizeof(MTLViewport), 0)) {
                                failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break;
                            }
                            has_vp = 0;
                            [renc_u setViewports:(const MTLViewport *)(rc + 1) count:rc->count];
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_SET_SCISSOR: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdScissor), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdScissor *rc = (const DeckMTL4CmdScissor *)rh;
                            if (dedup && has_sc &&
                                cur_sc[0] == rc->x && cur_sc[1] == rc->y &&
                                cur_sc[2] == rc->width && cur_sc[3] == rc->height) {
                                loc_dedup++; p += rsz; break;
                            }
                            cur_sc[0] = rc->x; cur_sc[1] = rc->y; cur_sc[2] = rc->width; cur_sc[3] = rc->height;
                            has_sc = 1;
                            MTLScissorRect sc = { (NSUInteger)rc->x, (NSUInteger)rc->y, (NSUInteger)rc->width, (NSUInteger)rc->height };
                            fnRencSc(renc_u, selRencSc, sc);
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_SET_SCISSORS: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdScissors), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdScissors *rc = (const DeckMTL4CmdScissors *)rh;
                            if (__builtin_expect(!rc->count || rsz < sizeof(*rc) + (uint64_t)rc->count * sizeof(MTLScissorRect), 0)) {
                                failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break;
                            }
                            has_sc = 0;
                            [renc_u setScissorRects:(const MTLScissorRect *)(rc + 1) count:rc->count];
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_SET_RASTERIZER: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdRasterizer), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdRasterizer *rc = (const DeckMTL4CmdRasterizer *)rh;
                            if (dedup && has_rast &&
                                cur_rast.fill_mode == rc->fill_mode && cur_rast.cull_mode == rc->cull_mode &&
                                cur_rast.depth_clip_mode == rc->depth_clip_mode && cur_rast.winding == rc->winding &&
                                cur_rast.depth_bias == rc->depth_bias && cur_rast.slope_scale == rc->slope_scale &&
                                cur_rast.depth_bias_clamp == rc->depth_bias_clamp) {
                                loc_dedup++; p += rsz; break;
                            }
                            if (!has_rast || cur_rast.fill_mode != rc->fill_mode)
                                fnRencFill(renc_u, selRencFill, (MTLTriangleFillMode)rc->fill_mode);
                            if (!has_rast || cur_rast.cull_mode != rc->cull_mode)
                                fnRencCull(renc_u, selRencCull, (MTLCullMode)rc->cull_mode);
                            if (!has_rast || cur_rast.depth_clip_mode != rc->depth_clip_mode)
                                fnRencDClip(renc_u, selRencDClip, (MTLDepthClipMode)rc->depth_clip_mode);
                            if (!has_rast || cur_rast.depth_bias != rc->depth_bias ||
                                cur_rast.slope_scale != rc->slope_scale || cur_rast.depth_bias_clamp != rc->depth_bias_clamp)
                                fnRencDBias(renc_u, selRencDBias, rc->depth_bias, rc->slope_scale, rc->depth_bias_clamp);
                            if (!has_rast || cur_rast.winding != rc->winding)
                                fnRencWind(renc_u, selRencWind, (MTLWinding)rc->winding);
                            cur_rast = *rc;
                            has_rast = 1;
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_SET_DSSO: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdDSSO), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdDSSO *rc = (const DeckMTL4CmdDSSO *)rh;
                            int did_work = 0;
                            if (!dedup || !has_dsso || cur_dsso != rc->dsso) {
                                fnRencDsso(renc_u, selRencDsso, DECK_MTL4_HANDLE_OBJ(rc->dsso));
                                cur_dsso = rc->dsso; has_dsso = 1; did_work = 1;
                            }
                            if (rc->set_stencil_ref && (!dedup || !has_stref || cur_stref != rc->stencil_ref)) {
                                fnRencStRef(renc_u, selRencStRef, rc->stencil_ref);
                                cur_stref = rc->stencil_ref; has_stref = 1; did_work = 1;
                            }
                            if (!did_work) loc_dedup++;
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_SET_BLEND_COLOR: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdBlendColor), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdBlendColor *rc = (const DeckMTL4CmdBlendColor *)rh;
                            int did_work = 0;
                            if (!dedup || !has_blend || cur_blend[0] != rc->r || cur_blend[1] != rc->g ||
                                cur_blend[2] != rc->b || cur_blend[3] != rc->a) {
                                fnRencBlend(renc_u, selRencBlend, rc->r, rc->g, rc->b, rc->a);
                                cur_blend[0] = rc->r; cur_blend[1] = rc->g; cur_blend[2] = rc->b; cur_blend[3] = rc->a;
                                has_blend = 1; did_work = 1;
                            }
                            if (rc->set_stencil_ref && (!dedup || !has_stref || cur_stref != rc->stencil_ref)) {
                                fnRencStRef(renc_u, selRencStRef, rc->stencil_ref);
                                cur_stref = rc->stencil_ref; has_stref = 1; did_work = 1;
                            }
                            if (!did_work) loc_dedup++;
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_SET_VISIBILITY: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdVisibility), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdVisibility *rc = (const DeckMTL4CmdVisibility *)rh;
                            if (__builtin_expect(rc->mode != MTLVisibilityResultModeDisabled && (rc->offset & 7u) != 0, 0)) {
                                failed = DECK_MTL4_FB_INVALID_ARGS; bad_op = rh->op; in_render = 0; break;
                            }
                            if (dedup && has_vis && cur_vis_mode == rc->mode &&
                                (rc->mode == MTLVisibilityResultModeDisabled || cur_vis_off == rc->offset)) {
                                loc_dedup++; p += rsz; break;
                            }
                            fnRencVis(renc_u, selRencVis, (MTLVisibilityResultMode)rc->mode, (NSUInteger)rc->offset);
                            cur_vis_mode = rc->mode; cur_vis_off = rc->offset; has_vis = 1;
                            if (rc->mode != MTLVisibilityResultModeDisabled) loc_vis++;
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_SET_STORE_ACTION: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdSetStoreAction), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdSetStoreAction *rc = (const DeckMTL4CmdSetStoreAction *)rh;
                            if (__builtin_expect(rc->store_action == MTLStoreActionUnknown, 0)) {
                                failed = DECK_MTL4_FB_STORE_UNKNOWN; bad_op = rh->op; in_render = 0; break;
                            }
                            if (rc->attachment < 8u) [renc_u setColorStoreAction:(MTLStoreAction)rc->store_action atIndex:rc->attachment];
                            else if (rc->attachment == 8u) [renc_u setDepthStoreAction:(MTLStoreAction)rc->store_action];
                            else if (rc->attachment == 9u) [renc_u setStencilStoreAction:(MTLStoreAction)rc->store_action];
                            else { failed = DECK_MTL4_FB_INVALID_ARGS; bad_op = rh->op; in_render = 0; break; }
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_BARRIER: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdBarrier), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdBarrier *rc = (const DeckMTL4CmdBarrier *)rh;
                            if (rc->kind == DECK_MTL4_BARRIER_INTRA_ENCODER) {
                                deck_mtl4_encoder_barrier(renc_u, 0, rc->after_stages, rc->before_stages, rc->visibility);
                                loc_intra_barriers++;
                            } else {
                                deck_mtl4_queue_barrier(renc_u, rc->kind == DECK_MTL4_BARRIER_QUEUE_PRODUCER,
                                                        rc->after_stages, rc->before_stages, rc->visibility);
                                loc_queue_barriers++;
                            }
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_RENDER_FENCE: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdFence), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdFence *rc = (const DeckMTL4CmdFence *)rh;
                            if (rc->fence_handle) {
                                DECK_MTL4_UNRETAINED id<MTLFence> f = DECK_MTL4_HANDLE_OBJ(rc->fence_handle);
                                MTLStages st = deck_mtl4_map_stages(rc->stages) & (MTLStageVertex | MTLStageFragment | MTLStageTile | MTLStageObject | MTLStageMesh);
                                if (!st) st = rc->is_update ? MTLStageFragment : MTLStageVertex;
                                if (rc->is_update) [renc_u updateFence:f afterEncoderStages:st];
                                else [renc_u waitForFence:f beforeEncoderStages:st];
                            }
                            p += rsz;
                            break;
                        }
                        case DECK_MTL4_OP_END_RENDER_PASS: {
                            if (__builtin_expect(rsz < sizeof(DeckMTL4CmdEndPass), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; in_render = 0; break; }
                            const DeckMTL4CmdEndPass *rc = (const DeckMTL4CmdEndPass *)rh;
                            const DeckMTL4CmdHeader *nh = ((uint64_t)(end - (p + rsz)) >= sizeof(DeckMTL4CmdHeader))
                                ? (const DeckMTL4CmdHeader *)(p + rsz) : NULL;
                            const int next_is_fx = (nh && nh->op == DECK_MTL4_OP_FX_TEMPORAL);
                            if (rc->prod_after_stages || next_is_fx) {
                                uint32_t after_stages = rc->prod_after_stages ? rc->prod_after_stages : (DECK_MTL4_STAGE_VERTEX | DECK_MTL4_STAGE_FRAGMENT);
                                uint32_t next_stages = rc->prod_before_queue_stages
                                    ? rc->prod_before_queue_stages
                                    : (next_is_fx ? DECK_MTL4_STAGE_ALL : deck_mtl4_infer_next_queue_stages(p + rsz, end));
                                deck_mtl4_queue_barrier(renc_u, 1, after_stages, next_stages,
                                                        rc->prod_visibility ? rc->prod_visibility : DECK_MTL4_VIS_DEVICE);
                                loc_queue_barriers++;
                            }
                            [renc endEncoding];
                            renc = nil;
                            p += rsz;
                            in_render = 0;
                            break;
                        }
                        case DECK_MTL4_OP_NOP:
                            p += rsz;
                            break;
                        default:
                            /* Non-render command encountered: hand back to outer loop without advancing p */
                            in_render = 0;
                            break;
                        }
                    }
                    break;
                }

                case DECK_MTL4_OP_END_RENDER_PASS: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdEndPass), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    if (renc) { [renc endEncoding]; renc = nil; }
                    p += sz;
                    break;
                }

                /* Render state commands issued outside an open render pass (e.g. pre-bound arg tables) */
                case DECK_MTL4_OP_RENDER_SET_PSO: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdSetPSO), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdSetPSO *c = (const DeckMTL4CmdSetPSO *)h;
                    if (!c->pso) { failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = h->op; break; }
                    p += sz;
                    break;
                }
                case DECK_MTL4_OP_RENDER_SET_VIEWPORT:
                    if (sz < sizeof(DeckMTL4CmdViewport)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    p += sz; break;
                case DECK_MTL4_OP_RENDER_SET_VIEWPORTS: {
                    if (sz < sizeof(DeckMTL4CmdViewports)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdViewports *c = (const DeckMTL4CmdViewports *)h;
                    if (!c->count || sz < sizeof(*c) + (uint64_t)c->count * sizeof(MTLViewport)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    p += sz; break;
                }
                case DECK_MTL4_OP_RENDER_SET_SCISSOR:
                    if (sz < sizeof(DeckMTL4CmdScissor)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    p += sz; break;
                case DECK_MTL4_OP_RENDER_SET_SCISSORS: {
                    if (sz < sizeof(DeckMTL4CmdScissors)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdScissors *c = (const DeckMTL4CmdScissors *)h;
                    if (!c->count || sz < sizeof(*c) + (uint64_t)c->count * sizeof(MTLScissorRect)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    p += sz; break;
                }
                case DECK_MTL4_OP_RENDER_SET_RASTERIZER:
                    if (sz < sizeof(DeckMTL4CmdRasterizer)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    p += sz; break;
                case DECK_MTL4_OP_RENDER_SET_DSSO:
                    if (sz < sizeof(DeckMTL4CmdDSSO)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    p += sz; break;
                case DECK_MTL4_OP_RENDER_SET_BLEND_COLOR:
                    if (sz < sizeof(DeckMTL4CmdBlendColor)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    p += sz; break;
                case DECK_MTL4_OP_RENDER_SET_VISIBILITY:
                    if (sz < sizeof(DeckMTL4CmdVisibility)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    p += sz; break;
                case DECK_MTL4_OP_RENDER_SET_STORE_ACTION: {
                    if (sz < sizeof(DeckMTL4CmdSetStoreAction)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdSetStoreAction *c = (const DeckMTL4CmdSetStoreAction *)h;
                    if (c->store_action == MTLStoreActionUnknown) { failed = DECK_MTL4_FB_STORE_UNKNOWN; bad_op = h->op; break; }
                    p += sz; break;
                }
                case DECK_MTL4_OP_RENDER_DRAW:
                    if (sz < sizeof(DeckMTL4CmdDraw)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    p += sz; break;
                case DECK_MTL4_OP_RENDER_DRAW_INDEXED: {
                    if (sz < sizeof(DeckMTL4CmdDrawIndexed)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdDrawIndexed *c = (const DeckMTL4CmdDrawIndexed *)h;
                    if (!c->index_buffer_handle && !c->index_gpu_address) { failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = h->op; break; }
                    p += sz; break;
                }
                case DECK_MTL4_OP_RENDER_DRAW_INDIRECT: {
                    if (sz < sizeof(DeckMTL4CmdDrawIndirect)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdDrawIndirect *c = (const DeckMTL4CmdDrawIndirect *)h;
                    if (!c->indirect_buffer_handle && !c->indirect_gpu_address) { failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = h->op; break; }
                    p += sz; break;
                }
                case DECK_MTL4_OP_RENDER_DRAW_INDEXED_IND: {
                    if (sz < sizeof(DeckMTL4CmdDrawIndexedIndirect)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdDrawIndexedIndirect *c = (const DeckMTL4CmdDrawIndexedIndirect *)h;
                    if ((!c->index_buffer_handle && !c->index_gpu_address) ||
                        (!c->indirect_buffer_handle && !c->indirect_gpu_address)) { failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = h->op; break; }
                    p += sz; break;
                }
                case DECK_MTL4_OP_RENDER_BARRIER:
                    if (sz < sizeof(DeckMTL4CmdBarrier)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    p += sz; break;
                case DECK_MTL4_OP_RENDER_FENCE:
                    if (sz < sizeof(DeckMTL4CmdFence)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    p += sz; break;

                case DECK_MTL4_OP_RENDER_SET_BUFFER:
                case DECK_MTL4_OP_COMPUTE_SET_BUFFER: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdSetBuffer), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdSetBuffer *c = (const DeckMTL4CmdSetBuffer *)h;
                    uint32_t idx = c->index;
                    if (__builtin_expect(idx >= DECK_MTL4_MAX_ARG_BUFFERS, 0)) {
                        failed = DECK_MTL4_FB_BIND_OUT_OF_RANGE; bad_op = h->op; break;
                    }
                    uint32_t stg = (h->op == DECK_MTL4_OP_COMPUTE_SET_BUFFER) ? 2u : (c->stage < 3u ? c->stage : 0u);
                    uint64_t base = c->gpu_address;
                    if (c->buffer_handle) {
                        if (!base) base = deck_mtl4_hcache_buf_addr(slot, c->buffer_handle);
                        DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(c->buffer_handle));
                    }
                    uint32_t bit = 1u << idx;
                    arg_bases[stg][idx] = base;
                    if (base) buf_base_v[stg] |= bit; else buf_base_v[stg] &= ~bit;
                    uint64_t addr = base + c->offset;
                    if (dedup && (buf_addr_v[stg] & bit) && arg_addrs[stg][idx] == addr) {
                        loc_dedup++; p += sz; break;
                    }
                    buf_addr_v[stg] |= bit;
                    arg_addrs[stg][idx] = addr;
                    fnArgAddr(arg_tbls[stg], selArgAddr, (MTLGPUAddress)addr, idx);
                    loc_binds++;
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_RENDER_SET_BUFFER_OFFSET:
                case DECK_MTL4_OP_COMPUTE_SET_BUFFER_OFFSET: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdSetBufferOffset), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdSetBufferOffset *c = (const DeckMTL4CmdSetBufferOffset *)h;
                    uint32_t idx = c->index;
                    if (__builtin_expect(idx >= DECK_MTL4_MAX_ARG_BUFFERS, 0)) {
                        failed = DECK_MTL4_FB_BIND_OUT_OF_RANGE; bad_op = h->op; break;
                    }
                    uint32_t stg = (h->op == DECK_MTL4_OP_COMPUTE_SET_BUFFER_OFFSET) ? 2u : (c->stage < 3u ? c->stage : 0u);
                    uint32_t bit = 1u << idx;
                    if ((buf_base_v[stg] & bit) != 0) {
                        uint64_t addr = arg_bases[stg][idx] + c->offset;
                        if (dedup && (buf_addr_v[stg] & bit) && arg_addrs[stg][idx] == addr) {
                            loc_dedup++; p += sz; break;
                        }
                        buf_addr_v[stg] |= bit;
                        arg_addrs[stg][idx] = addr;
                        fnArgAddr(arg_tbls[stg], selArgAddr, (MTLGPUAddress)addr, idx);
                        loc_binds++;
                    }
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_RENDER_SET_BYTES:
                case DECK_MTL4_OP_COMPUTE_SET_BYTES: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdSetBytes), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdSetBytes *c = (const DeckMTL4CmdSetBytes *)h;
                    uint32_t idx = c->index;
                    if (__builtin_expect(idx >= DECK_MTL4_MAX_ARG_BUFFERS, 0)) {
                        failed = DECK_MTL4_FB_BIND_OUT_OF_RANGE; bad_op = h->op; break;
                    }
                    if (__builtin_expect(sz < sizeof(*c) + (uint64_t)c->length, 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    uint32_t stg = (h->op == DECK_MTL4_OP_COMPUTE_SET_BYTES) ? 2u : (c->stage < 3u ? c->stage : 0u);
                    uint64_t gpu_addr = 0;
                    if (__builtin_expect(!deck_mtl4_slot_alloc_inline(slot, (const uint8_t *)(c + 1), c->length, &gpu_addr), 0)) {
                        if (!did_segment_commit && !retried_scratch && slot->scratch_cap < DECK_MTL4_SCRATCH_MAX) {
                            need_scratch_grow = 1;
                        } else {
                            failed = DECK_MTL4_FB_SCRATCH_OVERFLOW; bad_op = h->op;
                        }
                        break;
                    }
                    uint32_t bit = 1u << idx;
                    arg_bases[stg][idx] = gpu_addr;
                    arg_addrs[stg][idx] = gpu_addr;
                    buf_base_v[stg] |= bit;
                    buf_addr_v[stg] |= bit;
                    fnArgAddr(arg_tbls[stg], selArgAddr, (MTLGPUAddress)gpu_addr, idx);
                    loc_binds++;
                    loc_inline += c->length;
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_RENDER_SET_TEXTURE:
                case DECK_MTL4_OP_COMPUTE_SET_TEXTURE: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdSetTexture), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdSetTexture *c = (const DeckMTL4CmdSetTexture *)h;
                    uint32_t idx = c->index;
                    if (__builtin_expect(idx >= DECK_MTL4_MAX_ARG_TEXTURES, 0)) {
                        failed = DECK_MTL4_FB_BIND_OUT_OF_RANGE; bad_op = h->op; break;
                    }
                    uint32_t stg = (h->op == DECK_MTL4_OP_COMPUTE_SET_TEXTURE) ? 2u : (c->stage < 3u ? c->stage : 0u);
                    MTLResourceID rid = { c->resource_id };
                    if (c->texture_handle) {
                        if (!rid._impl) rid._impl = deck_mtl4_hcache_tex_rid(slot, c->texture_handle);
                        DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(c->texture_handle));
                    }
                    uint64_t tbit = 1ull << (idx & 63u);
                    uint32_t tw = idx >> 6;
                    if (dedup && (tex_v[stg][tw] & tbit) && arg_texs[stg][idx] == rid._impl) {
                        loc_dedup++; p += sz; break;
                    }
                    tex_v[stg][tw] |= tbit;
                    arg_texs[stg][idx] = rid._impl;
                    fnArgTex(arg_tbls[stg], selArgTex, rid, idx);
                    loc_binds++;
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_RENDER_SET_SAMPLER:
                case DECK_MTL4_OP_COMPUTE_SET_SAMPLER: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdSetSampler), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdSetSampler *c = (const DeckMTL4CmdSetSampler *)h;
                    uint32_t idx = c->index;
                    if (__builtin_expect(idx >= DECK_MTL4_MAX_ARG_SAMPLERS, 0)) {
                        failed = DECK_MTL4_FB_BIND_OUT_OF_RANGE; bad_op = h->op; break;
                    }
                    uint32_t stg = (h->op == DECK_MTL4_OP_COMPUTE_SET_SAMPLER) ? 2u : (c->stage < 3u ? c->stage : 0u);
                    MTLResourceID rid = { c->resource_id };
                    if (!rid._impl && c->sampler_handle) {
                        rid._impl = deck_mtl4_hcache_smp_rid(slot, c->sampler_handle);
                        if (__builtin_expect(!prevalidated && rid._impl == 0, 0)) {
                            failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = h->op; break;
                        }
                    }
                    uint16_t sbit = (uint16_t)(1u << idx);
                    if (dedup && (smp_v[stg] & sbit) && arg_smps[stg][idx] == rid._impl) {
                        loc_dedup++; p += sz; break;
                    }
                    smp_v[stg] |= sbit;
                    arg_smps[stg][idx] = rid._impl;
                    fnArgSmp(arg_tbls[stg], selArgSmp, rid, idx);
                    loc_binds++;
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_BEGIN_COMPUTE_PASS: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdBeginComputePass), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdBeginComputePass *c = (const DeckMTL4CmdBeginComputePass *)h;
                    if (renc) { [renc endEncoding]; renc = nil; }
                    if (cenc && (c->coalesce || (req->flags & DECK_MTL4_BATCH_FLAG_COALESCE_CS))) {
                        loc_cs_coalesced++;
                        if (c->wait_queue_stages) {
                            uint32_t after = c->wait_queue_stages & (DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT | DECK_MTL4_STAGE_ACCEL);
                            uint32_t before = c->wait_before_stages & (DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT | DECK_MTL4_STAGE_ACCEL);
                            if (after || before) {
                                deck_mtl4_encoder_barrier(cenc, 1,
                                                          after ? after : (DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT),
                                                          before ? before : (DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT),
                                                          c->wait_visibility ? c->wait_visibility : DECK_MTL4_VIS_DEVICE);
                                loc_intra_barriers++;
                            }
                        }
                        p += sz;
                        break;
                    }
                    if (cenc) { [cenc endEncoding]; cenc = nil; cur_cpso = 0; }
                    cenc = [cb computeCommandEncoder];
                    if (!cenc) { failed = DECK_MTL4_FB_ENCODER_FAILED; break; }
                    deck_mtl4_cache_cenc_imps(q, cenc);
                    loc_compute_enc++;
                    [cenc setArgumentTable:ct];
                    cur_cpso = 0;
                    if (c->wait_queue_stages || fx_post_barrier_pending) {
                        uint32_t wq = c->wait_queue_stages ? c->wait_queue_stages : DECK_MTL4_STAGE_ALL;
                        deck_mtl4_queue_barrier(cenc, 0, wq,
                                                c->wait_before_stages ? c->wait_before_stages : (DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT),
                                                c->wait_visibility ? c->wait_visibility : DECK_MTL4_VIS_DEVICE);
                        loc_queue_barriers++;
                        fx_post_barrier_pending = 0;
                    }
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_END_COMPUTE_PASS: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdEndPass), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdEndPass *c = (const DeckMTL4CmdEndPass *)h;
                    if (cenc) {
                        const DeckMTL4CmdHeader *nh = ((uint64_t)(end - (p + sz)) >= sizeof(DeckMTL4CmdHeader))
                            ? (const DeckMTL4CmdHeader *)(p + sz) : NULL;
                        const int next_is_fx = (nh && nh->op == DECK_MTL4_OP_FX_TEMPORAL);
                        if (c->prod_after_stages || next_is_fx) {
                            uint32_t after_stages = c->prod_after_stages ? c->prod_after_stages : (DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT);
                            uint32_t next_stages = c->prod_before_queue_stages
                                ? c->prod_before_queue_stages
                                : (next_is_fx ? DECK_MTL4_STAGE_ALL : deck_mtl4_infer_next_queue_stages(p + sz, end));
                            deck_mtl4_queue_barrier(cenc, 1, after_stages, next_stages,
                                                    c->prod_visibility ? c->prod_visibility : DECK_MTL4_VIS_DEVICE);
                            loc_queue_barriers++;
                        }
                        [cenc endEncoding];
                        cenc = nil;
                        cur_cpso = 0;
                    }
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_COMPUTE_SET_PSO: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdSetPSO), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdSetPSO *c = (const DeckMTL4CmdSetPSO *)h;
                    if (__builtin_expect(!c->pso, 0)) { failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = h->op; break; }
                    DECK_MTL4_ENSURE_CENC();
                    if (failed) break;
                    if (c->tg_width && c->tg_height && c->tg_depth)
                        cur_tg = MTLSizeMake(c->tg_width, c->tg_height, c->tg_depth);
                    if (dedup && cur_cpso == c->pso) { loc_dedup++; p += sz; break; }
                    cur_cpso = c->pso;
                    q->imp.fn_cenc_pso(cenc, q->imp.sel_cenc_pso, DECK_MTL4_HANDLE_OBJ(c->pso));
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_COMPUTE_DISPATCH:
                case DECK_MTL4_OP_COMPUTE_DISPATCH_THREADS: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdDispatch), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdDispatch *c = (const DeckMTL4CmdDispatch *)h;
                    if (cenc) {
                        MTLSize tg = (c->tgx && c->tgy && c->tgz) ? MTLSizeMake(c->tgx, c->tgy, c->tgz) : cur_tg;
                        MTLSize grid = MTLSizeMake(c->gx, c->gy, c->gz);
                        if (h->op == DECK_MTL4_OP_COMPUTE_DISPATCH)
                            q->imp.fn_cenc_dsp(cenc, q->imp.sel_cenc_dsp, grid, tg);
                        else
                            [cenc dispatchThreads:grid threadsPerThreadgroup:tg];
                        loc_disps++;
                    }
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_COMPUTE_DISPATCH_INDIRECT: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdDispatchIndirect), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdDispatchIndirect *c = (const DeckMTL4CmdDispatchIndirect *)h;
                    if (__builtin_expect(!c->indirect_buffer_handle && !c->indirect_gpu_address, 0)) {
                        failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = h->op; break;
                    }
                    if (cenc) {
                        MTLGPUAddress addr = c->indirect_gpu_address + c->indirect_offset;
                        if (c->indirect_buffer_handle) {
                            if (!c->indirect_gpu_address)
                                addr = deck_mtl4_hcache_buf_addr(slot, c->indirect_buffer_handle) + c->indirect_offset;
                            DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(c->indirect_buffer_handle));
                        }
                        if (__builtin_expect(!addr || (addr & 3u) != 0, 0)) {
                            failed = DECK_MTL4_FB_INVALID_ARGS; bad_op = h->op; break;
                        }
                        MTLSize tg = (c->tgx && c->tgy && c->tgz) ? MTLSizeMake(c->tgx, c->tgy, c->tgz) : cur_tg;
                        q->imp.fn_cenc_dsp_ind(cenc, q->imp.sel_cenc_dsp_ind, addr, tg);
                        loc_disps++;
                        loc_ind_disps++;
                    }
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_COMPUTE_BARRIER: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdBarrier), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdBarrier *c = (const DeckMTL4CmdBarrier *)h;
                    DECK_MTL4_ENSURE_CENC();
                    if (failed) break;
                    if (c->kind == DECK_MTL4_BARRIER_INTRA_ENCODER) {
                        deck_mtl4_encoder_barrier(cenc, 1, c->after_stages, c->before_stages, c->visibility);
                        loc_intra_barriers++;
                    } else {
                        deck_mtl4_queue_barrier(cenc, c->kind == DECK_MTL4_BARRIER_QUEUE_PRODUCER,
                                                c->after_stages, c->before_stages, c->visibility);
                        loc_queue_barriers++;
                    }
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_COMPUTE_FENCE: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdFence), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdFence *c = (const DeckMTL4CmdFence *)h;
                    if (cenc && c->fence_handle) {
                        DECK_MTL4_UNRETAINED id<MTLFence> f = DECK_MTL4_HANDLE_OBJ(c->fence_handle);
                        MTLStages st = deck_mtl4_map_stages(c->stages) & (MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure);
                        if (!st) st = MTLStageDispatch | MTLStageBlit;
                        if (c->is_update) [cenc updateFence:f afterEncoderStages:st];
                        else [cenc waitForFence:f beforeEncoderStages:st];
                    }
                    p += sz;
                    break;
                }

                /* Unified Compute+Blit copy commands */
                case DECK_MTL4_OP_COPY_BUFFER_TO_BUFFER: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdCopyB2B), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdCopyB2B *c = (const DeckMTL4CmdCopyB2B *)h;
                    if (__builtin_expect(!c->src_buffer || !c->dst_buffer, 0)) { failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = h->op; break; }
                    DECK_MTL4_ENSURE_CENC();
                    if (failed) break;
                    DECK_MTL4_UNRETAINED id<MTLBuffer> sb = DECK_MTL4_HANDLE_OBJ(c->src_buffer);
                    DECK_MTL4_UNRETAINED id<MTLBuffer> db = DECK_MTL4_HANDLE_OBJ(c->dst_buffer);
                    DECK_MTL4_AUTO_RES_TRACK(sb);
                    DECK_MTL4_AUTO_RES_TRACK(db);
                    [cenc copyFromBuffer:sb sourceOffset:(NSUInteger)c->src_offset
                                toBuffer:db destinationOffset:(NSUInteger)c->dst_offset
                                    size:(NSUInteger)c->size];
                    loc_copies++;
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_COPY_BUFFER_TO_TEXTURE: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdCopyB2T), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdCopyB2T *c = (const DeckMTL4CmdCopyB2T *)h;
                    if (__builtin_expect(!c->src_buffer || !c->dst_texture, 0)) { failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = h->op; break; }
                    DECK_MTL4_ENSURE_CENC();
                    if (failed) break;
                    DECK_MTL4_UNRETAINED id<MTLBuffer> sb = DECK_MTL4_HANDLE_OBJ(c->src_buffer);
                    DECK_MTL4_UNRETAINED id<MTLTexture> dt = DECK_MTL4_HANDLE_OBJ(c->dst_texture);
                    DECK_MTL4_AUTO_RES_TRACK(sb);
                    DECK_MTL4_AUTO_RES_TRACK(dt);
                    [cenc copyFromBuffer:sb sourceOffset:(NSUInteger)c->src_offset
                       sourceBytesPerRow:(NSUInteger)c->bytes_per_row
                     sourceBytesPerImage:(NSUInteger)c->bytes_per_image
                              sourceSize:MTLSizeMake((NSUInteger)c->size_w, (NSUInteger)c->size_h, (NSUInteger)c->size_d)
                               toTexture:dt
                        destinationSlice:(NSUInteger)c->dst_slice
                        destinationLevel:(NSUInteger)c->dst_level
                       destinationOrigin:MTLOriginMake((NSUInteger)c->dst_x, (NSUInteger)c->dst_y, (NSUInteger)c->dst_z)
                                 options:(MTLBlitOption)c->options];
                    loc_copies++;
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_COPY_TEXTURE_TO_BUFFER: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdCopyT2B), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdCopyT2B *c = (const DeckMTL4CmdCopyT2B *)h;
                    if (__builtin_expect(!c->src_texture || !c->dst_buffer, 0)) { failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = h->op; break; }
                    DECK_MTL4_ENSURE_CENC();
                    if (failed) break;
                    DECK_MTL4_UNRETAINED id<MTLTexture> st = DECK_MTL4_HANDLE_OBJ(c->src_texture);
                    DECK_MTL4_UNRETAINED id<MTLBuffer> db = DECK_MTL4_HANDLE_OBJ(c->dst_buffer);
                    DECK_MTL4_AUTO_RES_TRACK(st);
                    DECK_MTL4_AUTO_RES_TRACK(db);
                    [cenc copyFromTexture:st
                              sourceSlice:(NSUInteger)c->src_slice
                              sourceLevel:(NSUInteger)c->src_level
                             sourceOrigin:MTLOriginMake((NSUInteger)c->src_x, (NSUInteger)c->src_y, (NSUInteger)c->src_z)
                               sourceSize:MTLSizeMake((NSUInteger)c->size_w, (NSUInteger)c->size_h, (NSUInteger)c->size_d)
                                 toBuffer:db
                        destinationOffset:(NSUInteger)c->dst_offset
                   destinationBytesPerRow:(NSUInteger)c->bytes_per_row
                 destinationBytesPerImage:(NSUInteger)c->bytes_per_image
                                  options:(MTLBlitOption)c->options];
                    loc_copies++;
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_COPY_TEXTURE_TO_TEXTURE: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdCopyT2T), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdCopyT2T *c = (const DeckMTL4CmdCopyT2T *)h;
                    if (__builtin_expect(!c->src_texture || !c->dst_texture, 0)) { failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = h->op; break; }
                    DECK_MTL4_ENSURE_CENC();
                    if (failed) break;
                    DECK_MTL4_UNRETAINED id<MTLTexture> st = DECK_MTL4_HANDLE_OBJ(c->src_texture);
                    DECK_MTL4_UNRETAINED id<MTLTexture> dt = DECK_MTL4_HANDLE_OBJ(c->dst_texture);
                    DECK_MTL4_AUTO_RES_TRACK(st);
                    DECK_MTL4_AUTO_RES_TRACK(dt);
                    [cenc copyFromTexture:st
                              sourceSlice:(NSUInteger)c->src_slice
                              sourceLevel:(NSUInteger)c->src_level
                             sourceOrigin:MTLOriginMake((NSUInteger)c->src_x, (NSUInteger)c->src_y, (NSUInteger)c->src_z)
                               sourceSize:MTLSizeMake((NSUInteger)c->size_w, (NSUInteger)c->size_h, (NSUInteger)c->size_d)
                                toTexture:dt
                         destinationSlice:(NSUInteger)c->dst_slice
                         destinationLevel:(NSUInteger)c->dst_level
                        destinationOrigin:MTLOriginMake((NSUInteger)c->dst_x, (NSUInteger)c->dst_y, (NSUInteger)c->dst_z)];
                    loc_copies++;
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_FILL_BUFFER: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdFillBuffer), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdFillBuffer *c = (const DeckMTL4CmdFillBuffer *)h;
                    if (__builtin_expect(!c->buffer || !c->length, 0)) { failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = h->op; break; }
                    DECK_MTL4_ENSURE_CENC();
                    if (failed) break;
                    DECK_MTL4_UNRETAINED id<MTLBuffer> b = DECK_MTL4_HANDLE_OBJ(c->buffer);
                    DECK_MTL4_AUTO_RES_TRACK(b);
                    [cenc fillBuffer:b range:NSMakeRange((NSUInteger)c->offset, (NSUInteger)c->length) value:(uint8_t)c->value];
                    loc_copies++;
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_GENERATE_MIPMAPS: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdGenMipmaps), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdGenMipmaps *c = (const DeckMTL4CmdGenMipmaps *)h;
                    if (__builtin_expect(!c->texture, 0)) { failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = h->op; break; }
                    DECK_MTL4_ENSURE_CENC();
                    if (failed) break;
                    DECK_MTL4_UNRETAINED id<MTLTexture> tx = DECK_MTL4_HANDLE_OBJ(c->texture);
                    DECK_MTL4_AUTO_RES_TRACK(tx);
                    [cenc generateMipmapsForTexture:tx];
                    loc_copies++;
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_OPTIMIZE_TEXTURE: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdOptimizeTex), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdOptimizeTex *c = (const DeckMTL4CmdOptimizeTex *)h;
                    if (__builtin_expect(!c->texture, 0)) { failed = DECK_MTL4_FB_INVALID_RESOURCE; bad_op = h->op; break; }
                    DECK_MTL4_ENSURE_CENC();
                    if (failed) break;
                    DECK_MTL4_UNRETAINED id<MTLTexture> tx = DECK_MTL4_HANDLE_OBJ(c->texture);
                    DECK_MTL4_AUTO_RES_TRACK(tx);
                    if (c->for_cpu) {
                        if (c->has_subresource) [cenc optimizeContentsForCPUAccess:tx slice:c->slice level:c->level];
                        else [cenc optimizeContentsForCPUAccess:tx];
                    } else {
                        if (c->has_subresource) [cenc optimizeContentsForGPUAccess:tx slice:c->slice level:c->level];
                        else [cenc optimizeContentsForGPUAccess:tx];
                    }
                    loc_copies++;
                    p += sz;
                    break;
                }

                case DECK_MTL4_OP_SYNC_CALLBACK: {
                    if (is_prepare) {
                        failed = DECK_MTL4_FB_UNSUPPORTED_OP;
                        bad_op = h->op;
                        break;
                    }
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdSyncCallback), 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; break; }
                    const DeckMTL4CmdSyncCallback *c = (const DeckMTL4CmdSyncCallback *)h;
                    if (__builtin_expect(!c->fn_ptr, 0)) { failed = DECK_MTL4_FB_INVALID_ARGS; bad_op = h->op; break; }
                    if (renc) { [renc endEncoding]; renc = nil; }
                    if (cenc) { [cenc endEncoding]; cenc = nil; cur_cpso = 0; }
                    [cb endCommandBuffer];
                    cb_open = 0;

                    if (auto_res_dirty) {
                        id<MTLResidencySet> irset = DECK_MTL4_BORROW(q->internal_rset);
                        [irset commit];
                        [irset requestResidency];
                        auto_res_dirty = 0;
                    }
                    if (!did_segment_commit && req->wait_event_handle && req->wait_value) {
                        [m4q waitForEvent:DECK_MTL4_HANDLE_OBJ(req->wait_event_handle) value:req->wait_value];
                    }
                    if (pending_internal_wait) {
                        [m4q waitForEvent:iev value:pending_internal_wait];
                        pending_internal_wait = 0;
                    }
                    id<MTL4CommandBuffer> cb_seg[1] = { cb };
                    uint64_t sig_mid = ++q->next_serial;
                    deck_mtl4_commit_with_feedback_locked(
                        q, m4q, cb_seg, 1,
                        0, sig_mid, (!did_segment_commit ? req->wait_value : pending_internal_wait), 1u,
                        deck_mtl4_ev_signaled_safe(!did_segment_commit ? req->wait_event_handle : 0), nil);
                    [m4q signalEvent:iev value:sig_mid];
                    slot->in_flight_serial = sig_mid;
                    q->next_slot++;
                    did_segment_commit = 1;

                    uint64_t sig_after = ++q->next_serial;
                    DeckMTL4SyncCallbackFn fn = (DeckMTL4SyncCallbackFn)(uintptr_t)c->fn_ptr;
                    int cb_ok = fn((void *)(uintptr_t)c->ctx_ptr, q->internal_event, sig_mid, sig_after);
                    if (!cb_ok) {
                        failed = DECK_MTL4_FB_ENCODER_FAILED;
                        bad_op = h->op;
                        break;
                    }
                    pending_internal_wait = sig_after;
                    q->stats.segmented_handoffs++;
                    p += sz;

                    if (p < end) {
                        uint32_t next_err = 0;
                        DeckMTL4Slot *nslot = deck_mtl4_acquire_slot_locked(q, req->flags, &next_err);
                        if (!nslot) { failed = (int)next_err; break; }
                        slot = nslot;
                        alloc = DECK_MTL4_BORROW(slot->allocator);
                        cb = DECK_MTL4_BORROW(slot->cmdbuf);
                        vt = DECK_MTL4_BORROW(slot->vs_arg_table);
                        ft = DECK_MTL4_BORROW(slot->fs_arg_table);
                        ct = DECK_MTL4_BORROW(slot->cs_arg_table);
                        arg_tbls[0] = vt; arg_tbls[1] = ft; arg_tbls[2] = ct;
                        arg_bases[0] = slot->buf_base[0]; arg_bases[1] = slot->buf_base[1]; arg_bases[2] = slot->buf_base[2];
                        arg_addrs[0] = slot->buf_addr[0]; arg_addrs[1] = slot->buf_addr[1]; arg_addrs[2] = slot->buf_addr[2];
                        arg_texs[0]  = slot->tex_id[0];   arg_texs[1]  = slot->tex_id[1];   arg_texs[2]  = slot->tex_id[2];
                        arg_smps[0]  = slot->smp_id[0];   arg_smps[1]  = slot->smp_id[1];   arg_smps[2]  = slot->smp_id[2];
                        buf_base_v[0] = buf_base_v[1] = buf_base_v[2] = 0;
                        buf_addr_v[0] = buf_addr_v[1] = buf_addr_v[2] = 0;
                        memset(tex_v, 0, sizeof(tex_v));
                        smp_v[0] = smp_v[1] = smp_v[2] = 0;
                        deck_mtl4_hcache_reset(slot);
                        [cb beginCommandBufferWithAllocator:alloc];
                        cb_open = 1;
                    }
                    break;
                }

                case DECK_MTL4_OP_FX_TEMPORAL: {
                    if (__builtin_expect(sz < sizeof(DeckMTL4CmdFXTemporal), 0)) {
                        failed = DECK_MTL4_FB_INVALID_ARGS; bad_op = h->op; break;
                    }
#if defined(DECK_MTL4_ENABLE_METALFX) && (defined(__IPHONE_26_0) || defined(__MAC_26_0)) && __has_include(<MetalFX/MTL4FXTemporalScaler.h>)
                    const DeckMTL4CmdFXTemporal *c = (const DeckMTL4CmdFXTemporal *)h;
                    if (__builtin_expect(!c->seg.color_tex || !c->seg.depth_tex ||
                                         !c->seg.motion_tex || !c->seg.output_tex, 0)) {
                        failed = DECK_MTL4_FB_INVALID_ARGS; bad_op = h->op; break;
                    }
                    if (renc) { [renc endEncoding]; renc = nil; }
                    if (cenc) { [cenc endEncoding]; cenc = nil; cur_cpso = 0; }
                    DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(c->seg.color_tex));
                    DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(c->seg.depth_tex));
                    DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(c->seg.motion_tex));
                    DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(c->seg.output_tex));
                    if (c->seg.mask_tex)     DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(c->seg.mask_tex));
                    if (c->seg.exposure_tex) DECK_MTL4_AUTO_RES_TRACK(DECK_MTL4_HANDLE_OBJ(c->seg.exposure_tex));
                    if (auto_res_dirty) {
                        if (is_prepare) pthread_mutex_lock(&q->lock);
                        id<MTLResidencySet> irset = DECK_MTL4_BORROW(q->internal_rset);
                        [irset commit];
                        [irset requestResidency];
                        auto_res_dirty = 0;
                        if (is_prepare) pthread_mutex_unlock(&q->lock);
                    }
                    if (is_prepare) pthread_mutex_lock(&q->lock);
                    int fx_ok = deck_mtl4_encode_fx_temporal_locked(q, cb, &c->seg);
                    if (is_prepare) pthread_mutex_unlock(&q->lock);
                    if (!fx_ok) {
                        failed = DECK_MTL4_FB_UNSUPPORTED_OP;
                        bad_op = h->op;
                        break;
                    }
                    fx_post_barrier_pending = 1;
                    loc_queue_barriers++;
                    p += sz;
                    break;
#else
                    failed = DECK_MTL4_FB_UNSUPPORTED_OP;
                    bad_op = h->op;
                    break;
#endif
                }

                case DECK_MTL4_OP_FALLBACK_MARKER: {
                    const DeckMTL4CmdFallbackMarker *c = (const DeckMTL4CmdFallbackMarker *)h;
                    bad_op = (sz >= sizeof(*c) && c->original_op) ? c->original_op : h->op;
                    failed = (int)((sz >= sizeof(*c) && c->reason) ? c->reason : DECK_MTL4_FB_UNSUPPORTED_OP);
                    break;
                }

                default:
                    failed = DECK_MTL4_FB_UNSUPPORTED_OP;
                    bad_op = h->op;
                    break;
                }
            }
#undef DECK_MTL4_ENSURE_CENC
#undef DECK_MTL4_AUTO_RES_TRACK

            if (renc) { [renc endEncoding]; renc = nil; }
            if (cenc) { [cenc endEncoding]; cenc = nil; }
            if (cb_open) { [cb endCommandBuffer]; cb_open = 0; }

            if (need_scratch_grow) {
                [alloc reset];
                if (!is_prepare) q->stats = stats_snap;
            } else if (is_prepare) {
                uint64_t t_cpu1 = deck_mtl4_now_ns();
                pthread_mutex_lock(&q->lock);
                if (!failed) {
                    uint32_t pgen = q->next_prep_gen++;
                    pgen &= 0x00ffffffu;
                    if (!pgen) { pgen = 1u; q->next_prep_gen = 2u; }
                    DeckMTL4PreparedEntry *pe = &q->prepared[prep_idx];
                    pe->gen = pgen;
                    pe->pad = 0;
                    pe->slot_idx = slot_idx;
                    pe->auto_res_dirty = (uint32_t)auto_res_dirty;
                    pe->loc_draws = loc_draws;
                    pe->loc_ind_draws = loc_ind_draws;
                    pe->loc_disps = loc_disps;
                    pe->loc_ind_disps = loc_ind_disps;
                    pe->loc_copies = loc_copies;
                    pe->loc_binds = loc_binds;
                    pe->loc_inline = loc_inline;
                    pe->loc_vis = loc_vis;
                    pe->loc_resolves = loc_resolves;
                    pe->loc_dedup = loc_dedup;
                    pe->loc_render_enc = loc_render_enc;
                    pe->loc_compute_enc = loc_compute_enc;
                    pe->loc_cs_coalesced = loc_cs_coalesced;
                    pe->loc_intra_barriers = loc_intra_barriers;
                    pe->loc_queue_barriers = loc_queue_barriers;
                    pe->cpu_encode_ns = t_cpu1 - t_cpu0;
                    *out_prep_token = (pgen << 8) | (uint32_t)(prep_idx + 1);
                } else {
                    [alloc reset];
                    slot->in_flight_serial = 0;
                    memset(&q->prepared[prep_idx], 0, sizeof(q->prepared[prep_idx]));
                    q->stats.batches_fallback++;
                    q->stats.last_fallback_reason = (uint64_t)failed;
                    q->stats.last_unsupported_op = bad_op;
                }
                pthread_mutex_unlock(&q->lock);
            } else if (!failed) {
                q->stats.draw_calls                 += loc_draws;
                q->stats.indirect_draws             += loc_ind_draws;
                q->stats.compute_dispatches         += loc_disps;
                q->stats.indirect_dispatches        += loc_ind_disps;
                q->stats.copy_ops                   += loc_copies;
                q->stats.arg_table_binds            += loc_binds;
                q->stats.inline_bytes_written       += loc_inline;
                q->stats.visibility_queries         += loc_vis;
                q->stats.msaa_resolves              += loc_resolves;
                q->stats.state_dedup_hits           += loc_dedup;
                q->stats.render_encoders            += loc_render_enc;
                q->stats.compute_encoders           += loc_compute_enc;
                q->stats.compute_encoders_coalesced += loc_cs_coalesced;
                q->stats.intra_encoder_barriers     += loc_intra_barriers;
                q->stats.queue_barriers             += loc_queue_barriers;

                if (auto_res_dirty) {
                    id<MTLResidencySet> irset = DECK_MTL4_BORROW(q->internal_rset);
                    [irset commit];
                    [irset requestResidency];
                    auto_res_dirty = 0;
                }
                if (!did_segment_commit && req->wait_event_handle && req->wait_value) {
                    [m4q waitForEvent:DECK_MTL4_HANDLE_OBJ(req->wait_event_handle) value:req->wait_value];
                }
                if (pending_internal_wait) {
                    [m4q waitForEvent:iev value:pending_internal_wait];
                    pending_internal_wait = 0;
                }
                if (p == end && did_segment_commit && slot->in_flight_serial != 0) {
                    /* Stream ended immediately after SYNC_CALLBACK; queue already waited on sig_after */
                    serial = ++q->next_serial;
                    [m4q signalEvent:iev value:serial];
                } else {
                    id<MTL4CommandBuffer> cb_arr[1] = { cb };
                    serial = ++q->next_serial;
                    if (measure_gpu) fb_sem = dispatch_semaphore_create(0);
                    fb_ring_idx = deck_mtl4_commit_with_feedback_locked(
                        q, m4q, cb_arr, 1,
                        req->signal_value, serial, req->wait_value,
                        (uint32_t)(loc_render_enc + loc_compute_enc),
                        deck_mtl4_ev_signaled_safe(req->wait_event_handle), fb_sem);
                    [m4q signalEvent:iev value:serial];
                    slot->in_flight_serial = serial;
                    q->next_slot++;
                }

                if (req->signal_event_handle && req->signal_value) {
                    [m4q signalEvent:DECK_MTL4_HANDLE_OBJ(req->signal_event_handle) value:req->signal_value];
                }
                q->stats.batches_submitted++;
            } else {
                if (!did_segment_commit) {
                    [alloc reset];
                    q->stats = stats_snap;
                }
                q->stats.batches_fallback++;
                q->stats.last_fallback_reason = (uint64_t)failed;
                q->stats.last_unsupported_op = bad_op;
            }
        }

        if (need_scratch_grow) {
            uint32_t scratch_need = 0, vbad = 0;
            uint32_t fb = deck_mtl4_validate_batch(cmds, cmds_bytes, &scratch_need, &vbad);
            int grown = 0;
            if (fb == DECK_MTL4_FB_NONE) {
                if (is_prepare) pthread_mutex_lock(&q->lock);
                grown = deck_mtl4_ensure_slot_scratch(q, slot, scratch_need);
                if (is_prepare) pthread_mutex_unlock(&q->lock);
            }
            if (fb != DECK_MTL4_FB_NONE || !grown) {
                failed = fb ? (int)fb : DECK_MTL4_FB_SCRATCH_OVERFLOW;
                bad_op = vbad;
                if (is_prepare) pthread_mutex_lock(&q->lock);
                if (is_prepare) {
                    slot->in_flight_serial = 0;
                    memset(&q->prepared[prep_idx], 0, sizeof(q->prepared[prep_idx]));
                }
                q->stats.batches_fallback++;
                q->stats.last_fallback_reason = (uint64_t)failed;
                q->stats.last_unsupported_op = bad_op;
                pthread_mutex_unlock(&q->lock);
                req->out_fallback_reason = (uint32_t)failed;
                req->out_unsupported_op = bad_op;
                return 0;
            }
            slot->scratch_used = 0;
            retried_scratch = 1;
            goto retry_single_pass;
        }

        if (is_prepare) {
            if (failed) {
                req->out_fallback_reason = (uint32_t)failed;
                req->out_unsupported_op = bad_op;
                return 0;
            }
            return 1;
        }

        uint64_t t_cpu1 = deck_mtl4_now_ns();
        q->stats.total_cpu_encode_ns += (t_cpu1 - t_cpu0);
        pthread_mutex_unlock(&q->lock);

        if (failed) {
            req->out_fallback_reason = (uint32_t)failed;
            req->out_unsupported_op = bad_op;
            return 0;
        }

        req->out_completion_serial = serial;
        if (wait_complete || measure_gpu) {
            [iev waitUntilSignaledValue:serial timeoutMS:10000u];
            if (measure_gpu && fb_sem) {
                long waited = dispatch_semaphore_wait(fb_sem, dispatch_time(DISPATCH_TIME_NOW, 10LL * NSEC_PER_SEC));
                if (waited == 0 && q->fb) {
                    os_unfair_lock_lock(&q->fb->ring_lock);
                    const DeckMTL4SubmitTrace *e = &q->fb->ring[fb_ring_idx];
                    if (e->internal_serial == serial && e->done) {
                        req->out_gpu_start_s = e->gpu_start_s;
                        req->out_gpu_end_s = e->gpu_end_s;
                    }
                    os_unfair_lock_unlock(&q->fb->ring_lock);
                }
            }
        }
        if (fb_sem) DECK_MTL4_LOCAL_RELEASE(fb_sem);
        return 1;
    }
#endif
    req->out_fallback_reason = DECK_MTL4_FB_UNAVAILABLE;
    return 0;
}

static int deck_mtl4_execute_batch(DeckMTL4Queue *q, DeckMTL4BatchReq *req) {
    return deck_mtl4_execute_batch_impl(q, req, NULL);
}

static DECK_MTL4_UNUSED int deck_mtl4_commit_prepared(DeckMTL4Queue *q, const DeckMTL4CommitPreparedReq *req) {
    if (!q || q->magic != DECK_MTL4_QUEUE_MAGIC || !req || !req->prepared_token) return 0;
#if defined(__IPHONE_26_0) || defined(__MAC_26_0)
    if (@available(iOS 26.0, macOS 26.0, *)) {
        uint32_t tok = req->prepared_token;
        uint32_t idx = (tok & 0xffu);
        uint32_t gen = (tok >> 8);
        if (!idx || idx > DECK_MTL4_MAX_PREPARED || !gen) return 0;
        idx -= 1u;

        pthread_mutex_lock(&q->lock);
        DeckMTL4PreparedEntry *pe = &q->prepared[idx];
        if (pe->gen != gen) {
            pthread_mutex_unlock(&q->lock);
            return 0;
        }
        DeckMTL4PreparedEntry entry = *pe;
        memset(pe, 0, sizeof(*pe));
        if (entry.slot_idx >= q->slot_count) {
            pthread_mutex_unlock(&q->lock);
            return 0;
        }
        DeckMTL4Slot *slot = &q->slots[entry.slot_idx];
        if ((req->flags & DECK_MTL4_COMMIT_FLAG_CANCEL) ||
            (q->fb && atomic_load_explicit(&q->fb->faulted, memory_order_acquire))) {
            int was_faulted = !(req->flags & DECK_MTL4_COMMIT_FLAG_CANCEL);
            if (slot->allocator) {
                [(id<MTL4CommandAllocator>)DECK_MTL4_BORROW(slot->allocator) reset];
                q->stats.allocator_resets++;
            }
            slot->in_flight_serial = 0;
            if (was_faulted) {
                q->stats.batches_fallback++;
                q->stats.last_fallback_reason = DECK_MTL4_FB_DISABLED;
            }
            pthread_mutex_unlock(&q->lock);
            return was_faulted ? 0 : 1;
        }
        @autoreleasepool {
            if (entry.auto_res_dirty && q->internal_rset) {
                id<MTLResidencySet> irset = DECK_MTL4_BORROW(q->internal_rset);
                [irset commit];
                [irset requestResidency];
            }
            DECK_MTL4_UNRETAINED id<MTL4CommandQueue> m4q = DECK_MTL4_BORROW(q->queue);
            DECK_MTL4_UNRETAINED id<MTLSharedEvent> iev = DECK_MTL4_BORROW(q->internal_event);
            if (req->wait_event_handle && req->wait_value) {
                [m4q waitForEvent:DECK_MTL4_HANDLE_OBJ(req->wait_event_handle) value:req->wait_value];
            }
            id<MTL4CommandBuffer> cb_arr[1] = { DECK_MTL4_BORROW(slot->cmdbuf) };
            uint64_t serial = ++q->next_serial;
            deck_mtl4_commit_with_feedback_locked(
                q, m4q, cb_arr, 1,
                req->signal_value, serial, req->wait_value,
                (uint32_t)(entry.loc_render_enc + entry.loc_compute_enc),
                deck_mtl4_ev_signaled_safe(req->wait_event_handle), nil);
            [m4q signalEvent:iev value:serial];
            slot->in_flight_serial = serial;
            q->next_slot++;
            if (req->signal_event_handle && req->signal_value) {
                [m4q signalEvent:DECK_MTL4_HANDLE_OBJ(req->signal_event_handle) value:req->signal_value];
            }
        }
        q->stats.draw_calls                 += entry.loc_draws;
        q->stats.indirect_draws             += entry.loc_ind_draws;
        q->stats.compute_dispatches         += entry.loc_disps;
        q->stats.indirect_dispatches        += entry.loc_ind_disps;
        q->stats.copy_ops                   += entry.loc_copies;
        q->stats.arg_table_binds            += entry.loc_binds;
        q->stats.inline_bytes_written       += entry.loc_inline;
        q->stats.visibility_queries         += entry.loc_vis;
        q->stats.msaa_resolves              += entry.loc_resolves;
        q->stats.state_dedup_hits           += entry.loc_dedup;
        q->stats.render_encoders            += entry.loc_render_enc;
        q->stats.compute_encoders           += entry.loc_compute_enc;
        q->stats.compute_encoders_coalesced += entry.loc_cs_coalesced;
        q->stats.intra_encoder_barriers     += entry.loc_intra_barriers;
        q->stats.queue_barriers             += entry.loc_queue_barriers;
        q->stats.total_cpu_encode_ns        += entry.cpu_encode_ns;
        q->stats.batches_submitted++;
        pthread_mutex_unlock(&q->lock);
        return 1;
    }
#endif
    return 0;
}

static DECK_MTL4_UNUSED int deck_mtl4_query_fx_caps(id<MTLDevice> device, DeckMTL4FXQueryReq *out) {
    if (!out) return 0;
    out->out_available = 0;
    out->out_temporal = 0;
    out->out_spatial = 0;
    out->out_compiler = 0;
#if defined(DECK_MTL4_ENABLE_METALFX) && (defined(__IPHONE_26_0) || defined(__MAC_26_0))
    if (!device) return 0;
    if (@available(iOS 26.0, macOS 26.0, *)) {
        if (![device supportsFamily:MTLGPUFamilyMetal4]) return 1;
        out->out_available = 1;
        if ([device respondsToSelector:@selector(newCompilerWithDescriptor:error:)])
            out->out_compiler = 1;
#if __has_include(<MetalFX/MTL4FXTemporalScaler.h>)
        if ([MTLFXTemporalScalerDescriptor supportsDevice:device] &&
            [MTLFXTemporalScalerDescriptor instancesRespondToSelector:@selector(newTemporalScalerWithDevice:compiler:)])
            out->out_temporal = 1;
#endif
#if __has_include(<MetalFX/MTL4FXSpatialScaler.h>)
        if ([MTLFXSpatialScalerDescriptor supportsDevice:device] &&
            [MTLFXSpatialScalerDescriptor instancesRespondToSelector:@selector(newSpatialScalerWithDevice:compiler:)])
            out->out_spatial = 1;
#endif
        return 1;
    }
#endif
    (void)device;
    return 0;
}

/* ---- Lightweight Batch Builder Helpers ---------------------------------- */
typedef struct DeckMTL4BatchBuilder {
    uint8_t *buf;
    size_t   cap;
    size_t   used;
    int      owned;
    int      oom;
} DeckMTL4BatchBuilder;

static inline void deck_mtl4_bb_init(DeckMTL4BatchBuilder *bb, void *storage, size_t cap) {
    bb->buf = (uint8_t *)storage;
    bb->cap = cap;
    bb->used = 0;
    bb->owned = 0;
    bb->oom = 0;
}

static inline void deck_mtl4_bb_init_heap(DeckMTL4BatchBuilder *bb, size_t initial_cap) {
    if (initial_cap < 4096) initial_cap = 4096;
    bb->buf = (uint8_t *)malloc(initial_cap);
    bb->cap = bb->buf ? initial_cap : 0;
    bb->used = 0;
    bb->owned = 1;
    bb->oom = bb->buf ? 0 : 1;
}

static inline void deck_mtl4_bb_reset(DeckMTL4BatchBuilder *bb) {
    bb->used = 0;
    bb->oom = 0;
}

static inline void deck_mtl4_bb_destroy(DeckMTL4BatchBuilder *bb) {
    if (bb->owned && bb->buf) free(bb->buf);
    bb->buf = NULL;
    bb->cap = 0;
    bb->used = 0;
    bb->owned = 0;
    bb->oom = 0;
}

static inline void *deck_mtl4_bb_append(DeckMTL4BatchBuilder *bb, uint16_t op, size_t bytes) {
    size_t sz = (bytes + 7u) & ~(size_t)7u;
    if (bb->oom) return NULL;
    if (bb->used + sz > bb->cap) {
        if (!bb->owned) { bb->oom = 1; return NULL; }
        size_t ncap = bb->cap ? bb->cap : 4096;
        while (ncap < bb->used + sz) ncap <<= 1;
        if (ncap > (64u * 1024u * 1024u)) { bb->oom = 1; return NULL; }
        uint8_t *nb = (uint8_t *)realloc(bb->buf, ncap);
        if (!nb) { bb->oom = 1; return NULL; }
        bb->buf = nb;
        bb->cap = ncap;
    }
    uint8_t *dst = bb->buf + bb->used;
    memset(dst, 0, sz);
    DeckMTL4CmdHeader *h = (DeckMTL4CmdHeader *)dst;
    h->op = op;
    h->flags = 0;
    h->size = (uint32_t)sz;
    bb->used += sz;
    return dst;
}

static inline int deck_mtl4_queue_acquire_bb(DeckMTL4Queue *q, DeckMTL4BatchBuilder *bb) {
    if (q && q->magic == DECK_MTL4_QUEUE_MAGIC) {
        pthread_mutex_lock(&q->bb_lock);
        for (int i = 0; i < (int)DECK_MTL4_BB_POOL_SIZE; i++) {
            if (!q->bb_pool[i].in_use) {
                q->bb_pool[i].in_use = 1u;
                uint8_t *buf = q->bb_pool[i].buf;
                size_t cap = q->bb_pool[i].cap;
                q->bb_pool[i].buf = NULL;
                q->bb_pool[i].cap = 0;
                pthread_mutex_unlock(&q->bb_lock);
                if (!buf) {
                    buf = (uint8_t *)malloc(DECK_MTL4_BB_DEFAULT_CAP);
                    cap = buf ? DECK_MTL4_BB_DEFAULT_CAP : 0;
                }
                bb->buf = buf;
                bb->cap = cap;
                bb->used = 0;
                bb->owned = 1;
                bb->oom = buf ? 0 : 1;
                return i;
            }
        }
        pthread_mutex_unlock(&q->bb_lock);
    }
    deck_mtl4_bb_init_heap(bb, DECK_MTL4_BB_DEFAULT_CAP);
    return -1;
}

static inline void deck_mtl4_queue_release_bb(DeckMTL4Queue *q, DeckMTL4BatchBuilder *bb, int pool_idx) {
    if (pool_idx < 0 || !q || q->magic != DECK_MTL4_QUEUE_MAGIC) {
        deck_mtl4_bb_destroy(bb);
        return;
    }
    uint8_t *buf = bb->buf;
    size_t cap = bb->cap;
    if (cap > DECK_MTL4_BB_SHRINK_CAP) {
        free(buf);
        buf = NULL;
        cap = 0;
    }
    pthread_mutex_lock(&q->bb_lock);
    q->bb_pool[pool_idx].buf = buf;
    q->bb_pool[pool_idx].cap = cap;
    q->bb_pool[pool_idx].in_use = 0;
    pthread_mutex_unlock(&q->bb_lock);
    bb->buf = NULL;
    bb->cap = 0;
    bb->used = 0;
    bb->owned = 0;
    bb->oom = 0;
}

/* ---- Optional WineMetal Chain Translator (enabled when winemetal.h seen) */
#if defined(DECK_MTL4_ENABLE_WMT_TRANSLATOR) && (defined(__IPHONE_26_0) || defined(__MAC_26_0))

static int deck_mtl4_translate_wmt_render_chain(DeckMTL4BatchBuilder *bb,
                                                const struct wmtcmd_base *head,
                                                uint32_t *out_bad_op) {
    for (const struct wmtcmd_base *c = head; c; c = (const struct wmtcmd_base *)c->next.ptr) {
        switch ((enum WMTRenderCommandType)c->type) {
        case WMTRenderCommandNop:
        case WMTRenderCommandUseResource:
            /* Residency is handled by MTLResidencySet in Metal 4. */
            break;
        case WMTRenderCommandSetPSO: {
            const struct wmtcmd_render_setpso *s = (const struct wmtcmd_render_setpso *)c;
            DeckMTL4CmdSetPSO *d = (DeckMTL4CmdSetPSO *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_SET_PSO, sizeof(*d));
            if (!d) return 0;
            d->pso = (uint64_t)s->pso;
            break;
        }
        case WMTRenderCommandSetVertexBuffer:
        case WMTRenderCommandSetFragmentBuffer: {
            const struct wmtcmd_render_setbuffer *s = (const struct wmtcmd_render_setbuffer *)c;
            DeckMTL4CmdSetBuffer *d = (DeckMTL4CmdSetBuffer *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_SET_BUFFER, sizeof(*d));
            if (!d) return 0;
            d->stage = (c->type == WMTRenderCommandSetVertexBuffer) ? DECK_MTL4_SHADER_VERTEX : DECK_MTL4_SHADER_FRAGMENT;
            d->index = s->index;
            d->buffer_handle = (uint64_t)s->buffer;
            d->offset = s->offset;
            break;
        }
        case WMTRenderCommandSetVertexBufferOffset:
        case WMTRenderCommandSetFragmentBufferOffset: {
            const struct wmtcmd_render_setbufferoffset *s = (const struct wmtcmd_render_setbufferoffset *)c;
            DeckMTL4CmdSetBufferOffset *d = (DeckMTL4CmdSetBufferOffset *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_SET_BUFFER_OFFSET, sizeof(*d));
            if (!d) return 0;
            d->stage = (c->type == WMTRenderCommandSetVertexBufferOffset) ? DECK_MTL4_SHADER_VERTEX : DECK_MTL4_SHADER_FRAGMENT;
            d->index = s->index;
            d->offset = s->offset;
            break;
        }
        case WMTRenderCommandSetFragmentBytes: {
            const struct wmtcmd_render_setbytes *s = (const struct wmtcmd_render_setbytes *)c;
            DeckMTL4CmdSetBytes *d = (DeckMTL4CmdSetBytes *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_SET_BYTES, sizeof(*d) + (size_t)s->length);
            if (!d) return 0;
            d->stage = DECK_MTL4_SHADER_FRAGMENT;
            d->index = s->index;
            d->length = (uint32_t)s->length;
            if (s->length && s->bytes.ptr) memcpy(d + 1, s->bytes.ptr, (size_t)s->length);
            break;
        }
        case WMTRenderCommandSetVertexTexture:
        case WMTRenderCommandSetFragmentTexture: {
            const struct wmtcmd_render_settexture *s = (const struct wmtcmd_render_settexture *)c;
            DeckMTL4CmdSetTexture *d = (DeckMTL4CmdSetTexture *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_SET_TEXTURE, sizeof(*d));
            if (!d) return 0;
            d->stage = (c->type == WMTRenderCommandSetVertexTexture) ? DECK_MTL4_SHADER_VERTEX : DECK_MTL4_SHADER_FRAGMENT;
            d->index = s->index;
            d->texture_handle = (uint64_t)s->texture;
            break;
        }
        case WMTRenderCommandSetVertexSamplerState:
        case WMTRenderCommandSetFragmentSamplerState: {
            const struct wmtcmd_render_setsamplerstate *s = (const struct wmtcmd_render_setsamplerstate *)c;
            DeckMTL4CmdSetSampler *d = (DeckMTL4CmdSetSampler *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_SET_SAMPLER, sizeof(*d));
            if (!d) return 0;
            d->stage = (c->type == WMTRenderCommandSetVertexSamplerState) ? DECK_MTL4_SHADER_VERTEX : DECK_MTL4_SHADER_FRAGMENT;
            d->index = s->index;
            d->sampler_handle = (uint64_t)s->sampler;
            break;
        }
        case WMTRenderCommandSetRasterizerState: {
            const struct wmtcmd_render_setrasterizerstate *s = (const struct wmtcmd_render_setrasterizerstate *)c;
            DeckMTL4CmdRasterizer *d = (DeckMTL4CmdRasterizer *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_SET_RASTERIZER, sizeof(*d));
            if (!d) return 0;
            d->fill_mode = s->fill_mode;
            d->cull_mode = s->cull_mode;
            d->depth_clip_mode = s->depth_clip_mode;
            d->winding = s->winding;
            d->depth_bias = s->depth_bias;
            d->slope_scale = s->scole_scale;
            d->depth_bias_clamp = s->depth_bias_clamp;
            break;
        }
        case WMTRenderCommandSetViewport: {
            const struct wmtcmd_render_setviewport *s = (const struct wmtcmd_render_setviewport *)c;
            DeckMTL4CmdViewport *d = (DeckMTL4CmdViewport *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_SET_VIEWPORT, sizeof(*d));
            if (!d) return 0;
            d->origin_x = s->viewport.originX; d->origin_y = s->viewport.originY;
            d->width = s->viewport.width; d->height = s->viewport.height;
            d->znear = s->viewport.znear; d->zfar = s->viewport.zfar;
            break;
        }
        case WMTRenderCommandSetViewports: {
            const struct wmtcmd_render_setviewports *s = (const struct wmtcmd_render_setviewports *)c;
            size_t bytes = (size_t)s->viewport_count * sizeof(struct WMTViewport);
            DeckMTL4CmdViewports *d = (DeckMTL4CmdViewports *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_SET_VIEWPORTS, sizeof(*d) + bytes);
            if (!d) return 0;
            d->count = s->viewport_count;
            if (bytes && s->viewports.ptr) memcpy(d + 1, s->viewports.ptr, bytes);
            break;
        }
        case WMTRenderCommandSetScissorRect: {
            const struct wmtcmd_render_setscissorrect *s = (const struct wmtcmd_render_setscissorrect *)c;
            DeckMTL4CmdScissor *d = (DeckMTL4CmdScissor *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_SET_SCISSOR, sizeof(*d));
            if (!d) return 0;
            d->x = s->scissor_rect.x; d->y = s->scissor_rect.y;
            d->width = s->scissor_rect.width; d->height = s->scissor_rect.height;
            break;
        }
        case WMTRenderCommandSetScissorRects: {
            const struct wmtcmd_render_setscissorrects *s = (const struct wmtcmd_render_setscissorrects *)c;
            size_t bytes = (size_t)s->rect_count * sizeof(struct WMTScissorRect);
            DeckMTL4CmdScissors *d = (DeckMTL4CmdScissors *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_SET_SCISSORS, sizeof(*d) + bytes);
            if (!d) return 0;
            d->count = s->rect_count;
            if (bytes && s->scissor_rects.ptr) memcpy(d + 1, s->scissor_rects.ptr, bytes);
            break;
        }
        case WMTRenderCommandSetDSSO: {
            const struct wmtcmd_render_setdsso *s = (const struct wmtcmd_render_setdsso *)c;
            DeckMTL4CmdDSSO *d = (DeckMTL4CmdDSSO *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_SET_DSSO, sizeof(*d));
            if (!d) return 0;
            d->dsso = (uint64_t)s->dsso;
            d->stencil_ref = s->stencil_ref;
            d->set_stencil_ref = 1;
            break;
        }
        case WMTRenderCommandSetBlendFactor:
        case WMTRenderCommandSetBlendFactorAndStencilRef: {
            const struct wmtcmd_render_setblendcolor *s = (const struct wmtcmd_render_setblendcolor *)c;
            DeckMTL4CmdBlendColor *d = (DeckMTL4CmdBlendColor *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_SET_BLEND_COLOR, sizeof(*d));
            if (!d) return 0;
            d->r = s->red; d->g = s->green; d->b = s->blue; d->a = s->alpha;
            d->stencil_ref = s->stencil_ref;
            d->set_stencil_ref = (c->type == WMTRenderCommandSetBlendFactorAndStencilRef) ? 1u : 0u;
            break;
        }
        case WMTRenderCommandSetVisibilityMode: {
            const struct wmtcmd_render_setvisibilitymode *s = (const struct wmtcmd_render_setvisibilitymode *)c;
            DeckMTL4CmdVisibility *d = (DeckMTL4CmdVisibility *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_SET_VISIBILITY, sizeof(*d));
            if (!d) return 0;
            d->offset = s->offset;
            d->mode = s->mode;
            break;
        }
        case WMTRenderCommandDraw: {
            const struct wmtcmd_render_draw *s = (const struct wmtcmd_render_draw *)c;
            DeckMTL4CmdDraw *d = (DeckMTL4CmdDraw *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_DRAW, sizeof(*d));
            if (!d) return 0;
            d->primitive_type = s->primitive_type;
            d->vertex_start = s->vertex_start;
            d->vertex_count = s->vertex_count;
            d->instance_count = s->instance_count;
            d->base_instance = s->base_instance;
            break;
        }
        case WMTRenderCommandDrawIndexed: {
            const struct wmtcmd_render_draw_indexed *s = (const struct wmtcmd_render_draw_indexed *)c;
            DeckMTL4CmdDrawIndexed *d = (DeckMTL4CmdDrawIndexed *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_DRAW_INDEXED, sizeof(*d));
            if (!d) return 0;
            d->primitive_type = s->primitive_type;
            d->index_type = s->index_type;
            d->index_count = s->index_count;
            d->index_buffer_handle = (uint64_t)s->index_buffer;
            d->index_buffer_offset = s->index_buffer_offset;
            d->instance_count = s->instance_count;
            d->base_vertex = s->base_vertex;
            d->base_instance = s->base_instance;
            break;
        }
        case WMTRenderCommandDrawIndirect: {
            const struct wmtcmd_render_draw_indirect *s = (const struct wmtcmd_render_draw_indirect *)c;
            DeckMTL4CmdDrawIndirect *d = (DeckMTL4CmdDrawIndirect *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_DRAW_INDIRECT, sizeof(*d));
            if (!d) return 0;
            d->primitive_type = s->primitive_type;
            d->indirect_buffer_handle = (uint64_t)s->indirect_args_buffer;
            d->indirect_offset = s->indirect_args_offset;
            break;
        }
        case WMTRenderCommandDrawIndexedIndirect: {
            const struct wmtcmd_render_draw_indexed_indirect *s = (const struct wmtcmd_render_draw_indexed_indirect *)c;
            DeckMTL4CmdDrawIndexedIndirect *d = (DeckMTL4CmdDrawIndexedIndirect *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_DRAW_INDEXED_IND, sizeof(*d));
            if (!d) return 0;
            d->primitive_type = s->primitive_type;
            d->index_type = s->index_type;
            d->index_buffer_handle = (uint64_t)s->index_buffer;
            d->index_buffer_offset = s->index_buffer_offset;
            d->indirect_buffer_handle = (uint64_t)s->indirect_args_buffer;
            d->indirect_offset = s->indirect_args_offset;
            break;
        }
        case WMTRenderCommandMemoryBarrier: {
            const struct wmtcmd_render_memory_barrier *s = (const struct wmtcmd_render_memory_barrier *)c;
            DeckMTL4CmdBarrier *d = (DeckMTL4CmdBarrier *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_RENDER_BARRIER, sizeof(*d));
            if (!d) return 0;
            d->kind = DECK_MTL4_BARRIER_INTRA_ENCODER;
            d->after_stages = (uint32_t)s->stages_after;
            d->before_stages = (uint32_t)s->stages_before;
            d->visibility = DECK_MTL4_VIS_DEVICE;
            break;
        }
        case WMTRenderCommandWaitForFence:
        case WMTRenderCommandUpdateFence:
            /* Replaced by Metal 4 unified stage barriers across segments. */
            break;
        default:
            /* Unsupported render op (e.g. GS/tessellation mesh draw): cleanly reject for Metal 3 fallback. */
            *out_bad_op = (uint32_t)c->type;
            return 0;
        }
    }
    return 1;
}

static int deck_mtl4_translate_wmt_compute_chain(DeckMTL4BatchBuilder *bb,
                                                const struct wmtcmd_base *head,
                                                uint32_t seg_flags,
                                                int *io_had_work,
                                                uint32_t *out_bad_op) {
    int had_dispatch = io_had_work ? *io_had_work : 0;
    const int force_serial = ((seg_flags & 2u) == 0) && deck_mtl4_serial_dispatch();
    for (const struct wmtcmd_base *c = head; c; c = (const struct wmtcmd_base *)c->next.ptr) {
        switch ((enum WMTComputeCommandType)c->type) {
        case WMTComputeCommandNop:
        case WMTComputeCommandUseResource:
            break;
        case WMTComputeCommandSetPSO: {
            const struct wmtcmd_compute_setpso *s = (const struct wmtcmd_compute_setpso *)c;
            DeckMTL4CmdSetPSO *d = (DeckMTL4CmdSetPSO *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_COMPUTE_SET_PSO, sizeof(*d));
            if (!d) return 0;
            d->pso = (uint64_t)s->pso;
            d->tg_width = (uint32_t)s->threadgroup_size.width;
            d->tg_height = (uint32_t)s->threadgroup_size.height;
            d->tg_depth = (uint32_t)s->threadgroup_size.depth;
            break;
        }
        case WMTComputeCommandSetBuffer: {
            const struct wmtcmd_compute_setbuffer *s = (const struct wmtcmd_compute_setbuffer *)c;
            DeckMTL4CmdSetBuffer *d = (DeckMTL4CmdSetBuffer *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_COMPUTE_SET_BUFFER, sizeof(*d));
            if (!d) return 0;
            d->stage = DECK_MTL4_SHADER_COMPUTE;
            d->index = s->index;
            d->buffer_handle = (uint64_t)s->buffer;
            d->offset = s->offset;
            break;
        }
        case WMTComputeCommandSetBufferOffset: {
            const struct wmtcmd_compute_setbufferoffset *s = (const struct wmtcmd_compute_setbufferoffset *)c;
            DeckMTL4CmdSetBufferOffset *d = (DeckMTL4CmdSetBufferOffset *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_COMPUTE_SET_BUFFER_OFFSET, sizeof(*d));
            if (!d) return 0;
            d->stage = DECK_MTL4_SHADER_COMPUTE;
            d->index = s->index;
            d->offset = s->offset;
            break;
        }
        case WMTComputeCommandSetBytes: {
            const struct wmtcmd_compute_setbytes *s = (const struct wmtcmd_compute_setbytes *)c;
            DeckMTL4CmdSetBytes *d = (DeckMTL4CmdSetBytes *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_COMPUTE_SET_BYTES, sizeof(*d) + (size_t)s->length);
            if (!d) return 0;
            d->stage = DECK_MTL4_SHADER_COMPUTE;
            d->index = s->index;
            d->length = (uint32_t)s->length;
            if (s->length && s->bytes.ptr) memcpy(d + 1, s->bytes.ptr, (size_t)s->length);
            break;
        }
        case WMTComputeCommandSetTexture: {
            const struct wmtcmd_compute_settexture *s = (const struct wmtcmd_compute_settexture *)c;
            DeckMTL4CmdSetTexture *d = (DeckMTL4CmdSetTexture *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_COMPUTE_SET_TEXTURE, sizeof(*d));
            if (!d) return 0;
            d->stage = DECK_MTL4_SHADER_COMPUTE;
            d->index = s->index;
            d->texture_handle = (uint64_t)s->texture;
            break;
        }
        case WMTComputeCommandDispatch:
        case WMTComputeCommandDispatchThreads: {
            const struct wmtcmd_compute_dispatch *s = (const struct wmtcmd_compute_dispatch *)c;
            if (had_dispatch && force_serial) {
                DeckMTL4CmdBarrier *b = (DeckMTL4CmdBarrier *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_COMPUTE_BARRIER, sizeof(*b));
                if (!b) return 0;
                b->kind = DECK_MTL4_BARRIER_INTRA_ENCODER;
                b->after_stages = DECK_MTL4_STAGE_DISPATCH;
                b->before_stages = DECK_MTL4_STAGE_DISPATCH;
                b->visibility = DECK_MTL4_VIS_DEVICE;
            }
            uint16_t op = (c->type == WMTComputeCommandDispatch) ? DECK_MTL4_OP_COMPUTE_DISPATCH : DECK_MTL4_OP_COMPUTE_DISPATCH_THREADS;
            DeckMTL4CmdDispatch *d = (DeckMTL4CmdDispatch *)deck_mtl4_bb_append(bb, op, sizeof(*d));
            if (!d) return 0;
            d->gx = (uint32_t)s->size.width;
            d->gy = (uint32_t)s->size.height;
            d->gz = (uint32_t)s->size.depth;
            had_dispatch = 1;
            break;
        }
        case WMTComputeCommandDispatchIndirect: {
            const struct wmtcmd_compute_dispatch_indirect *s = (const struct wmtcmd_compute_dispatch_indirect *)c;
            if (had_dispatch && force_serial) {
                DeckMTL4CmdBarrier *b = (DeckMTL4CmdBarrier *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_COMPUTE_BARRIER, sizeof(*b));
                if (!b) return 0;
                b->kind = DECK_MTL4_BARRIER_INTRA_ENCODER;
                b->after_stages = DECK_MTL4_STAGE_DISPATCH;
                b->before_stages = DECK_MTL4_STAGE_DISPATCH;
                b->visibility = DECK_MTL4_VIS_DEVICE;
            }
            DeckMTL4CmdDispatchIndirect *d = (DeckMTL4CmdDispatchIndirect *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_COMPUTE_DISPATCH_INDIRECT, sizeof(*d));
            if (!d) return 0;
            d->indirect_buffer_handle = (uint64_t)s->indirect_args_buffer;
            d->indirect_offset = s->indirect_args_offset;
            had_dispatch = 1;
            break;
        }
        case WMTComputeCommandWaitForFence:
        case WMTComputeCommandUpdateFence: {
            /* Metal 4 uses unified stage barriers inside one encoder and
             * MTLSharedEvent across M3/M4 queues; never emit cross-queue MTLFence. */
            if (c->type == WMTComputeCommandWaitForFence && had_dispatch) {
                DeckMTL4CmdBarrier *b = (DeckMTL4CmdBarrier *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_COMPUTE_BARRIER, sizeof(*b));
                if (!b) return 0;
                b->kind = DECK_MTL4_BARRIER_INTRA_ENCODER;
                b->after_stages = DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT;
                b->before_stages = DECK_MTL4_STAGE_DISPATCH;
                b->visibility = DECK_MTL4_VIS_DEVICE;
                had_dispatch = 0;
            }
            break;
        }
        default:
            *out_bad_op = (uint32_t)c->type;
            return 0;
        }
    }
    if (io_had_work) *io_had_work = had_dispatch;
    return 1;
}

static int deck_mtl4_translate_wmt_blit_chain(DeckMTL4BatchBuilder *bb,
                                              const struct wmtcmd_base *head,
                                              uint32_t seg_flags,
                                              int *io_had_work,
                                              uint32_t *out_bad_op) {
    int had_blit = io_had_work ? *io_had_work : 0;
    (void)seg_flags;
    for (const struct wmtcmd_base *c = head; c; c = (const struct wmtcmd_base *)c->next.ptr) {
        if (had_blit && c->type != WMTBlitCommandNop &&
            c->type != WMTBlitCommandWaitForFence && c->type != WMTBlitCommandUpdateFence) {
            /* Metal 3 blit encoders are serial; Metal 4 compute encoders are concurrent. */
            DeckMTL4CmdBarrier *b = (DeckMTL4CmdBarrier *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_COMPUTE_BARRIER, sizeof(*b));
            if (!b) return 0;
            b->kind = DECK_MTL4_BARRIER_INTRA_ENCODER;
            b->after_stages = DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT;
            b->before_stages = DECK_MTL4_STAGE_BLIT;
            b->visibility = DECK_MTL4_VIS_DEVICE;
        }
        switch ((enum WMTBlitCommandType)c->type) {
        case WMTBlitCommandNop:
            break;
        case WMTBlitCommandCopyFromBufferToBuffer: {
            const struct wmtcmd_blit_copy_from_buffer_to_buffer *s = (const struct wmtcmd_blit_copy_from_buffer_to_buffer *)c;
            DeckMTL4CmdCopyB2B *d = (DeckMTL4CmdCopyB2B *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_COPY_BUFFER_TO_BUFFER, sizeof(*d));
            if (!d) return 0;
            d->src_buffer = (uint64_t)s->src; d->src_offset = s->src_offset;
            d->dst_buffer = (uint64_t)s->dst; d->dst_offset = s->dst_offset;
            d->size = s->copy_length;
            had_blit = 1;
            break;
        }
        case WMTBlitCommandCopyFromBufferToTexture: {
            const struct wmtcmd_blit_copy_from_buffer_to_texture *s = (const struct wmtcmd_blit_copy_from_buffer_to_texture *)c;
            DeckMTL4CmdCopyB2T *d = (DeckMTL4CmdCopyB2T *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_COPY_BUFFER_TO_TEXTURE, sizeof(*d));
            if (!d) return 0;
            d->src_buffer = (uint64_t)s->src; d->src_offset = s->src_offset;
            d->bytes_per_row = s->bytes_per_row; d->bytes_per_image = s->bytes_per_image;
            d->size_w = s->size.width; d->size_h = s->size.height; d->size_d = s->size.depth;
            d->dst_texture = (uint64_t)s->dst; d->dst_slice = s->slice; d->dst_level = s->level;
            d->dst_x = s->origin.x; d->dst_y = s->origin.y; d->dst_z = s->origin.z;
            d->options = 0;
            if (s->reserved[0] && s->dst) {
                id<MTLTexture> dt = DECK_MTL4_HANDLE_OBJ(s->dst);
                MTLPixelFormat pf = dt.pixelFormat;
                if (pf == MTLPixelFormatDepth32Float_Stencil8
#if !TARGET_OS_IOS
                    || (NSUInteger)pf == 255u /* MTLPixelFormatDepth24Unorm_Stencil8 */
#endif
                ) {
                    if (s->reserved[0] == 1) d->options = MTLBlitOptionDepthFromDepthStencil;
                    else if (s->reserved[0] == 2) d->options = MTLBlitOptionStencilFromDepthStencil;
                }
            }
            had_blit = 1;
            break;
        }
        case WMTBlitCommandCopyFromTextureToBuffer: {
            const struct wmtcmd_blit_copy_from_texture_to_buffer *s = (const struct wmtcmd_blit_copy_from_texture_to_buffer *)c;
            DeckMTL4CmdCopyT2B *d = (DeckMTL4CmdCopyT2B *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_COPY_TEXTURE_TO_BUFFER, sizeof(*d));
            if (!d) return 0;
            d->src_texture = (uint64_t)s->src; d->src_slice = s->slice; d->src_level = s->level;
            d->src_x = s->origin.x; d->src_y = s->origin.y; d->src_z = s->origin.z;
            d->size_w = s->size.width; d->size_h = s->size.height; d->size_d = s->size.depth;
            d->dst_buffer = (uint64_t)s->dst; d->dst_offset = s->offset;
            d->bytes_per_row = s->bytes_per_row; d->bytes_per_image = s->bytes_per_image;
            d->options = s->options;
            had_blit = 1;
            break;
        }
        case WMTBlitCommandCopyFromTextureToTexture: {
            const struct wmtcmd_blit_copy_from_texture_to_texture *s = (const struct wmtcmd_blit_copy_from_texture_to_texture *)c;
            DeckMTL4CmdCopyT2T *d = (DeckMTL4CmdCopyT2T *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_COPY_TEXTURE_TO_TEXTURE, sizeof(*d));
            if (!d) return 0;
            d->src_texture = (uint64_t)s->src; d->src_slice = s->src_slice; d->src_level = s->src_level;
            d->src_x = s->src_origin.x; d->src_y = s->src_origin.y; d->src_z = s->src_origin.z;
            d->size_w = s->src_size.width; d->size_h = s->src_size.height; d->size_d = s->src_size.depth;
            d->dst_texture = (uint64_t)s->dst; d->dst_slice = s->dst_slice; d->dst_level = s->dst_level;
            d->dst_x = s->dst_origin.x; d->dst_y = s->dst_origin.y; d->dst_z = s->dst_origin.z;
            had_blit = 1;
            break;
        }
        case WMTBlitCommandGenerateMipmaps: {
            const struct wmtcmd_blit_generate_mipmaps *s = (const struct wmtcmd_blit_generate_mipmaps *)c;
            DeckMTL4CmdGenMipmaps *d = (DeckMTL4CmdGenMipmaps *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_GENERATE_MIPMAPS, sizeof(*d));
            if (!d) return 0;
            d->texture = (uint64_t)s->texture;
            had_blit = 1;
            break;
        }
        case WMTBlitCommandFillBuffer: {
            const struct wmtcmd_blit_fillbuffer *s = (const struct wmtcmd_blit_fillbuffer *)c;
            DeckMTL4CmdFillBuffer *d = (DeckMTL4CmdFillBuffer *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_FILL_BUFFER, sizeof(*d));
            if (!d) return 0;
            d->buffer = (uint64_t)s->buffer; d->offset = s->offset; d->length = s->length; d->value = s->value;
            had_blit = 1;
            break;
        }
        case WMTBlitCommandOptimizeContentsForGPUAccess: {
            const struct wmtcmd_blit_optimize_contents *s = (const struct wmtcmd_blit_optimize_contents *)c;
            DeckMTL4CmdOptimizeTex *d = (DeckMTL4CmdOptimizeTex *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_OPTIMIZE_TEXTURE, sizeof(*d));
            if (!d) return 0;
            d->texture = (uint64_t)s->texture; d->slice = s->slice; d->level = s->level;
            d->for_cpu = 0; d->has_subresource = 1;
            had_blit = 1;
            break;
        }
        case WMTBlitCommandWaitForFence:
        case WMTBlitCommandUpdateFence: {
            if (c->type == WMTBlitCommandWaitForFence && had_blit) {
                DeckMTL4CmdBarrier *b = (DeckMTL4CmdBarrier *)deck_mtl4_bb_append(bb, DECK_MTL4_OP_COMPUTE_BARRIER, sizeof(*b));
                if (!b) return 0;
                b->kind = DECK_MTL4_BARRIER_INTRA_ENCODER;
                b->after_stages = DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT;
                b->before_stages = DECK_MTL4_STAGE_BLIT;
                b->visibility = DECK_MTL4_VIS_DEVICE;
                had_blit = 0;
            }
            break;
        }
        default:
            *out_bad_op = (uint32_t)c->type;
            return 0;
        }
    }
    if (io_had_work) *io_had_work = had_blit;
    return 1;
}

static int deck_mtl4_execute_wmt_batch_impl(DeckMTL4Queue *q, DeckMTL4WmtBatchReq *req, uint32_t *out_prep_token) {
    if (out_prep_token) *out_prep_token = 0;
    if (!req) return 0;
    req->out_fallback_reason = DECK_MTL4_FB_NONE;
    req->out_unsupported_op = 0;
    req->out_completion_serial = 0;
    req->out_gpu_start_s = 0.0;
    req->out_gpu_end_s = 0.0;

    if (!q || q->magic != DECK_MTL4_QUEUE_MAGIC) {
        req->out_fallback_reason = DECK_MTL4_FB_UNAVAILABLE;
        return 0;
    }
    if (!req->segments_ptr || !req->segment_count) {
        req->out_fallback_reason = DECK_MTL4_FB_INVALID_ARGS;
        return 0;
    }

    const DeckMTL4WmtSegment *segs = (const DeckMTL4WmtSegment *)(uintptr_t)req->segments_ptr;
    DeckMTL4BatchBuilder bb;
    int bb_pool_idx = deck_mtl4_queue_acquire_bb(q, &bb);
    if (bb.oom) {
        deck_mtl4_queue_release_bb(q, &bb, bb_pool_idx);
        req->out_fallback_reason = DECK_MTL4_FB_SCRATCH_OVERFLOW;
        return 0;
    }

    /* Start with ALL so the first encoder of every batch waits on prior
     * queue work committed to this MTL4CommandQueue. */
    uint32_t prev_stages = DECK_MTL4_STAGE_ALL;
    uint32_t last_cs_stage = DECK_MTL4_STAGE_NONE;
    int cs_open = 0;
    int cs_had_work = 0;
    const int force_serial = deck_mtl4_serial_dispatch();
    uint32_t bad_op = 0;
    uint32_t fail_reason = DECK_MTL4_FB_NONE;

    for (uint32_t i = 0; i < req->segment_count; i++) {
        const DeckMTL4WmtSegment *seg = &segs[i];
        if (seg->kind == DECK_MTL4_WMT_SEG_BARRIER) {
            if (cs_open) {
                uint32_t after = prev_stages & (DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT);
                uint32_t before = DECK_MTL4_STAGE_NONE;
                for (uint32_t j = i + 1u; j < req->segment_count; j++) {
                    if (segs[j].kind == DECK_MTL4_WMT_SEG_COMPUTE) { before = DECK_MTL4_STAGE_DISPATCH; break; }
                    if (segs[j].kind == DECK_MTL4_WMT_SEG_BLIT)    { before = DECK_MTL4_STAGE_BLIT; break; }
                    if (segs[j].kind == DECK_MTL4_WMT_SEG_RENDER)  { before = DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT; break; }
                }
                DeckMTL4CmdBarrier *b = (DeckMTL4CmdBarrier *)deck_mtl4_bb_append(&bb, DECK_MTL4_OP_COMPUTE_BARRIER, sizeof(*b));
                if (!b) { fail_reason = DECK_MTL4_FB_SCRATCH_OVERFLOW; break; }
                b->kind = DECK_MTL4_BARRIER_INTRA_ENCODER;
                b->after_stages = after ? after : (DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT);
                b->before_stages = before ? before : (DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT);
                b->visibility = DECK_MTL4_VIS_DEVICE;
                cs_had_work = 0;
            }
            continue;
        }
        if (seg->kind == DECK_MTL4_WMT_SEG_RENDER) {
            if (cs_open) {
                deck_mtl4_bb_append(&bb, DECK_MTL4_OP_END_COMPUTE_PASS, sizeof(DeckMTL4CmdEndPass));
                cs_open = 0;
                cs_had_work = 0;
                last_cs_stage = DECK_MTL4_STAGE_NONE;
            }
            const struct WMTRenderPassInfo *rpi = (const struct WMTRenderPassInfo *)(uintptr_t)seg->render_pass_ptr;
            if (!rpi) { fail_reason = DECK_MTL4_FB_INVALID_ARGS; break; }
            DeckMTL4CmdBeginRenderPass *rp = (DeckMTL4CmdBeginRenderPass *)deck_mtl4_bb_append(&bb, DECK_MTL4_OP_BEGIN_RENDER_PASS, sizeof(*rp));
            if (!rp) { fail_reason = DECK_MTL4_FB_SCRATCH_OVERFLOW; break; }
            for (int c = 0; c < 8; c++) {
                rp->colors[c].texture = (uint64_t)rpi->colors[c].texture;
                rp->colors[c].resolve_texture = (uint64_t)rpi->colors[c].resolve_texture;
                rp->colors[c].load_action = (uint32_t)rpi->colors[c].load_action;
                rp->colors[c].store_action = (uint32_t)rpi->colors[c].store_action;
                rp->colors[c].level = rpi->colors[c].level;
                rp->colors[c].slice = rpi->colors[c].slice;
                rp->colors[c].depth_plane = rpi->colors[c].depth_plane;
                rp->colors[c].resolve_level = rpi->colors[c].resolve_level;
                rp->colors[c].resolve_slice = rpi->colors[c].resolve_slice;
                rp->colors[c].resolve_depth_plane = rpi->colors[c].resolve_depth_plane;
                rp->colors[c].clear_r = rpi->colors[c].clear_color.r;
                rp->colors[c].clear_g = rpi->colors[c].clear_color.g;
                rp->colors[c].clear_b = rpi->colors[c].clear_color.b;
                rp->colors[c].clear_a = rpi->colors[c].clear_color.a;
            }
            rp->depth.texture = (uint64_t)rpi->depth.texture;
            rp->depth.load_action = (uint32_t)rpi->depth.load_action;
            rp->depth.store_action = (uint32_t)rpi->depth.store_action;
            rp->depth.level = rpi->depth.level;
            rp->depth.slice = rpi->depth.slice;
            rp->depth.depth_plane = rpi->depth.depth_plane;
            rp->depth.clear_depth = rpi->depth.clear_depth;
            rp->stencil.texture = (uint64_t)rpi->stencil.texture;
            rp->stencil.load_action = (uint32_t)rpi->stencil.load_action;
            rp->stencil.store_action = (uint32_t)rpi->stencil.store_action;
            rp->stencil.level = rpi->stencil.level;
            rp->stencil.slice = rpi->stencil.slice;
            rp->stencil.depth_plane = rpi->stencil.depth_plane;
            rp->stencil.clear_stencil = rpi->stencil.clear_stencil;
            rp->render_target_width = rpi->render_target_width;
            rp->render_target_height = rpi->render_target_height;
            rp->render_target_array_length = rpi->render_target_array_length;
            rp->default_raster_sample_count = rpi->default_raster_sample_count;
            rp->visibility_buffer = (uint64_t)rpi->visibility_buffer;
            rp->visibility_result_type = rpi->visibility_buffer ? 1u : 0u; /* Accumulate across passes on pre-zeroed chunks (matches Metal 3) */
            if (prev_stages != DECK_MTL4_STAGE_NONE) {
                rp->wait_queue_stages = prev_stages;
                rp->wait_before_stages = DECK_MTL4_STAGE_VERTEX | DECK_MTL4_STAGE_FRAGMENT;
                rp->wait_visibility = DECK_MTL4_VIS_DEVICE;
            }
            if (!deck_mtl4_translate_wmt_render_chain(&bb, (const struct wmtcmd_base *)(uintptr_t)seg->cmd_head_ptr, &bad_op)) {
                fail_reason = bad_op ? DECK_MTL4_FB_UNSUPPORTED_OP : DECK_MTL4_FB_SCRATCH_OVERFLOW;
                break;
            }
            deck_mtl4_bb_append(&bb, DECK_MTL4_OP_END_RENDER_PASS, sizeof(DeckMTL4CmdEndPass));
            prev_stages = DECK_MTL4_STAGE_FRAGMENT;
        } else if (seg->kind == DECK_MTL4_WMT_SEG_COMPUTE || seg->kind == DECK_MTL4_WMT_SEG_BLIT) {
            uint32_t this_stage = (seg->kind == DECK_MTL4_WMT_SEG_COMPUTE) ? DECK_MTL4_STAGE_DISPATCH : DECK_MTL4_STAGE_BLIT;
            if (!cs_open) {
                DeckMTL4CmdBeginComputePass *cp = (DeckMTL4CmdBeginComputePass *)deck_mtl4_bb_append(&bb, DECK_MTL4_OP_BEGIN_COMPUTE_PASS, sizeof(*cp));
                if (!cp) { fail_reason = DECK_MTL4_FB_SCRATCH_OVERFLOW; break; }
                cp->coalesce = 1;
                if (prev_stages != DECK_MTL4_STAGE_NONE) {
                    cp->wait_queue_stages = prev_stages;
                    cp->wait_before_stages = this_stage;
                    cp->wait_visibility = DECK_MTL4_VIS_DEVICE;
                }
                cs_open = 1;
                cs_had_work = 0;
            } else {
                /* Coalesce into already-open MTL4ComputeCommandEncoder; only emit barrier on explicit flag,
                 * cross-stage transition (DISPATCH <-> BLIT), or DECK_MTL4_SERIAL_DISPATCH=1. */
                DeckMTL4CmdBeginComputePass *cp = (DeckMTL4CmdBeginComputePass *)deck_mtl4_bb_append(&bb, DECK_MTL4_OP_BEGIN_COMPUTE_PASS, sizeof(*cp));
                if (!cp) { fail_reason = DECK_MTL4_FB_SCRATCH_OVERFLOW; break; }
                cp->coalesce = 1;
                if (force_serial || (seg->flags & 1u) != 0 || (last_cs_stage && last_cs_stage != this_stage)) {
                    uint32_t after = last_cs_stage ? last_cs_stage : (prev_stages & (DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT));
                    cp->wait_queue_stages = after ? after : (DECK_MTL4_STAGE_DISPATCH | DECK_MTL4_STAGE_BLIT);
                    cp->wait_before_stages = this_stage;
                    cp->wait_visibility = DECK_MTL4_VIS_DEVICE;
                    cs_had_work = 0;
                }
            }
            int ok = (seg->kind == DECK_MTL4_WMT_SEG_COMPUTE)
                ? deck_mtl4_translate_wmt_compute_chain(&bb, (const struct wmtcmd_base *)(uintptr_t)seg->cmd_head_ptr, seg->flags, &cs_had_work, &bad_op)
                : deck_mtl4_translate_wmt_blit_chain(&bb, (const struct wmtcmd_base *)(uintptr_t)seg->cmd_head_ptr, seg->flags, &cs_had_work, &bad_op);
            if (!ok) {
                fail_reason = bad_op ? DECK_MTL4_FB_UNSUPPORTED_OP : DECK_MTL4_FB_SCRATCH_OVERFLOW;
                break;
            }
            prev_stages |= this_stage;
            last_cs_stage = this_stage;
        } else if (seg->kind == DECK_MTL4_WMT_SEG_FX_TEMPORAL) {
#if defined(DECK_MTL4_ENABLE_METALFX) && (defined(__IPHONE_26_0) || defined(__MAC_26_0)) && __has_include(<MetalFX/MTL4FXTemporalScaler.h>)
            if (seg->render_pass_ptr != 0 || seg->cmd_head_ptr == 0) {
                bad_op = seg->kind;
                fail_reason = DECK_MTL4_FB_INVALID_ARGS;
                break;
            }
            const DeckMTL4FXTemporalSeg *fx_seg = (const DeckMTL4FXTemporalSeg *)(uintptr_t)seg->cmd_head_ptr;
            /* Pre-flight validate & warm LRU cache BEFORE encoding so unsupported configs cleanly fall back to M3. */
            int fx_ready = 0;
            if (@available(iOS 26.0, macOS 26.0, *)) {
                pthread_mutex_lock(&q->lock);
                fx_ready = (deck_mtl4_get_or_create_fx_temporal_locked(q, fx_seg) != nil);
                pthread_mutex_unlock(&q->lock);
            }
            if (!fx_ready) {
                bad_op = DECK_MTL4_OP_FX_TEMPORAL;
                fail_reason = DECK_MTL4_FB_UNSUPPORTED_OP;
                break;
            }
            if (cs_open) {
                deck_mtl4_bb_append(&bb, DECK_MTL4_OP_END_COMPUTE_PASS, sizeof(DeckMTL4CmdEndPass));
                cs_open = 0;
                cs_had_work = 0;
                last_cs_stage = DECK_MTL4_STAGE_NONE;
            }
            DeckMTL4CmdFXTemporal *d = (DeckMTL4CmdFXTemporal *)deck_mtl4_bb_append(&bb, DECK_MTL4_OP_FX_TEMPORAL, sizeof(*d));
            if (!d) { fail_reason = DECK_MTL4_FB_SCRATCH_OVERFLOW; break; }
            d->seg = *fx_seg;
            prev_stages = DECK_MTL4_STAGE_ALL;
#else
            bad_op = seg->kind;
            fail_reason = DECK_MTL4_FB_UNSUPPORTED_OP;
            break;
#endif
        } else {
            bad_op = seg->kind;
            fail_reason = DECK_MTL4_FB_UNSUPPORTED_OP;
            break;
        }
    }

    if (cs_open && fail_reason == DECK_MTL4_FB_NONE) {
        deck_mtl4_bb_append(&bb, DECK_MTL4_OP_END_COMPUTE_PASS, sizeof(DeckMTL4CmdEndPass));
    }

    if (fail_reason != DECK_MTL4_FB_NONE || bb.oom) {
        if (fail_reason == DECK_MTL4_FB_NONE) fail_reason = DECK_MTL4_FB_SCRATCH_OVERFLOW;
        pthread_mutex_lock(&q->lock);
        q->stats.batches_fallback++;
        q->stats.last_fallback_reason = fail_reason;
        q->stats.last_unsupported_op = bad_op;
        pthread_mutex_unlock(&q->lock);
        req->out_fallback_reason = fail_reason;
        req->out_unsupported_op = bad_op;
        deck_mtl4_queue_release_bb(q, &bb, bb_pool_idx);
        return 0;
    }

    DeckMTL4BatchReq breq;
    memset(&breq, 0, sizeof(breq));
    breq.queue_handle = req->queue_handle;
    breq.cmds_ptr = (uint64_t)(uintptr_t)bb.buf;
    breq.cmds_bytes = (uint64_t)bb.used;
    breq.wait_event_handle = out_prep_token ? 0 : req->wait_event_handle;
    breq.wait_value = out_prep_token ? 0 : req->wait_value;
    breq.signal_event_handle = out_prep_token ? 0 : req->signal_event_handle;
    breq.signal_value = out_prep_token ? 0 : req->signal_value;
    breq.flags = req->flags | DECK_MTL4_BATCH_FLAG_COALESCE_CS | DECK_MTL4_BATCH_FLAG_PREVALIDATED;

    int rc = deck_mtl4_execute_batch_impl(q, &breq, out_prep_token);
    req->out_fallback_reason = breq.out_fallback_reason;
    req->out_unsupported_op = breq.out_unsupported_op;
    req->out_completion_serial = breq.out_completion_serial;
    req->out_gpu_start_s = breq.out_gpu_start_s;
    req->out_gpu_end_s = breq.out_gpu_end_s;
    deck_mtl4_queue_release_bb(q, &bb, bb_pool_idx);
    return rc;
}

static int deck_mtl4_execute_wmt_batch(DeckMTL4Queue *q, DeckMTL4WmtBatchReq *req) {
    return deck_mtl4_execute_wmt_batch_impl(q, req, NULL);
}

static DECK_MTL4_UNUSED uint32_t deck_mtl4_prepare_wmt_batch(DeckMTL4Queue *q, DeckMTL4WmtBatchReq *req) {
    uint32_t token = 0;
    if (!deck_mtl4_execute_wmt_batch_impl(q, req, &token))
        return 0;
    return token;
}

#endif /* DECK_MTL4_ENABLE_WMT_TRANSLATOR */

#endif /* DECK_METAL4_BACKEND_H */
