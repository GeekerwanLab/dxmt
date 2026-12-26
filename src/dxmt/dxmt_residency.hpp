#pragma once
#include "winemetal.h"
#include "dxmt_opt_policy.hpp"
#include <cstdint>
#include "ftl.hpp"

namespace dxmt {

enum DXMT_RESOURCE_RESIDENCY : uint32_t {
  DXMT_RESOURCE_RESIDENCY_NULL = 0,
  DXMT_RESOURCE_RESIDENCY_VERTEX_READ = 1 << 0,
  DXMT_RESOURCE_RESIDENCY_VERTEX_WRITE = 1 << 1,
  DXMT_RESOURCE_RESIDENCY_FRAGMENT_READ = 1 << 2,
  DXMT_RESOURCE_RESIDENCY_FRAGMENT_WRITE = 1 << 3,
  DXMT_RESOURCE_RESIDENCY_OBJECT_READ = 1 << 4,
  DXMT_RESOURCE_RESIDENCY_OBJECT_WRITE = 1 << 5,
  DXMT_RESOURCE_RESIDENCY_MESH_READ = 1 << 6,
  DXMT_RESOURCE_RESIDENCY_MESH_WRITE = 1 << 7,
  DXMT_RESOURCE_RESIDENCY_MESH_GS_READ = 1 << 8,
  DXMT_RESOURCE_RESIDENCY_MESH_GS_WRITE = 1 << 9,
  DXMT_RESOURCE_RESIDENCY_OBJECT_GS_READ = 1 << 10,
  DXMT_RESOURCE_RESIDENCY_OBJECT_GS_WRITE = 1 << 11,
  DXMT_RESOURCE_RESIDENCY_READ = DXMT_RESOURCE_RESIDENCY_VERTEX_READ | DXMT_RESOURCE_RESIDENCY_FRAGMENT_READ |
                                 DXMT_RESOURCE_RESIDENCY_OBJECT_READ | DXMT_RESOURCE_RESIDENCY_MESH_READ |
                                 DXMT_RESOURCE_RESIDENCY_MESH_GS_READ | DXMT_RESOURCE_RESIDENCY_OBJECT_GS_READ,
  DXMT_RESOURCE_RESIDENCY_WRITE = DXMT_RESOURCE_RESIDENCY_VERTEX_WRITE | DXMT_RESOURCE_RESIDENCY_FRAGMENT_WRITE |
                                  DXMT_RESOURCE_RESIDENCY_OBJECT_WRITE | DXMT_RESOURCE_RESIDENCY_MESH_WRITE |
                                  DXMT_RESOURCE_RESIDENCY_MESH_GS_WRITE | DXMT_RESOURCE_RESIDENCY_OBJECT_GS_WRITE,
};

struct DXMT_RESOURCE_RESIDENCY_STATE {
  uint64_t last_encoder_id = 0;
  DXMT_RESOURCE_RESIDENCY last_residency_mask = DXMT_RESOURCE_RESIDENCY_NULL;
};

static_assert(DXMT_RESOURCE_RESIDENCY_VERTEX_READ == opt::kResVertexRead);
static_assert(DXMT_RESOURCE_RESIDENCY_VERTEX_WRITE == opt::kResVertexWrite);
static_assert(DXMT_RESOURCE_RESIDENCY_FRAGMENT_READ == opt::kResFragmentRead);
static_assert(DXMT_RESOURCE_RESIDENCY_FRAGMENT_WRITE == opt::kResFragmentWrite);
static_assert(DXMT_RESOURCE_RESIDENCY_OBJECT_READ == opt::kResObjectRead);
static_assert(DXMT_RESOURCE_RESIDENCY_OBJECT_WRITE == opt::kResObjectWrite);
static_assert(DXMT_RESOURCE_RESIDENCY_MESH_READ == opt::kResMeshRead);
static_assert(DXMT_RESOURCE_RESIDENCY_MESH_WRITE == opt::kResMeshWrite);
static_assert(DXMT_RESOURCE_RESIDENCY_MESH_GS_READ == opt::kResMeshGsRead);
static_assert(DXMT_RESOURCE_RESIDENCY_MESH_GS_WRITE == opt::kResMeshGsWrite);
static_assert(DXMT_RESOURCE_RESIDENCY_OBJECT_GS_READ == opt::kResObjectGsRead);
static_assert(DXMT_RESOURCE_RESIDENCY_OBJECT_GS_WRITE == opt::kResObjectGsWrite);

constexpr bool
CheckResourceResidency(
    DXMT_RESOURCE_RESIDENCY_STATE &state, uint64_t encoder_id, DXMT_RESOURCE_RESIDENCY &requested,
    bool is_compute = false
) {
  uint32_t last_mask = static_cast<uint32_t>(state.last_residency_mask);
  uint32_t req_mask = static_cast<uint32_t>(requested);
  const bool emit = opt::CheckResidencyDelta(state.last_encoder_id, last_mask, encoder_id, req_mask, is_compute);
  state.last_residency_mask = static_cast<DXMT_RESOURCE_RESIDENCY>(last_mask);
  requested = static_cast<DXMT_RESOURCE_RESIDENCY>(req_mask);
  return emit;
};

constexpr WMTResourceUsage
GetUsageFromResidencyMask(DXMT_RESOURCE_RESIDENCY mask) {
  return ((mask & DXMT_RESOURCE_RESIDENCY_READ) ? WMTResourceUsageRead : WMTResourceUsage(0)) |
         ((mask & DXMT_RESOURCE_RESIDENCY_WRITE) ? WMTResourceUsageWrite : WMTResourceUsage(0));
}

constexpr WMTRenderStages
GetStagesFromResidencyMask(DXMT_RESOURCE_RESIDENCY mask) {
  return ((mask & (DXMT_RESOURCE_RESIDENCY_FRAGMENT_READ | DXMT_RESOURCE_RESIDENCY_FRAGMENT_WRITE))
              ? WMTRenderStageFragment
              : WMTRenderStages(0)) |
         ((mask & (DXMT_RESOURCE_RESIDENCY_VERTEX_READ | DXMT_RESOURCE_RESIDENCY_VERTEX_WRITE))
              ? WMTRenderStageVertex
              : WMTRenderStages(0)) |
         ((mask & (DXMT_RESOURCE_RESIDENCY_OBJECT_READ | DXMT_RESOURCE_RESIDENCY_OBJECT_WRITE |
                   DXMT_RESOURCE_RESIDENCY_OBJECT_GS_READ | DXMT_RESOURCE_RESIDENCY_OBJECT_GS_WRITE))
              ? WMTRenderStageObject
              : WMTRenderStages(0)) |
         ((mask & (DXMT_RESOURCE_RESIDENCY_MESH_READ | DXMT_RESOURCE_RESIDENCY_MESH_WRITE |
                   DXMT_RESOURCE_RESIDENCY_MESH_GS_READ | DXMT_RESOURCE_RESIDENCY_MESH_GS_WRITE))
              ? WMTRenderStageMesh
              : WMTRenderStages(0));
}

} // namespace dxmt
