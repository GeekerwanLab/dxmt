/* Retain WineMetal's pointer-only version 1 thunk signatures. Widths are
 * normally <= 16384. Tagged packets are internal to this matched PE/host pair.
 * Existing DXMT callers keep the exact original layout and interpretation. */
#pragma once
#define BCD_FX_TAG 0xbc170000u
#define BCD_FX_TAGGED(w) (((w) & 0xffff0000u) == BCD_FX_TAG)
#define BCD_FX_DIM(w) ((w) & 0xffffu)
struct bcd_wmt_info {
    struct WMTFXTemporalScalerInfo base;
    uint32_t output_motion, jittered, mask_format;
};
struct bcd_wmt_props {
    struct WMTFXTemporalScalerProps base;
    uint32_t cx, cy, dx, dy, mx, my, ox, oy;
    uint64_t mask;
    uint32_t rx, ry;
};
