/* Host test with the same research/remote-metal headers as winemetal_unix.c.
 * tmp=$(mktemp -d)
 * clang -std=c11 -Isrc/winemetal -Isrc/winemetal/unix -I../research/remote-metal \
 *       tests/winemetal/remote_arrays.c -o "$tmp/remote_arrays" && "$tmp/remote_arrays"
 */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#define WINEMETAL_API
#include "wmt_remote_pack.h"
#include "host/wmt_decode.h"

static struct WMTViewport viewports[UINT8_MAX];
static struct WMTScissorRect scissors[UINT8_MAX];
static struct {
    struct wmtw_batch batch;
    struct wmtw_setviewports vp;
    struct wmtw_setscissorrects sc;
    uint8_t side[sizeof(viewports) + sizeof(scissors)];
} msg;

int main(void) {
    for (unsigned i = 0; i < UINT8_MAX; i++) {
        viewports[i] = (struct WMTViewport){i, i + 1, 640.5, 480.5, 0, 1};
        scissors[i] = (struct WMTScissorRect){i, i + 1, 640, 480};
    }
    struct wmtcmd_render_setscissorrects sc = {
        .type = WMTRenderCommandSetScissorRects, .scissor_rects.ptr = scissors};
    struct wmtcmd_render_setviewports vp = {
        .type = WMTRenderCommandSetViewports, .next.ptr = &sc, .viewports.ptr = viewports};
    const uint32_t records = sizeof(msg.vp) + sizeof(msg.sc);
    for (unsigned n = 0; n <= UINT8_MAX; n++) {
        vp.viewport_count = sc.rect_count = n;
        const uint32_t vb = n * sizeof(*viewports), sb = n * sizeof(*scissors);
        struct wmtw_packer p = {(uint8_t *)&msg.vp, records, 0, msg.side, vb + sb, 0, 0};
        struct wmtw_pack_result r = {0};
        assert(wmtw_pack_render((const void *)&vp, &p, &r) == WMTW_PACK_OK);
        assert(r.record_count == 2 && r.record_bytes == records && r.sidecar_bytes == vb + sb);
        assert(msg.vp.h.op == WMTW_OP_SetViewports && msg.vp.viewports_offset == 0 && msg.vp.viewports_count == n);
        assert(msg.sc.h.op == WMTW_OP_SetScissorRects && msg.sc.scissors_offset == vb && msg.sc.scissors_count == n);
        assert(!memcmp(msg.side, viewports, vb) && !memcmp(msg.side + vb, scissors, sb));

        msg.batch = (struct wmtw_batch){WMTW_BATCH_MAGIC, WMTW_VERSION, 0, p.rec_len, p.count, p.side_len, 0};
        struct wmtw_dec_result dr;
        uint32_t len = sizeof(msg.batch) + records + vb + sb;
        assert(wmtw_validate_batch(&msg, len, NULL, &dr) == WMTW_DEC_OK && dr.record_index == 2);

        // Leave the first or second array one byte short.
        for (unsigned i = 0; n && i < 2; i++) {
            p.rec_len = p.side_len = p.count = 0;
            p.side_cap = vb + (i ? sb : 0) - 1;
            assert(wmtw_pack_render((const void *)&vp, &p, &r) == WMTW_PACK_SIDECAR_OVERFLOW);
            assert(r.record_index == i && r.opcode == (i ? sc.type : vp.type));
        }
    }
    puts("PASS: 256 viewport/scissor pairs, decoder and 510 sidecar limits");
}
