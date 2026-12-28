# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 GeekerwanLab
# Additional permission under GPL section 7: Madeira Converter Exception, see LICENSE-MADEIRA.md.
"""Check the restored WineMetal present paths and run their HUD/trace filter on macOS."""
from pathlib import Path
import os
import re
import sys
import subprocess
import tempfile

if len(sys.argv) != 2:
    sys.exit("Usage: check-visible-trace.py /path/to/bcd-games")
native = Path(sys.argv[1]).resolve()
app = native / "app/Madeira"
metal = Path(__file__).resolve().parents[2] / "src/winemetal"
wm = (metal / "unix/winemetal_unix.c").read_text()
win = (app / "Winios/Winios.m").read_text()
thunks = (metal / "winemetal_thunks.c").read_text()


def cut(text, first, last):
    start = text.index(first)
    return text[start:text.index(last, start)]


def function(text, signature):
    return cut(text, signature, "\n}") + "\n}\n"


def ordered(text, *parts):
    pos = 0
    for part in parts:
        pos = text.index(part, pos) + len(part)


# The integer handles are local objects only after the remote guard. A skipped
# acquisition has a layer, no drawable. A deferred proxy must first be resolved.
assert "typedef uint64_t obj_handle_t;" in (metal / "winemetal.h").read_text()
for name, arg, op in (("MTLCommandBuffer_presentDrawable", "arg = drawable", 47),
                      ("MTLCommandBuffer_presentDrawableAfterMinimumDuration", "arg0 = drawable", 48),
                      ("MetalLayer_nextDrawable", "handle = layer", 67)):
    ordered(function(thunks, "\n" + name + "("), "params." + arg, f"UNIX_CALL({op}, &params)")
plain = function(wm, "\n_MTLCommandBuffer_presentDrawable(void *obj) {")
ordered(plain, "if (wmtr_enabled())", "return STATUS_SUCCESS;", "madeira_pfx_defer(",
        "return STATUS_SUCCESS;", "madeira_fg_present(", 'madeira_log_present_cadence("presentFramegen", 0.0);',
        "return STATUS_SUCCESS;", "params->arg = (obj_handle_t)madeira_pfx_resolve(",
        "if (!params->arg) return STATUS_SUCCESS;", "deck_log_present_surface(")
assert len(re.findall(r"deck_log_present_surface\([^;]+, \(void \*\)params->arg\);\s*"
                      r"\[\(id<MTLCommandBuffer>\)params->handle presentDrawable:\(id<MTLDrawable>\)params->arg\b",
                      plain)) == plain.count("deck_log_present_surface(") == 6
after = "_MTLCommandBuffer_presentDrawableAfterMinimumDuration"
guard = (metal / "unix/wmt_remote_guard.h").read_text()
ordered(function(guard, "_rmg" + after + "(void *obj) {"), "if (wmtr_enabled())",
        "return wmtr_unimplemented(", "return " + after + "(obj)")
assert "&_rmg" + after + "," in wm
ordered(function(wm, after + "(void *obj) {"), "madeira_pfx_defer(", "return STATUS_SUCCESS;",
        'deck_log_present_surface("presentDrawableAfterMinDuration", params->arg1, (void *)params->arg0);',
        "presentDrawable:(id<MTLDrawable>)params->arg0")
ordered(function(wm, "static void madeira_pfx_after_commit(id<MTLCommandBuffer> cb) {"),
        "id<CAMetalDrawable> d = madeira_pfx_resolve(", "if (d)",
        'deck_log_present_surface("presentDrawableAfterMinDuration", px->_after, (void *)d);',
        "[out presentDrawable:d", "[px release]")
ordered(function(wm, "\n_MetalLayer_nextDrawable(void *obj) {"), "if (wmtr_enabled())", "return STATUS_SUCCESS;",
        "if (g_madeira_vsync_mode == 2)", "params->ret = 0;",
        'deck_log_present_surface("presentSkipped", 0.0, (void *)params->handle);', "return STATUS_SUCCESS;",
        "[(CAMetalLayer *)params->handle nextDrawable]")
assert 'madeira_log_present_cadence(s ? "presentVTInterp" : "presentVTWorker", 0.0);' in wm
assert "deck_trace_configure();" in function(win, "void winios_session_reset(void) {")
assert "winios_session_reset();" in (app / "WineProcessBridge.m").read_text()
assert "madeiraSetWindowHidden:l.hidden" in function(win, "static void winios_sync_metal_hidden(NSNumber *key, CALayer *l) {")
assert "madeiraSetWindowHidden:win.hidden" in function(win, "CAMetalLayer *winios_metal_layer_for_hwnd(void *hwnd) {")
print("Visible trace: verified drawable, deferred, RAW skip, remote and generated routes", flush=True)

with tempfile.TemporaryDirectory() as directory:
    tmp = Path(directory).resolve()
    env = {k: v for k, v in os.environ.items() if not k.startswith("MADEIRA_")}
    env.update(TMPDIR=str(tmp), CLANG_MODULE_CACHE_PATH=str(tmp / "modules"))
    # Use a deterministic host clock with the full ring. Cut only WineMetal's
    # unrelated diagnostics after the frame-ring block. Keep its two-argument
    # entry for asynchronous and already submitted work.
    (tmp / "clock.h").write_text("#include <mach/mach_time.h>\nextern uint64_t ticks;\n"
                                 "#define mach_absolute_time() ticks\n")
    (tmp / "cadence.m").write_text(
        "#include <stdint.h>\n#include <stddef.h>\n#include <stdatomic.h>\n"
        "static _Atomic uint64_t g_madeira_present_count;\n" +
        cut(wm, "static __thread int t_madeira_made_next;", "  /* iOS-Madeira quiet mode: counter always ticks") +
        "  (void)n; (void)path; (void)after;\n}\n" +
        function(wm, "static inline void madeira_log_present_cadence(const char *path, double after) {") +
        """
void submit(void *src, int made) {
    if (made) t_madeira_made_next = 1;
    deck_log_present_surface("host", 0.0, src);
}
void unclassified(void) { madeira_log_present_cadence("presentFramegen", 0.0); }
uint64_t presents(void) { return atomic_load(&g_madeira_present_count); }
int enabled(void) { return atomic_load(&g_deck_trace_filter) != NULL; }
""")
    (tmp / "trace.h").write_text(
        function(win, "- (BOOL)deckTraceHidden {") +
        function(win, "- (void)madeiraSetWindowHidden:(BOOL)hidden {") + "@end\n" +
        function(win, "static BOOL deck_trace_window_hidden(") +
        function(win, "static int deck_trace_consume_hidden(void *opaque) {") +
        function(win, "static void deck_trace_configure(void) {"))

    def run(*args, **kw):
        return subprocess.run(args, cwd=tmp, env=env, check=True, timeout=60, **kw)

    cc = ["xcrun", "--sdk", "macosx", "clang", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
          "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-I", app, "-I", native / "build", "-I", tmp]
    run(*cc, "-include", "clock.h", "-c", app / "BCDFrameRing.c", "-o", "ring.o")
    run(*cc, "-fno-objc-arc", "-c", "cadence.m", "-o", "cadence.o")
    run("xcrun", "ar", "rcs", "libcadence.a", "cadence.o")
    run(*cc, "-fobjc-arc", "-Wno-unused-function", "-c", Path(__file__).resolve().with_name("VisibleTrace.m"),
        "-o", "window.o")
    run(*cc, "window.o", "ring.o", "libcadence.a", "-Wl,-dead_strip,-export_dynamic",
        "-framework", "Foundation", "-o", "trace")
    run(tmp / "trace")
    exports = set(run("xcrun", "nm", "-gjU", "trace", capture_output=True, text=True).stdout.splitlines())
    assert "_bcd_frame_ring_push" in exports
    assert not {"_deck_frame_ring_push_guest", "_deck_trace_set_filter"} & exports
    print("Visible trace: PASS (static link, private helpers, ASan and UBSan)")
