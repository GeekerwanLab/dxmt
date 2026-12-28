// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 GeekerwanLab
// Additional permission under GPL section 7: Madeira Converter Exception, see LICENSE-MADEIRA.md.
// Only window identity and the clock are synthetic. Production code supplies
// the session gate, visibility bit, callback, cadence and both frame rings.
#import <Foundation/Foundation.h>
#import <QuartzCore/CAMetalLayer.h>
#include <assert.h>
#include "BCDFrameRing.h"
#include "madeira_cfg.h"

@interface MadeiraWindowMetalLayer : NSObject {
    int _windowHidden;
}
- (void)madeiraSetWindowHidden:(BOOL)hidden;
- (BOOL)deckTraceHidden;
@end
@implementation MadeiraWindowMetalLayer
#include "trace.h"  // two real methods and @end, followed by the C filter

@interface Drawable : NSObject
@property(nonatomic, strong) id layer;
@end
@implementation Drawable
@end

extern void submit(void *source, int made);
extern void unclassified(void);
extern uint64_t presents(void);
extern int enabled(void);

uint64_t ticks;
static unsigned gateCalls;
void bcd_pause_gate_pass(void) { ++gateCalls; }

static void present(id source, uint64_t time, int made) {
    ticks = time;
    submit((__bridge void *)source, made);
}

static void config(const char *file, const char *lines) {
    FILE *f = fopen(file, "w");
    assert(f && fputs(lines, f) >= 0 && fclose(f) == 0);
}

static void launch(int expected) {
    deck_trace_configure();
    assert(enabled() == expected);
}

static void checkLaunch(void) {
    // The runner's working directory is private, including the global file.
    setenv("MADEIRA_DOCS_DIR", ".", 1);
    setenv("MADEIRA_CFG_GAME", "game.cfg", 1);
    const char *keys[] = {"MADEIRA_STEAM_HOST_APPID", "MADEIRA_DOCK_SESSION", "MADEIRA_STEAM_HOST_LAUNCH", "MADEIRA_EXE"};
    const char *values[] = {"1174180", "1", "1", "explorer.exe"};
    for (int i = 0; i < 4; ++i) setenv(keys[i], values[i], 1);
    config("bcd.cfg", "");
    config("game.cfg", "");
    launch(0);
    config("bcd.cfg", "rdr2-visible-frames = 1\n");
    config("game.cfg", "rdr2-visible-frames = 0\n");
    launch(0);
    config("bcd.cfg", "");
    config("game.cfg", "rdr2-visible-frames = 1\n");
    for (int i = 0; i < 4; ++i) {
        unsetenv(keys[i]);
        launch(0);
        setenv(keys[i], i == 0 ? "11741801" : "0", 1);
        launch(0);
        setenv(keys[i], values[i], 1);
    }
    setenv("MADEIRA_DOCK_INSTALLS_SESSION", "1", 1);
    launch(0);
    unsetenv("MADEIRA_DOCK_INSTALLS_SESSION");
    launch(1);
}

// Five seconds of 30 guest presents/s plus 10 hidden presents/s. The ring
// defers its newest slot. The last hidden sentinel must reach the watchdog.
static void sample(Drawable *game, Drawable *launcher, int filter) {
    bcd_frame_reader hud = bcd_frame_reader_start(), csv = bcd_frame_reader_start();
    bcd_frame_reader made = bcd_frame_made_reader_start();
    bcd_frame_stats_begin();
    uint64_t base = ticks + 1000000, expected[200], got[210], lost;
    unsigned n = 0, before = gateCalls;
    uint64_t guest = bcd_frame_ring_count(), total = presents(), generated = bcd_frame_made_count();
    for (unsigned i = 0; i < 150; ++i) {
        uint64_t t = base + i * 1000000000ULL / 30;
        present(game, t, 0);
        expected[n++] = t;
        if (i % 3 == 0) {
            present(launcher, t + 16000000, 0);
            if (!filter) expected[n++] = t + 16000000;
        }
        if (i % 5 == 0) present(launcher, t + 17000000, 1);
    }
    present(launcher, base + 5000000000ULL, 0);
    assert(bcd_frame_ring_count() == guest + 201 && presents() == total + 231);
    assert(bcd_frame_made_count() == generated + 30 && gateCalls == before + 201);
    bcd_frame_summary stats;
    bcd_frame_stats_read(&stats);
    assert(stats.frames == 200 && stats.first_ticks == base && stats.last_ticks == ticks && !stats.stalls);
    assert(bcd_frame_ring_drain(&hud, got, 210, &lost) == n && !lost && !memcmp(got, expected, n * sizeof(*got)));
    unsigned taken = 0;
    for (;;) {
        unsigned now = bcd_frame_ring_drain(&csv, got + taken, 7, &lost);
        assert(!lost);
        if (!now) break;
        taken += now;
    }
    assert(taken == n && !memcmp(got, expected, n * sizeof(*got)));
    assert(bcd_frame_made_drain(&made, got, 210, &lost) == 29 && !lost);
    assert(n == (filter ? 150 : 200));
    printf("Visible trace: filter=%d HUD/CSV %u samples in 5 s, raw 201, pause 201, generated 30, total 231\n", filter, n);
}

static void transitions(Drawable *game, Drawable *launcher, MadeiraWindowMetalLayer *window) {
    bcd_frame_reader reader = bcd_frame_reader_start();
    uint64_t t = ticks, got[16], lost;
    present(window, t + 1, 0);  // RAW skip directly supplies the layer
    present(nil, t + 2, 0);
    present([NSObject new], t + 3, 0);
    [window madeiraSetWindowHidden:NO];
    present(launcher, t + 4, 0);
    [window madeiraSetWindowHidden:YES];
    present(launcher, t + 5, 0);
    ticks = t + 6;
    unclassified();
    launcher.layer = nil;
    present(launcher, t + 7, 0);
    launcher.layer = window;
    present(game, t + 8, 0);
    assert(bcd_frame_ring_drain(&reader, got, 16, &lost) == 5 && !lost);
    unsigned offsets[] = {2, 3, 4, 6, 7};
    for (int i = 0; i < 5; ++i) assert(got[i] == t + offsets[i]);

    // Wrap the physical ring and prove a hidden slot never replays an old stamp.
    reader = bcd_frame_reader_start();
    t = ticks;
    for (unsigned i = 1; i <= 4205; ++i) present(i % 2 ? game : launcher, t + i, 0);
    uint64_t wrapped[4096];
    assert(bcd_frame_ring_drain(&reader, wrapped, 4096, &lost) == 2040 && lost == 124);
    for (unsigned i = 0; i < 2040; ++i) assert(wrapped[i] == t + 125 + 2 * i);
}

int main(void) {
    @autoreleasepool {
        bcd_frame_set_timebase(1, 1);
        checkLaunch();
        MadeiraWindowMetalLayer *window = [MadeiraWindowMetalLayer new];
        [window madeiraSetWindowHidden:YES];
        Drawable *game = [Drawable new], *launcher = [Drawable new];
        game.layer = [MadeiraWindowMetalLayer new];
        launcher.layer = window;
        config("game.cfg", "rdr2-visible-frames = 0\n");  // re-read only at the next launch
        sample(game, launcher, 1);
        transitions(game, launcher, window);
        launch(0);
        sample(game, launcher, 0);
        config("game.cfg", "rdr2-visible-frames = 1\n");
        launch(1);
        setenv("MADEIRA_STEAM_HOST_APPID", "42", 1);
        launch(0);
        sample(game, launcher, 0);
    }
    return 0;
}
