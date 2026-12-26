#!/usr/bin/env python3
"""Run the real WoW64 SM50 compile thunk against a synthetic guest window.

Pass a baseline winemetal_unix.c as the optional argument to compare versions.
Only the compiler entry point and the guest base are supplied by the fixture.
"""
from pathlib import Path
import subprocess
import sys
import tempfile

src = Path(__file__).resolve().parents[2] / "src"
source = Path(sys.argv[1]) if len(sys.argv) > 1 else src / "winemetal/unix/winemetal_unix.c"
text = source.read_text()
ptr = text.index("static inline void *\nUInt32ToPtr(")
start = text.index("struct SM50_SHADER_EMULATE_VERTEX_STREAM_OUTPUT_DATA32 {")
end = text.index("static NTSTATUS\nthunk32_SM50GetCompiledBitcode(", start)

cc = ["clang", "-std=c11", "-I", src / "airconv", "-I", src / "winemetal"]
# Check the guest layout with the actual public header and a 32-bit compiler target.
subprocess.run([*cc, "-target", "i686-w64-windows-gnu", "-ffreestanding", "-fsyntax-only", "-x", "c", "-"],
               text=True, check=True, input=r"""
#include "airconv_thunks.h"
typedef struct SM50_SHADER_PSO_VERTEX_INTERFACE_DATA Vertex;
_Static_assert(sizeof(Vertex) == 16 && offsetof(Vertex, type) == 4 &&
               offsetof(Vertex, vertex_bytecode) == 8 && offsetof(Vertex, vertex_bytecode_size) == 12,
               "i686 vertex interface changed");
""")

fixture = r"""
#include "airconv_thunks.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

typedef int NTSTATUS;
#define STATUS_SUCCESS 0
#undef TARGET_OS_IOS
#define TARGET_OS_IOS 1

// Guest pointers are offsets. Use the public i686 layout independently of the thunk.
struct guest {
  uint32_t reserved;
  struct { uint32_t next, type, bytecode, size; } vertex;
  uint32_t pixel[5], common[3];
  char dxbc[4];
};
#define OFFSET(field) offsetof(struct guest, field)
static struct guest g = {
  0, {OFFSET(pixel), SM50_SHADER_PSO_VERTEX_INTERFACE, OFFSET(dxbc), 4},
  {OFFSET(common), SM50_SHADER_PSO_PIXEL_SHADER, 0x12345678, 0, 7},
  {0, SM50_SHADER_COMMON, SM50_SHADER_METAL_320}, {'D','X','B','C'}
};
static unsigned long ios_wow_base(void) { return (unsigned long)&g; }
""" + text[ptr:text.index("\n}", ptr) + 2] + "\n" + text[start:end] + r"""
static bool with_vertex;

AIRCONV_API int SM50Compile(sm50_shader_t shader, struct SM50_SHADER_COMPILATION_ARGUMENT_DATA *head,
                            const char *name, sm50_bitcode_t *bits, sm50_error_t *error) {
  assert(!shader && !name && !bits && !error);
  assert(head->type == SM50_SHADER_ARGUMENT_TYPE_MAX);
  struct SM50_SHADER_PSO_PIXEL_SHADER_DATA *ps = head->next;
  if (with_vertex) {
    struct SM50_SHADER_PSO_VERTEX_INTERFACE_DATA *vs = head->next;
    assert(vs && vs->type == SM50_SHADER_PSO_VERTEX_INTERFACE);
    assert(vs->vertex_bytecode == (g.vertex.bytecode ? g.dxbc : NULL));
    assert(vs->vertex_bytecode_size == g.vertex.size);
    ps = vs->next;
  }
  assert(ps && ps->type == SM50_SHADER_PSO_PIXEL_SHADER);
  assert(ps->sample_mask == 0x12345678 && ps->unorm_output_reg_mask == 7);
  struct SM50_SHADER_COMMON_DATA *common = ps->next;
  assert(common && common->type == SM50_SHADER_COMMON && common->metal_version == SM50_SHADER_METAL_320);
  assert(!common->next);
  return 42;
}

static void run(bool paired) {
  with_vertex = paired;
  struct sm50_compile_params32 params = {.args = paired ? OFFSET(vertex) : OFFSET(pixel)};
  assert(thunk32_SM50Compile(&params) == STATUS_SUCCESS && params.ret == 42);
}

int main(void) {
  run(false);
  run(true);
  g.vertex.size = 0;
  run(true);
  g.vertex.bytecode = 0;
  run(true);
  puts("PASS: SM50 guest vertex interface, zero length, null bytecode and unpaired pixel shader");
}
"""
with tempfile.TemporaryDirectory(prefix="dxmt-sm50-") as directory:
    binary = Path(directory) / "sm50"
    subprocess.run([*cc, "-O2", "-Wall", "-Wextra", "-fsanitize=address,undefined", "-x", "c", "-", "-o", binary],
                   input=fixture, text=True, check=True)
    subprocess.run([binary], cwd=directory, check=True)
