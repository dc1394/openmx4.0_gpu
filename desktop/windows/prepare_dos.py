"""Give upstream DosMain's eight C99 VLA workspaces native MSVC storage.

Arithmetic, loops, binary format and OpenMX source files are unchanged. The
generated C file owns two contiguous rows per array, releasing them at every
return and at the function's end. Fail if upstream changes invalidate the port.
"""
from pathlib import Path
import re
import sys


def mask_c(source):
    return re.sub(
        r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        lambda match: "".join("\n" if char == "\n" else " " for char in match[0]),
        source,
        flags=re.S,
    )


def prepare(source):
    declaration = re.compile(r"double ssum\[2\]\[Dos_N\](, Doss\[2\]\[Dos_N\])?;")
    masked = mask_c(source)
    depth = 0
    start = 0
    regions = []
    for index, char in enumerate(masked):
        if char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0 and declaration.search(masked, start, index):
                regions.append((start, index))
    if len(regions) != 8:
        raise ValueError("Upstream DOS VLA count changed; review the native port.")
    for start, end in reversed(regions):
        body = source[start : end + 1]
        match = declaration.search(body)
        if not match or len(declaration.findall(body)) != 1:
            raise ValueError("Unexpected DOS workspace declarations.")
        second = bool(match[1])
        cleanup = "free(ssum[0]);" + (" free(Doss[0]);" if second else "")
        replacements = [
            (ret.start(), ret.end(), "{ " + cleanup + " return; }")
            for ret in re.finditer(r"\breturn\s*;", mask_c(body))
        ]
        for first, last, text in reversed(replacements):
            body = body[:first] + text + body[last:]
        allocation = (
            "double *ssum[2] = {NULL, NULL};\n"
            + ("  double *Doss[2] = {NULL, NULL};\n" if second else "")
            + "  if (!openmx_dos_allocate_rows(ssum, Dos_N)"
            + (" || !openmx_dos_allocate_rows(Doss, Dos_N)" if second else "")
            + ") { " + cleanup + ' fprintf(stderr, "Invalid DOS grid or allocation failure.\\n"); return; }'
        )
        body = declaration.sub(lambda _: allocation, body, count=1)
        body = body[:-1] + "\n  " + cleanup + "\n}"
        source = source[:start] + body + source[end + 1 :]
    helper = r'''
/* MSVC port storage; the original numerical loops follow unchanged. */
#include <stdlib.h>
#include <stdint.h>
static int openmx_dos_allocate_rows(double *rows[2], int count)
{
  if (count <= 0 || (size_t)count > SIZE_MAX / (2 * sizeof(double))) return 0;
  rows[0] = (double *)malloc((size_t)count * 2 * sizeof(double));
  if (!rows[0]) return 0;
  rows[1] = rows[0] + count;
  return 1;
}
'''
    return helper + source


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(prepare(Path(sys.argv[1]).read_text(encoding="utf-8")), encoding="utf-8")
    if len(sys.argv) == 5:
        allocator = Path(sys.argv[3]).read_text(encoding="utf-8")
        header = '#include "openmx_common.h"'
        if allocator.count(header) != 1:
            raise ValueError("Review upstream DOS allocator includes.")
        allocator = allocator.replace(header, '''
/* The standalone allocator needs only the legacy complex value layout. */
typedef struct DCOMPLEX { double r, i; } dcomplex;
#ifdef _WIN32
#define strcasecmp _stricmp
#else
#include <strings.h>
#endif
''')
        Path(sys.argv[4]).write_text(allocator, encoding="utf-8")
