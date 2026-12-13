"""Select the direct CUDA/HIP branches for source-based checks.

Production builds let the C preprocessor select these branches. Legacy
extraction tests need the same view before they supply their own headers,
macros and compiler flags. Preserve every unrelated conditional verbatim.
"""
from pathlib import Path
import re

_BRANCH = re.compile(r"^\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)")
_PRIVATE = re.compile(r'^#include "(openmx_\w+_(?:cuda|hip)\.h)"\s*$', re.MULTILINE)


def select_backend(text, backend):
    backend = backend.upper()
    if backend not in ("CUDA", "HIP", "CPU"):
        raise ValueError(f"Unknown backend {backend!r}")
    predicates = {"OPENMX_GPU_HIP": backend == "HIP", "OPENMX_GPU_CUDA": backend == "CUDA"}
    predicates.update({"!" + name: not value for name, value in predicates.items()})
    output = []
    stack = []
    active = True
    for line in text.splitlines(keepends=True):
        match = _BRANCH.match(line)
        if match:
            directive, test = match.groups()
            test = test.strip()
            if directive in ("if", "ifdef", "ifndef"):
                if directive == "if" and test in predicates:
                    stack.append((active, predicates[test]))
                    active = active and predicates[test]
                    continue
                stack.append(None)
            elif directive == "endif" and stack:
                frame = stack.pop()
                if frame is not None:
                    active = frame[0]
                    continue
            elif stack and stack[-1] is not None:
                parent, taken = stack[-1]
                active = parent and not taken
                if directive == "elif":
                    if test not in predicates:
                        raise ValueError(f"Unsupported #elif {test} in GPU selector")
                    active = active and predicates[test]
                    stack[-1] = (parent, taken or predicates[test])
                continue
        if active:
            output.append(line)
    if any(stack):
        raise ValueError("Unterminated GPU selector")
    return "".join(output)


def native_source(path, backend="CUDA"):
    """Read a selected translation unit, including its private device routines."""
    path = Path(path)
    text = select_backend(path.read_text(), backend)

    def private_include(match):
        name = match.group(1)
        for directory in (path.parent, path.parent / "backends/hip/include"):
            candidate = directory / name
            if candidate.is_file():
                body = candidate.read_text()
                if body.startswith(f"/* Private to {path.name}."):
                    return body
                break
        return match.group(0)

    return _PRIVATE.sub(private_include, text)


def sdk_source(path, backend="CUDA"):
    """Resolve the one-token SDK aliases for fixtures that mock vendor calls.

    Use the production headers for the mapping. State/ownership tests which
    implement the portable interfaces directly use native_source instead.
    """
    directory = Path(path).parent
    aliases = {"OpenMXGpuWait": "wait_hipfunc" if backend.upper() == "HIP" else "wait_cudafunc"}
    for api in ("runtime", "blas", "solver", "complex"):
        text = (directory / f"openmx_gpu_{api}.h").read_text()
        hip, cuda = text.split("#elif OPENMX_GPU_CUDA || OPENMX_GPU_HOST", 1)
        branch = hip if backend.upper() == "HIP" else cuda
        aliases.update(re.findall(r"^#define ((?:OpenMX|OPENMX_)\w+) (\w+)$", branch, re.M))
    tokens = re.compile(r'''//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b\w+\b''', re.S)
    return tokens.sub(lambda token: aliases.get(token[0], token[0]), native_source(path, backend))
