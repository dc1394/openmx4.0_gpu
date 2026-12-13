"""Host compiler policy shared by the production solver-state extraction tests."""
import os
import resource
import shlex
from pathlib import Path
import subprocess
import sys


def bounded_stack():
    # An unlimited Linux stack can overlap ASan's shadow address range.
    # Darwin can reject setrlimit even for a stack already bounded by CI.
    if not sys.platform.startswith('linux'):
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
    limit = 8 * 1024 * 1024
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    if soft == resource.RLIM_INFINITY or soft > limit:
        resource.setrlimit(resource.RLIMIT_STACK, (limit, hard))


def compiler_command(language, compiler=None):
    """Use the configured compiler/flags, with a portable sanitizer policy.

    CMake supplies the same driver as the core to avoid mixing GCC and Clang
    sanitizer runtimes. C callers must use -x c for the source and reset -x
    before passing the shared library; their driver can therefore be C++.
    """
    variable, default, standard = ('CXX', 'c++', 'c++17') if language == 'c++' else ('CC', 'cc', 'c11')
    command = shlex.split(compiler or os.environ.get(variable, default))
    command += shlex.split(os.environ.get('CXXFLAGS' if language == 'c++' else 'CFLAGS', ''))
    command += ['-std=' + standard, '-O1', '-g']
    # Apple's ASan replaces allocation operators across dylibs and takes
    # precedence over the test's throwing-allocation interposers. Match the
    # Darwin core configuration; Linux continues to sanitize every fixture.
    sanitizers = os.environ.get('OPENMX_TEST_SANITIZERS',
                                'OFF' if sys.platform == 'darwin' else 'ON')
    if sanitizers not in ('ON', 'OFF'):
        raise ValueError('OPENMX_TEST_SANITIZERS must be ON or OFF')
    if sanitizers == 'ON':
        command += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all']
    # Fixed-address ELF executables avoid occasional Linux ASan shadow-map
    # collisions. Darwin uses its normal PIE executables and sanitizer layout.
    if sys.platform.startswith('linux'):
        command += ['-fno-pie', '-no-pie']
    return command


def compile_c_objects(folder, *sources):
    """Compile C11 sources for fixtures linked with the C++ driver."""
    command = compiler_command('c') + ['-x', 'c', '-c']
    objects = []
    for source in sources:
        obj = folder / (source.stem + '.o')
        subprocess.run(command + [str(source), '-o', str(obj)], check=True)
        objects.append(str(obj))
    return objects


def allocation_fault_source(folder):
    """Link Darwin's dyld interposers from a dylib, not the main executable."""
    source = Path(__file__).resolve().parents[1] / 'core/tests/allocation_faults.cpp'
    if sys.platform != 'darwin':
        return str(source)
    library = folder / 'libopenmx_test_allocation_faults.dylib'
    if not library.exists():
        subprocess.run(compiler_command('c++') + ['-dynamiclib', '-fPIC', str(source),
                       '-Wl,-install_name,' + str(library), '-o', str(library)], check=True)
    return str(library)


def allocation_fault_environment(folder):
    if sys.platform != 'darwin':
        return {}
    library = folder / 'libopenmx_test_allocation_faults.dylib'
    if not library.is_file():
        raise FileNotFoundError(library)
    previous = os.environ.get('DYLD_INSERT_LIBRARIES', '')
    return {'DYLD_INSERT_LIBRARIES': str(library) + (':' + previous if previous else '')}
