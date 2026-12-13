#!/usr/bin/env python3
"""Run the actual simple-mixing algorithm with calculation-owned history.

MPI reduction and scalar input parsing are modeled. Production mixing,
sign/maximum helpers, input binding, SCF/MD output and velocity/temperature helpers use the actual C++ owners.
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
from native_state_test_support import bounded_stack, compiler_command
from run_cluster_col_state_cpu import function

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--core-library', type=Path, required=True)
    args = parser.parse_args()
    library = args.core_library.resolve(strict=True)
    helpers = (ROOT / 'source/openmx_common.c').read_text()
    mixing = (ROOT / 'source/Simple_Mixing_DM.c').read_text()
    input_source = (ROOT / 'source/Input_std.c').read_text()
    binding_start = input_source.index('  OpenMXMixingHistory *mixing_history=',
                                      input_source.index('int Input_std('))
    binding_end = input_source.index('  OpenMXElectronicViews electronic_storage;', binding_start)
    weight_line = next(line for line in input_source.splitlines()
                       if 'input_double("scf.Init.Mixing.Weight"' in line)
    generated = '\n'.join([function(helpers, 'sgn'), function(helpers, 'largest'),
                            '#include "openmx_mixing_policy.h"',
                            function(mixing, 'Simple_Mixing_DM'),
                            function((ROOT / 'source/init.c').read_text(), 'InitV'),
                            function((ROOT / 'source/MD_pac.c').read_text(), 'Calc_Temp_Atoms'),
                            function((ROOT / 'source/outputfile1.c').read_text(), 'outputfile1'),
                            function((ROOT / 'source/iterout_md.c').read_text(), 'iterout_md')])
    # The fragments run without the MPI collective at the end of Input_std.
    # Any failure to bind the real core state is fatal to this harness.
    generated += '\n#include <cstdlib>\n'
    parse_end = '\n  return;\ninput_failed: std::abort();\n}\n'
    generated += '\nstatic void parse_weight(OpenMXCoreContext *core) {\n'
    generated += input_source[binding_start:binding_end] + weight_line + parse_end
    dynamics_start = input_source.index('  OpenMXDynamicsState *dynamics=',
                                       input_source.index('int Input_std('))
    dynamics_end = input_source.index('  OpenMXMixingHistory *mixing_history=', dynamics_start)
    nose_lines = [line for line in input_source.splitlines()
                  if any('input_double("' + key + '"' in line
                         for key in ['NH.R', 'NH.nzeta', 'NH.czeta'])]
    assert len(nose_lines) == 3
    generated += '\nstatic void parse_nose(OpenMXCoreContext *core) {\n'
    generated += input_source[dynamics_start:dynamics_end] + '\n'.join(nose_lines) + parse_end

    chemical_start = input_source.index('  OpenMXChemicalPotentials *chemical=',
                                       input_source.index('int Input_std('))
    chemical_end = input_source.index('  OpenMXDynamicsState *dynamics=', chemical_start)
    chemical_lines = [line for line in input_source.splitlines()
                      if 'input_double("orderN.InitChemPot"' in line or
                         'chemical->chemical_potential = chemical->chemical_potential/eV2Hartree;' in line]
    assert len(chemical_lines) == 2
    generated += '\nstatic void parse_chemical(OpenMXCoreContext *core) {\n'
    generated += input_source[chemical_start:chemical_end] + '\n'.join(chemical_lines) + parse_end

    with tempfile.TemporaryDirectory(prefix='openmx-mixing-history-') as directory:
        folder = Path(directory)
        (folder / 'mixing_history.inc').write_text(generated)
        executable = folder / 'check'
        command = compiler_command('c++') + [
            '-I' + str(folder), '-I' + str(ROOT / 'core/include'), '-I' + str(ROOT / 'source'),
            str(ROOT / 'tests/mixing_history_harness.cpp'), str(library),
            '-Wl,-rpath,' + str(library.parent), '-o', str(executable)]
        subprocess.run(command, check=True)
        subprocess.run([str(executable), str(folder / 'scf.out')], env=os.environ.copy(), check=True,
                       timeout=120, preexec_fn=bounded_stack)


if __name__ == '__main__':
    main()
