"""Parse single-SCF diagnostics using absolute step and event, including pre-mixing norms."""
import re


def read_trace(log):
    lines = {}
    state = None
    for kind, line in re.findall(r'<(scf_trace|adaptive_scf)> ([^\n<]+)', log):
        fields = dict(re.findall(r'(\w+)=(\S+)', line))
        if 'checkpoint' in fields:
            state = fields
            continue
        if 'total_moment' in fields:
            if not lines:
                raise ValueError('magnetization before the first SCF step')
            fields['moments']=str(max(lines))
            fields['total']=fields.pop('total_moment')
        if 'mix' in fields:
            key = 'step'
        elif kind == 'scf_trace':
            key = next((k for k in ('begin','decision','pulay','grid','moments','stop','forecast',
                                    'autopath','secants','spin_norm') if k in fields), None)
            if not key:
                continue
        else:
            continue
        i = int(fields[key])
        target = lines.setdefault(i, {})
        label = key if key != 'stop' else 'stop_'+fields['site']
        if label in target:
            raise ValueError(f'duplicate record {label}, step {i}')
        target[label] = fields
    if not lines or sorted(lines) != list(range(1, max(lines)+1)) or any(
            not {'decision','stop_end','begin'} <= set(row) for row in lines.values()):
        raise ValueError('missing SCF decision data')
    return state, lines
