#!/usr/bin/env python3
"""Report Nsight Systems copy, host-call and MPI records independently.

Run only on a dedicated diagnostic. MPI payloads count the recorded API
sizes, not the physical network bytes. CUDA runtime and driver events may
be nested. Durations sum across calls and streams and are not a wall time.
"""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

from report_scf_v7 import write_csv
from report_scf_v10 import dump


def extract(db):
    tables={name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    schema={name:{r[1] for r in db.execute('PRAGMA table_info("'+name+'")')} for name in (
        'CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER',
        'MPI_P2P_EVENTS','MPI_COLLECTIVES_EVENTS','MPI_OTHER_EVENTS') if name in tables}
    rows=[]
    def add(family,source,query):
        for pid,kind,count,elapsed,size,recv in db.execute(query):
            rows.append(dict(family=family,source=source,pid=pid,operation=kind,
                             calls=count,sum_s=elapsed*1.e-9 if elapsed is not None else None,
                             size_B=size,recv_B=recv))
    t='CUPTI_ACTIVITY_KIND_MEMCPY'
    if t in tables and 'ENUM_CUDA_MEMCPY_OPER' in tables:
        pid='(e.globalPid >> 24) & 0xffffff' if 'globalPid' in schema[t] else 'NULL'
        add('device',t,f'''SELECT {pid},d.label,count(*),sum(e.end-e.start),sum(e.bytes),NULL
             FROM {t} e LEFT JOIN ENUM_CUDA_MEMCPY_OPER d ON e.copyKind=d.id GROUP BY 1,2''')
    if 'StringIds' not in tables:
        return rows
    for t,columns in sorted(schema.items()):
        if t=='CUPTI_ACTIVITY_KIND_MEMCPY':
            continue
        mpi=t.startswith('MPI_')
        pid='(e.globalTid >> 24) & 0xffffff' if 'globalTid' in columns else 'NULL'
        name='textId' if mpi else 'nameId'
        if not {'start','end',name}<=columns:
            continue
        size='sum(e.size)' if mpi and 'size' in columns else 'NULL'
        recv='sum(e.recvSize)' if mpi and 'recvSize' in columns else 'NULL'
        where='' if mpi else ("WHERE d.value LIKE '%memcpy%' OR d.value LIKE '%synchronize%' "
                               "OR d.value LIKE '%streamwait%' OR d.value LIKE '%eventquery%'")
        add('MPI' if mpi else 'host API',t,f'''SELECT {pid},d.value,count(*),sum(e.end-e.start),
            {size},{recv} FROM {t} e JOIN StringIds d ON e.{name}=d.id
            {where} GROUP BY 1,2''')
    return rows


def report(database,output,ranks):
    with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        rows=extract(db)
    if not rows:
        raise ValueError('no GPU or MPI events')
    coverage={}
    for family in ('device','host API','MPI'):
        processes={r['pid'] for r in rows if r['family']==family and r['pid'] is not None}
        coverage[family]=dict(processes=len(processes),expected=ranks,
                              all_processes=len(processes)==ranks)
    write_csv(output.with_suffix('.csv'),rows)
    dump(output.with_suffix('.json'),coverage)
    return coverage


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('database',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--ranks',type=int,default=8)
    args=p.parse_args()
    print(report(args.database,args.output,args.ranks))
