#!/usr/bin/env python3
"""Short integration checks for v13 input dispatch and Pulay updates.

These intentionally capped traces cannot be used for convergence or speed.
"""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from benchmark_adaptive_scf import digest,launch
from benchmark_scf_v10 import observe, prepare
from plan_scf_v10 import case, HISTORY, SCREEN
from report_scf_v7 import keywords,pack,records
from report_scf_v13 import extra, screen


def run(args):
    args.work=args.work.resolve()
    args.work.mkdir(parents=True,exist_ok=False)
    (args.work/'DFT_DATA19').symlink_to(ROOT/'DFT_DATA19',target_is_directory=True)
    args.baseline=args.candidate=args.binary.resolve(strict=True)
    args.cpu,args.gpu,args.threads,args.timeout,args.rank_prefix=True,None,1,300,''
    results={}
    def evaluate(key,name,base,opts):
        directory=args.work/key
        source=(ROOT/'benchmarks/inputs/adaptive'/(name+'.dat')).read_text()
        settings={'scf.Adaptive.VerifyUpdate':'on','scf.maxIter':12,'scf.criterion':'1e-14',**opts}
        mode,text,_=prepare(source,case(base,settings),'probe',True)
        row=launch(args,directory,mode,text)
        observe(directory,row)
        row.update(session='Functional',system=name)
        log=(directory/'log').read_text()
        data=(directory/'input.dat').read_text()
        screen(row,keywords(data),source)
        extra(directory,row,[])
        fingerprints=list(records(log,'<scf_verify> '))
        checks=[(x['step'],x['history'],x['density']) for x in fingerprints]
        if len(checks)<3:
            raise ValueError('missing Pulay update signatures')
        results[key]=dict(input=data,log_sha256=digest(directory/'log'),steps=row['steps'],
                          screening=row.get('screening'),scope=row.get('scf_scope'),
                          fixed=row.get('scf_fixed'),floor=row.get('scf_filter'),
                          updates=checks)
        print(key,len(checks),'updates verified',flush=True)
        return checks
    ordinary=evaluate('ordinary','Al4k3','A5',{HISTORY:15})
    fe={HISTORY:15,SCREEN+'FreeElectron':'on',SCREEN+'Electrons':12}
    for scope in ('vacuum','nonmetal','unknown','bulk-metal'):
        result=evaluate(scope,'Al4k3','NS',{**fe,SCREEN+'Rule':'on',SCREEN+'Scope':scope})
        if scope!='bulk-metal' and result!=ordinary:
            raise ValueError('restricted domain changed conventional Pulay updates')
    floor=[evaluate('floor'+str(f),'Al4k3slab','NS',{**fe,SCREEN+'Floor':f}) for f in (0.,.15)]
    if floor[0]==floor[1]:
        raise ValueError('the nonzero-G floor never changed a low-frequency update')
    for mag in (.2,.4,.8):
        key=f'fixed{mag}'
        evaluate(key,'Fe2k5','K1S',{HISTORY:12,'scf.Adaptive.FixedWidths':f'0.2 {mag}'})
        if not results[key]['fixed']:
            raise ValueError('missing fixed-width records')
    pack(args.work/'checks.json.gz',results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary',type=Path)
    parser.add_argument('work',type=Path)
    parser.add_argument('--mpiexec',default='mpiexec')
    parser.add_argument('--ranks',type=int,default=2)
    run(parser.parse_args())
