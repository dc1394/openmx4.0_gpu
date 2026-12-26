"""Generate the frozen v7 family, seed blocks and post-pilot sample sizes."""
import argparse
import json
from pathlib import Path
import random


def order(seed):
    rng=random.Random(seed)
    warmup=[0,1]
    rng.shuffle(warmup)
    timed=[0,1]
    rng.shuffle(timed)
    return timed[0]


def design(dna_limit=10):
    # In each consecutive block of two startups, randomize which of them
    # times the candidate first. Do not constrain the order of the warmups.
    rng=random.Random(2026122403)
    family=[]
    for name,control,candidate,goal,effect,cap in [
            ('Al108k2T900','L9-5','Auto5L9','speed',.05,16),
            ('DNA','A5','Auto5','noninferiority',.005,dna_limit)]:
        seeds={}
        for phase,n in [('P',3),('V',cap)]:
            for index in range(1,n+1):
                if index%2:
                    first=rng.randrange(2)
                while True:
                    seed=rng.randrange(2**31)
                    if order(seed)==first and seed not in seeds.values():
                        break
                seeds[f'{phase}{index:02d}-{name}']=seed
                first=1-first
        family.append(dict(name=name,goal=goal,control=control,candidate=candidate,effect=effect,
                           pilot=[k for k in seeds if k.startswith('P')],seeds=seeds))
    return family


def allocate(pilot, dna_limit):
    family=design(dna_limit)
    for spec,stats in zip(family,pilot,strict=True):
        if spec['name']!=stats['name'] or not stats['n_with_allowance']:
            raise ValueError('pilot variance unavailable')
        n=max(4,stats['n_with_allowance'])
        spec['required']=n
        limit=min(n,dna_limit) if spec['name']=='DNA' else n
        spec['validation']=[k for k in spec['seeds'] if k.startswith('V')][:limit]
    return family


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',type=Path)
    parser.add_argument('--dna-limit',type=int,default=10,choices=range(2,29))
    args=parser.parse_args()
    plan=allocate(json.loads(args.pilot.read_text()),args.dna_limit) if args.pilot else design(args.dna_limit)
    print(json.dumps(plan,indent=2))
