#!/usr/bin/env python3
"""Fresh-process legal collection; rendering is a separate post-hoc process."""
import argparse
import json
from pathlib import Path
from legal_policy_release import release_contract,install_source,select_source

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release',type=Path,required=True);p.add_argument('--spec',required=True)
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--result',type=Path,required=True)
    p.add_argument('--allow-intermediate',action='store_true');args=p.parse_args()
    spec=json.loads(args.spec)
    from live_runner_server import validate_request
    spec=validate_request(spec,v21_release=True)
    data,sources=release_contract(args.release,args.allow_intermediate);install_source(select_source(data,sources,spec['policy']))
    from collect_showcase import collect
    result=collect(spec['policy'],spec['seed'],spec['difficulty'],args.archive,mode=spec['mode'],release_path=args.release,allow_intermediate=args.allow_intermediate)
    args.result.write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
