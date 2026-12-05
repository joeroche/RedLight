"""Produce a derived supervision artifact without rewriting historical collection metadata."""
from pathlib import Path
import argparse,json
from streetcraft.bicycle_relabel import create

def main():
    p=argparse.ArgumentParser()
    for key in ['source','source-release','out']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--mode',choices=['original','corrected'],default='corrected')
    a=p.parse_args();record=create(a.source,a.source_release,a.out,a.mode)
    print(json.dumps({k:v for k,v in record.items()if k not in ['cases','episodes']},indent=2))
if __name__=='__main__':main()
