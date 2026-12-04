from pathlib import Path
import argparse,json
from streetcraft.traffic_correction import build_mask
p=argparse.ArgumentParser();p.add_argument('--bank',type=Path,required=True);p.add_argument('--collection',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--expected-sha',required=True);a=p.parse_args();r=build_mask(a.bank,a.collection,a.out,a.expected_sha);print(json.dumps(r,indent=2))
