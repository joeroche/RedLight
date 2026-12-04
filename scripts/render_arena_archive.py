from pathlib import Path
import argparse,json
from streetcraft.arena_replay import render_recorded_arena
p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--view',default='director');p.add_argument('--duration',type=float,default=30.);a=p.parse_args();print(json.dumps(render_recorded_arena(a.archive,a.out,view=a.view,duration_s=a.duration,fps=10,width=640,height=360,sheet=True)),flush=True)
