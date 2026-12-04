from pathlib import Path
import subprocess,sys
scripts=Path(__file__).parent
out=Path('/Users/joeroche/Developer/active/streetcraft/runs/exp_graph/overnight-bootstrap')
for script,target in [('audit_recovery_arena_npc.py','recovery-arena-npc-audit.json'),('search_arena_longitudinal.py','recovery-arena-piecewise-search.json')]:
 subprocess.run([sys.executable,str(scripts/script),'--out',str(out/target)],check=True)
