#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
printf '\nRecent commits\n'
git log -n 5 --oneline
printf '\nWorking tree\n'
git status -s
printf '\nLiving specification\n'
cat PRD.md
printf '\nLatest results table\n'
python3 - <<'PY'
from pathlib import Path
root = Path('.viz')
tables = []
for directory in root.iterdir() if root.is_dir() else []:
    if any(word in directory.name.lower() for word in ('holdout', 'sealed', 'confirmatory')):
        continue
    table = directory / 'results-table.md'
    if directory.is_dir() and not directory.is_symlink() and table.is_file() and not table.is_symlink():
        tables.append(table)
latest = max(tables, key=lambda path: path.stat().st_mtime) if tables else None
print(f'{latest}\n' + '\n'.join(latest.read_text().splitlines()[:16]) if latest else 'No results table available.')
PY
