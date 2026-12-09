#!/usr/bin/env python3
"""Inspect and maintain a local file-backed experiment lineage graph."""
import argparse
import json
from pathlib import Path
from streetcraft.exp_graph import AXES, DEFAULT_STORE, diff, edit, markdown, node, read_graph, write_atomic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, default=DEFAULT_STORE)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('init', 'tree', 'render'):
        sub.add_parser(name)
    sub.add_parser('show').add_argument('id')
    d = sub.add_parser('diff')
    d.add_argument('left')
    d.add_argument('right')
    d.add_argument('--config-only', action='store_true')
    for cmd in ('register', 'spawn'):
        p = sub.add_parser(cmd)
        p.add_argument('id')
        p.add_argument('--parent', required=(cmd == 'spawn'))
        p.add_argument('--axis', choices=AXES, required=True)
        p.add_argument('--hypothesis', required=True)
        p.add_argument('--set', type=json.loads, default={}, help='JSON config changes')
        if cmd == 'register':
            p.add_argument('--kind', required=True)
    u = sub.add_parser('update')
    u.add_argument('id')
    u.add_argument('--set', required=True, type=json.loads, help='JSON receipt fields')
    a = parser.parse_args()
    nodes = read_graph(a.store)
    if a.command == 'init':
        from streetcraft.sweep import initialize
        initialize(a.store)
    elif a.command == 'tree':
        print(markdown(nodes), end='')
    elif a.command == 'render':
        a.store.mkdir(parents=True, exist_ok=True)
        out = a.store / 'GRAPH.md'
        write_atomic(out, markdown(nodes))
        print(out)
    elif a.command == 'show':
        print(json.dumps(nodes[a.id], indent=2))
    elif a.command == 'diff':
        before, after = nodes[a.left], nodes[a.right]
        if a.config_only:
            before, after = before['config'], after['config']
        print(json.dumps(diff(before, after), indent=2))
    else:
        with edit(a.store) as nodes:
            if a.command == 'register':
                node(nodes, a.id, a.parent, a.kind, a.axis, a.hypothesis, a.set)
            elif a.command == 'spawn':
                from streetcraft.sweep import branch
                branch(nodes, a.id, a.parent, a.axis, a.hypothesis, a.set)
            elif a.command == 'update':
                if {'node_id','parent_id','axis','config','delta_from_parent','kind'} & a.set.keys():
                    parser.error('Lineage and frozen configuration are immutable. Spawn a child.')
                nodes[a.id].update(a.set)


if __name__ == '__main__':
    main()
