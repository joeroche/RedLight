"""Forma mesh dressing for the existing v2.1 kinematic tree. Positions are metres."""
from pathlib import Path
from collections import Counter
import json
import xml.etree.ElementTree as ET

import numpy as np
import mujoco

from .v2p1_scene import build_v2p1_scene_xml, HUMAN_HEIGHTS, CYCLISTS
from .v2p1_contract import PARKED_SLOT_NAMES

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'assets/meshes/sim_v2p1/MANIFEST.json'
HUMANS = {'dad': 'dad', 'kid_0': 'kid0', 'kid_1': 'kid1', 'ped_0': 'ped',
          'ped_1': 'ped', 'mom': 'ped'}
ZERO = (0., 0., 0.)
PAINT = ((.50, .20, .13, 1), (.72, .68, .56, 1), (.27, .42, .40, 1),
         (.30, .37, .46, 1), (.50, .52, .56, 1))


def quat_angles(xyz):
    quat = np.empty(4)
    mujoco.mju_euler2Quat(quat, np.radians(xyz), 'XYZ')
    return quat


def rotate(quat, v):
    out = np.empty(3)
    mujoco.mju_rotVecQuat(out, np.asarray(v, float), quat)
    return out


def compose(a, b):
    out = np.empty(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


def vec(v):
    return ' '.join(f'{x:.10g}' for x in v)


def position(el):
    return np.fromstring(el.get('pos', '0 0 0'), sep=' ')


def attachments(assets, family):
    """Resolve the manifest's parent links, local rotations and repeated instances."""
    poses = {'world': [(np.zeros(3), np.array([1., 0., 0., 0.]))]}
    for mesh, entry in assets.items():
        if not mesh.startswith(family + '_'):
            continue
        attach = entry['attachment']
        poses[mesh] = []
        rot = quat_angles(attach.get('rot', ZERO))
        for origin, axes in poses[attach['parent']]:
            for offset in attach.get('instances', [attach.get('pos', ZERO)]):
                p = origin + rotate(axes, offset)
                poses[mesh].append((p, compose(axes, rot)))
                yield mesh, p, compose(axes, rot)


def clean(body):
    for part in [body, *body.iterfind('.//body')]:
        for g in part.findall('geom'):
            if g.get('contype') == '0' and g.get('conaffinity') == '0':
                part.remove(g)
            else:
                g.set('rgba', '0 0 0 0')


def streetscape(world, asset):
    """Break the existing window strips into bays and dress the existing road surface."""
    def panel(pos, size, color):
        ET.SubElement(world, 'geom', type='box', pos=vec(pos), size=vec(size), rgba=vec(color),
                      mass='0', contype='0', conaffinity='0')

    asphalt = asset.find("texture[@name='asphalt_tex']")
    asphalt.attrib.update(width='256', height='256', rgb1='.205 .211 .22',
                          mark='random', markrgb='.228 .231 .234', random='.18')
    asset.find("material[@name='asphalt_mat']").attrib.update(texuniform='true', texrepeat='.42 .42')
    for geom in world.findall('geom'):
        color = geom.get('rgba', '')
        if color == '0.17 0.18 0.20 1':
            geom.attrib.pop('rgba')
            geom.set('material', 'asphalt_mat')
        elif color == '0.96 0.97 0.98 1':
            geom.set('rgba', '.84 .835 .78 1')
        elif color in ('0.24 0.52 0.24 1', '0.19 0.46 0.22 1'):
            geom.set('rgba', '.36 .45 .30 1' if geom.get('type') == 'box' else '.25 .40 .28 1')
        elif color == '0.20 0.28 0.36 1':
            geom.set('rgba', '.34 .43 .47 1')
        if geom.get('name', '').startswith('building_'):
            x,y,z = position(geom)
            sx,sy,sz = np.fromstring(geom.get('size'),sep=' ')
            stone = np.fromstring(color, sep=' ')
            front = y-np.sign(y)*(sy+.075)
            # Architectural piers articulate the existing floor bands on the street and side facades.
            for cx in np.arange(x-sx+.75, x+sx, 2.5):
                panel((cx, front, sz+.1), (.18,.08,sz-.1), stone)
            for side in (-1, 1):
                for cy in np.arange(y-sy+.7, y+sy, 2.45):
                    panel((x+side*(sx+.07),cy,sz+.1), (.08,.18,sz-.1), stone)
            for j,cx in enumerate(np.arange(x-sx+1.4, x+sx-1., 2.5)):
                glaze = (.31,.38,.39,1) if j%3 else (.46,.43,.36,1)
                panel((cx,front-np.sign(y)*.045,1.38),(.80,.04,.90),glaze)
    for x in np.arange(-12.,109.,2.4):
        if 27 < x < 43:
            continue
        for y in (-5.71,5.71):
            panel((x,y,.123),(.012,.25,.001),(.53,.52,.49,1))


def build_cinema_v2p1_scene_xml(enable_potholes=False):
    source = build_v2p1_scene_xml(enable_potholes)
    tree = ET.fromstring(source)
    original = mujoco.MjModel.from_xml_string(source)
    manifest = json.loads(MANIFEST.read_text())
    meshes = {a['name']: a for a in manifest['assets']}
    placements = manifest['vehicles_assembly_placements']
    asset, world = tree.find('asset'), tree.find('worldbody')
    bodies = {b.get('name'): b for b in world.findall('body')}
    # These static actors get their compiled inertia from the primitive dressing.
    for name in (*PARKED_SLOT_NAMES, 'van', 'construction', *(f'signal_{d}' for d in 'EWNS')):
        bid = original.body(name).id
        ET.SubElement(bodies[name], 'inertial', pos=vec(original.body_ipos[bid]),
                      quat=vec(original.body_iquat[bid]), mass=str(original.body_mass[bid]),
                      diaginertia=vec(original.body_inertia[bid]))
    for name, a in meshes.items():
        ET.SubElement(asset, 'mesh', name=name, file=str(ROOT / a['rel_path']))
    for name, shine, spec, glow in [('paint', .48, .32, 0), ('glass', .8, .35, 0),
                                     ('lamp', .3, .1, .32), ('matte', .12, .08, 0)]:
        ET.SubElement(asset, 'material', name='forma_'+name, shininess=str(shine),
                      specular=str(spec), emission=str(glow))
    counts = Counter()

    def mount(parent, mesh, offset=ZERO, rotation=None, color=None, owner=None):
        owner = owner or parent.get('name', 'world')
        label = f'{owner}__{mesh}'
        i = counts[label]
        counts[label] += 1
        kind = ('glass' if 'glass' in mesh else 'lamp' if mesh.endswith(('lamps', 'hazards', '_lamp'))
                else 'paint' if mesh.endswith(('chassis', '_body')) else 'matte')
        g = ET.SubElement(parent, 'geom', name=label if not i else f'{label}_{i}',
                          type='mesh', mesh=mesh, pos=vec(offset), mass='0',
                          contype='0', conaffinity='0', material='forma_'+kind,
                          rgba=vec(meshes[mesh]['rgba'] if color is None else color))
        if rotation is not None:
            g.set('quat', vec(rotation))
        return g

    moving = ['ego', 'tailgater', 'runner', 'runner2', 'oncoming', 'oncoming2',
              *(f'puller_{i}' for i in range(5))]
    for i, name in enumerate([*moving, *PARKED_SLOT_NAMES, 'van']):
        b = bodies[name]
        clean(b)
        family = ('ego' if name == 'ego' else 'van' if name == 'van' else
                  'suv' if name in ('runner2', 'puller_2', 'parked_l_4', 'parked_r_1') else 'sedan')
        for mesh in meshes:
            if not mesh.startswith(family+'_') or mesh.endswith(('_tire', '_rim')):
                continue
            paint = None
            if mesh == 'ego_chassis':
                paint = (.12, .376, .847, 1)
            elif mesh in ('sedan_body', 'suv_body'):
                paint = (.19, .26, .33, 1) if name == 'parked_occ' else PAINT[i % len(PAINT)]
            mount(b, mesh, (0, 0, -.50 if name in moving else 0), color=paint)
        for j, pos in enumerate(placements['car_wheels']):
            parent = b
            if name in moving:
                parent = next(w for w in b.iter('body') if w.find(f"joint[@name='{name}_wheel{j}']") is not None)
                pos = ZERO
            elif name == 'van':
                pos = (np.sign(pos[0])*1.62, np.sign(pos[1])*.88, .35)
            for piece in ('tire', 'rim'):
                mount(parent, ('ego_' if name == 'ego' else 'traffic_')+piece, pos, owner=f'{name}_wheel{j}')
    drv = bodies['ego'].find("camera[@name='driver_pov']")
    drv.attrib.update(pos='0.70 0.27 0.65', xyaxes='0 -1 0 0.0628 0 0.998', fovy='65')

    def person(b, family, base=ZERO, articulate=False, coat=None):
        for mesh, pivot, rot in attachments(meshes, family):
            part = mesh[len(family)+1:]
            if part == 'vest' and b.get('name') == 'mom':
                continue
            parent = b
            offset = pivot + base
            if articulate and part.endswith(('_l', '_r')):
                segment = part.replace('shoe_', 'shin_')
                limb = b.find(f".//body[@name='{b.get('name')}_{segment}']")
                upper = next((u for u in b.findall('body') if limb in u.findall('body')), None)
                parent = limb
                offset -= position(limb)
                if upper is not None:
                    offset -= position(upper)
            mount(parent, mesh, offset, rot, coat if part == 'torso' else None)

    for name, family in HUMANS.items():
        b = bodies[name]
        clean(b)
        person(b, family, articulate=name in HUMAN_HEIGHTS, coat=(.48, .24, .27, 1) if name == 'mom' else None)
    for name in CYCLISTS:
        b = bodies[name]
        clean(b)
        mount(b, 'bike_frame')
        mount(b, 'bike_fork_bars', placements['bike_fork_bars'])
        for j, axle in enumerate(('wf', 'wr')):
            wb = next(w for w in b.findall('body') if w.find(f"joint[@name='{name}_{axle}']") is not None)
            for mesh in ('bike_wheel_tire', 'bike_wheel_rim'):
                mount(wb, mesh, owner=f'{name}_wheel{j}')
        for mesh, pivot, rot in attachments(meshes, 'cyclist'):
            mount(b, mesh, pivot, rot)
    for name in ('dog', 'goose'):
        clean(bodies[name])
        for mesh, pivot, rot in attachments(meshes, name):
            mount(bodies[name], mesh, pivot, rot)
    clean(bodies['football'])
    mount(bodies['football'], 'play_ball')
    site = bodies['construction']
    clean(site)
    mount(site, 'wet_concrete_patch')
    for x in (-2.4, 2.4):
        for piece in ('construction_cone', 'construction_cone_stripe'):
            mount(site, piece, (x, .72, 0))
        for piece in ('construction_barrier', 'construction_barrier_stripe'):
            mount(site, piece, (x, -.25, 0))
    for x in (-1.05, 1.05):
        person(site, 'ped', base=(x, -.30, 0))

    for direction, angle in zip('EWNS', (180, 0, -90, 90)):
        b = bodies['signal_'+direction]
        clean(b)
        rot = quat_angles((0, 0, angle))
        for mesh in ('signal_pole', 'signal_head'):
            mount(b, mesh, rotation=rot)
        for light, center in zip(('green', 'amber', 'red'), placements['signal_lens_centers']):
            ET.SubElement(b, 'geom', name=f'signal_{direction}_{light}', type='sphere',
                          pos=vec(rotate(rot, center)), size='.134', material='forma_lamp',
                          contype='0', conaffinity='0', mass='0', rgba='.12 .10 .08 1')
    for g in world.findall('geom'):
        if g.get('size') in ('0.08 2.8', '0.06 0.75 0.05', '0.15 0.20 0.05'):
            x, y, z = position(g)
            if g.get('size') == '0.08 2.8':
                for mesh in ('streetlamp_pole', 'streetlamp_lamp'):
                    mount(world, mesh, (x, y, 0), quat_angles((0, 0, 180 if y < 0 else 0)))
            world.remove(g)
        elif g.get('name', '').startswith('curb_'):
            g.set('rgba', '.67 .63 .55 1')
        elif g.get('rgba') == '0.93 0.94 0.96 1':
            g.set('rgba', '.83 .83 .78 1')
    streetscape(world, asset)
    world.find('light').attrib.update(pos='52 -5 24', dir='.42 .55 -.72',
                                      diffuse='.96 .83 .66', specular='.30 .24 .19')
    tree.find('visual/headlight').attrib.update(ambient='.36 .39 .43', diffuse='.29 .31 .34')
    tree.find("asset/texture[@type='skybox']").attrib.update(rgb1='.40 .60 .78', rgb2='.90 .83 .72')
    # ASSUMPTION: why: a local shadow volume resolves tyre contact and curb shadows;
    # drop when: a moving sun frustum can follow the hero without shimmer.
    if tree.find('statistic') is None:
        ET.SubElement(tree, 'statistic', center='52 -2 1', extent='55')
    tree.find('visual/map').set('shadowclip', '1.2')
    tree.find('visual/map').set('shadowscale', '1.15')
    return ET.tostring(tree, encoding='unicode')

