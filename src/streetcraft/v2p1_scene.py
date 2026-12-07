"""Additive primitive v2.1 scene; collision-calibrated frozen v2 is untouched.

Limbs are clean kinematic hinge chains. Locomotion stays on the free root;
limb poses are actual MuJoCo body world poses, independently recorded for replay.
"""
import xml.etree.ElementTree as ET
from streetcraft.scene_builder import (build_v2_scene_xml, _v2_parked_car_xml,
                                      BIT_TIRE, BIT_ROAD, BIT_STATIC)

HUMAN_HEIGHTS = {'dad': 1.80, 'kid_0': 1.16, 'kid_1': 1.24, 'ped_0': 1.74, 'ped_1': 1.74}
CYCLISTS = ('cross_cyc', 'cyc_0', 'cyc_1', 'cyc_2', 'cyc_3')
LIMB_PARTS = ('upper_arm_l', 'forearm_l', 'upper_arm_r', 'forearm_r',
              'thigh_l', 'shin_l', 'thigh_r', 'shin_r')
VRU_BODY_NAMES = tuple(f'{n}_{part}' for n in HUMAN_HEIGHTS for part in LIMB_PARTS)


def _segment(parent, name, pos, length, radius, color):
    b = ET.SubElement(parent, 'body', name=name, pos=' '.join(map(str, pos)), gravcomp='1')
    # ASSUMPTION: tiny inertial segments decouple visual articulation from root balance;
    # why: limb gait must not inject vertical locomotion; drop when: load-bearing articulated walking replaces the free-root controller.
    ET.SubElement(b, 'inertial', pos=f'0 0 {-length/2}', mass='.001', diaginertia='.0001 .0001 .0001')
    ET.SubElement(b, 'joint', name=name+'_joint', axis='0 1 0', damping='10')
    ET.SubElement(b, 'geom', name=name+'_visual', type='capsule', fromto=f'0 0 0 0 0 {-length}',
                  size=str(radius), contype='0', conaffinity='0', rgba=color)
    return b


def build_v2p1_scene_xml(enable_potholes=False):
    root = ET.fromstring(build_v2_scene_xml(enable_potholes=enable_potholes))
    root.set('model', 'streetcraft_v2p1')
    world = root.find('worldbody')
    # ASSUMPTION: parked_occ sits upstream of the yard gate at x=48.5;
    # why: create a genuine sightline blind spot before the dart-out while keeping the gate driveway clear;
    # drop when: matched occlusion logs specify another curb slot.
    world.append(ET.fromstring(_v2_parked_car_xml('parked_occ', 48.5, -4.5, 0., '0.32 0.38 0.44 1')))
    for name, height in HUMAN_HEIGHTS.items():
        b = world.find(f"body[@name='{name}']")
        old_height = {'kid_0': 1.22, 'kid_1': 1.18, 'ped_0': 1.72, 'ped_1': 1.75}.get(name, height)
        ratio = height/old_height
        for g in list(b.findall('geom')):
            gn = g.get('name', '')
            if any(k in gn for k in ('_leg_', '_shoe_')) or (g.get('type') == 'capsule' and 'fromto' in g.attrib and abs(float(g.get('fromto').split()[1])) > .01):
                b.remove(g)
                continue
            for attr in ('pos', 'fromto', 'size'):
                if attr in g.attrib:
                    g.set(attr, ' '.join(str(float(v)*ratio) for v in g.get(attr).split()))
        s = height/1.80
        shirt = '0.96 0.78 0.12 1' if name == 'kid_0' else '0.08 0.68 0.58 1' if name == 'kid_1' else '0.17 0.34 0.58 1'
        for side, sign in (('l', 1), ('r', -1)):
            arm = _segment(b, f'{name}_upper_arm_{side}', (0, sign*.20*s, 1.44*s), .29*s, .045*s, shirt)
            _segment(arm, f'{name}_forearm_{side}', (0, 0, -.29*s), .28*s, .04*s, '0.88 0.72 0.60 1')
            leg = _segment(b, f'{name}_thigh_{side}', (0, sign*.10*s, .90*s), .43*s, .06*s, '0.18 0.30 0.54 1')
            shin = _segment(leg, f'{name}_shin_{side}', (0, 0, -.43*s), .43*s, .05*s, '0.18 0.30 0.54 1')
            ET.SubElement(shin, 'geom', type='box', pos=f'{.05*s} 0 {-.43*s}', size=f'{.10*s} {.06*s} {.04*s}', contype='0', conaffinity='0', rgba='0.15 0.15 0.16 1')
    for name in CYCLISTS:
        b = world.find(f"body[@name='{name}']")
        # HARD LIMIT: bicycles carry their weight on real tires and fallen hull contacts;
        # why: passive disabled rigs must fall without phantom support; drop when: requirement changes.
        for child in b.iter('body'):
            child.set('gravcomp', '0')
        b.find(f"geom[@name='{name}_hull']").set('conaffinity', str(int(b.find(f"geom[@name='{name}_hull']").get('conaffinity')) | BIT_ROAD))
        for index, joint in enumerate(('wf', 'wr')):
            wb = next(w for w in b.findall('body') if w.find(f"joint[@name='{name}_{joint}']") is not None)
            tire = wb.find('geom')
            tire.set('name', f'{name}_tire{index}')
            tire.set('contype', str(BIT_TIRE))
            tire.set('conaffinity', str(BIT_ROAD | BIT_STATIC))
            tire.set('friction', '0.95 0.003 0.0005')
    # ASSUMPTION: rolling resistance arrests the small cue ball on asphalt;
    # why: a thrown playground prop should not coast across both sidewalks; drop when: measured ball roll-down calibration replaces this value.
    ball = world.find(".//geom[@name='football_hull']")
    ball.set('friction', '0.8 0.1 0.08')
    ball.set('condim', '6')
    road = world.find("geom[@name='road_ground']")
    # Include cyclist hull support after a fall; normal riding support remains tires.
    from streetcraft.scene_builder import BIT_CYCLIST
    road.set('conaffinity', str(int(road.get('conaffinity')) | BIT_CYCLIST))
    return ET.tostring(root, encoding='unicode')
