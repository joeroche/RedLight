#!/usr/bin/env python3
"""Build split-facet, meter-scale Cinema characters; validate with MuJoCo.

No materials or texture coordinates are embedded. Replay owns colors and pose.
+X is forward, +Y is left, +Z is up. Every component is a closed convex
faceted solid; composite assets retain those components as separate shells.
"""
from pathlib import Path
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'assets/cinema_meshes/characters'
PARTS = {}
EXPECTED = {}


class Mesh:
    def __init__(self):
        self.triangles = []

    def solid(self, vertices, faces):
        vertices = np.asarray(vertices, dtype=float)
        center = vertices.mean(axis=0)
        for face in faces:
            for i in range(1, len(face) - 1):
                tri = vertices[[face[0], face[i], face[i + 1]]].copy()
                normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
                if np.dot(tri.mean(axis=0) - center, normal) < 0:
                    tri = tri[[0, 2, 1]]
                    normal = -normal
                assert np.linalg.norm(normal) > 1e-12
                assert np.dot(tri.mean(axis=0) - center, normal) > 0
                self.triangles.append(tri)
        return self

    def loft(self, rings):
        # Octagonal bevels make broad planar faces, not rounded capsules.
        profile = [(1, .55), (.55, 1), (-.55, 1), (-1, .55),
                   (-1, -.55), (-.55, -1), (.55, -1), (1, -.55)]
        vertices = [(cx + rx*x, cy + ry*y, z)
                    for z, cx, cy, rx, ry in rings for x, y in profile]
        faces = [list(range(7, -1, -1))]
        for j in range(len(rings)-1):
            for k in range(8):
                a, b = 8*j+k, 8*j+(k+1)%8
                faces.append([a, b, b+8, a+8])
        faces.append(list(range(8*(len(rings)-1), 8*len(rings))))
        return self.solid(vertices, faces)

    def block(self, bounds, bevel=.15):
        lo, hi = np.asarray(bounds[0]), np.asarray(bounds[1])
        c, r = (lo+hi)/2, (hi-lo)/2
        d = (hi[2]-lo[2])*bevel
        return self.loft([(lo[2], c[0], c[1], r[0]*.8, r[1]*.8),
                          (lo[2]+d, c[0], c[1], r[0], r[1]),
                          (hi[2]-d, c[0], c[1], r[0], r[1]),
                          (hi[2], c[0], c[1], r[0]*.8, r[1]*.8)])

    def limb(self, start, end, width, depth=None):
        a, b = np.array(start), np.array(end)
        axis = b-a
        axis /= np.linalg.norm(axis)
        cross = np.array([1., 0., 0.])
        if abs(axis @ cross) > .9:
            cross = np.array([0., 1., 0.])
        u = np.cross(axis, cross)
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        depth = width if depth is None else depth
        vs = [p + width*x*u + depth*y*v for p in (a, b)
              for x, y in [(1,.5),(.5,1),(-.5,1),(-1,.5),
                           (-1,-.5),(-.5,-1),(.5,-1),(1,-.5)]]
        faces = [list(range(8)), list(range(8,16))]
        faces += [[k,(k+1)%8,(k+1)%8+8,k+8] for k in range(8)]
        return self.solid(vs, faces)


def save(name, mesh, z_bounds=None):
    path = OUT / f'{name}.obj'
    ts = np.asarray(mesh.triangles)
    lo, hi = ts.reshape(-1,3).min(0), ts.reshape(-1,3).max(0)
    if z_bounds:
        np.testing.assert_allclose([lo[2],hi[2]], z_bounds, atol=1e-9)
    with path.open('w') as f:
        f.write('# Cinema split-facet character; meters; +X forward +Y left +Z up\n')
        for tri in ts:
            for p in tri:
                f.write('v ' + ' '.join(f'{v:.9f}' for v in p) + '\n')
        for tri in ts:
            n = np.cross(tri[1]-tri[0],tri[2]-tri[0])
            n /= np.linalg.norm(n)
            f.write('vn ' + ' '.join(f'{v:.9f}' for v in n) + '\n')
        for i in range(len(ts)):
            f.write(f'f {3*i+1}//{i+1} {3*i+2}//{i+1} {3*i+3}//{i+1}\n')
    PARTS[name] = mesh
    EXPECTED[name] = (lo,hi)


def head(z0,z1,rx,ry,cx=0):
    h=z1-z0
    m=Mesh().loft([(z0,cx+.01,0,rx*.62,ry*.65),
                   (z0+h*.28,cx,0,rx,ry*.95),
                   (z0+h*.72,cx-.008,0,rx,ry),
                   (z1,cx-.015,0,rx*.68,ry*.72)])
    # A tiny broad nose is the only facial feature: no eyes or uncanny detail.
    m.solid([(cx+rx*.8,-.032,z0+h*.38),(cx+rx*.8,.032,z0+h*.38),
             (cx+rx*.8,0,z0+h*.66),(cx+rx+.035,0,z0+h*.43)],
            [[0,1,2],[0,3,1],[1,3,2],[2,3,0]])
    return m


def hair(z0,z1,rx,ry,cx=0):
    m=Mesh().loft([(z0,cx-.025,0,rx*.85,ry*.94),
                   (z0+(z1-z0)*.64,cx-.012,0,rx,ry),
                   (z1,cx-.035,0,rx*.58,ry*.68)])
    return m


def shoe(x0,x1,y,z):
    m=Mesh().block(((x0,-y,-z),(x1,y,-z*.25)),.2)
    m.loft([(-z*.25,(x0+x1)/2,0,(x1-x0)/2,y),
            (z*.65,(x0+x1)/2-.012,0,(x1-x0)*.43,y*.92),
            (z,x0+(x1-x0)*.37,0,(x1-x0)*.29,y*.75)])
    return m


def torso(z0,z1,rx,ry):
    h=z1-z0
    m=Mesh().loft([(z0,0,0,rx*.86,ry*.79),
                   (z0+h*.33,.008,0,rx,ry*.94),
                   (z0+h*.85,-.008,0,rx*.9,ry),
                   (z1,0,0,rx*.65,ry*.65)])
    m.block(((-rx*.9,-ry*.80,z0), (rx*.9,ry*.80,z0+.045)))
    m.block(((-.065,-.085,z1-.04),(.075,.085,z1)))
    return m


def vest(z0,z1,rx,ry):
    # Independent outer shell has 12 mm clearance from the shirt front/back.
    m=Mesh()
    for side in (-1,1):
        m.block(((rx+.012, side*.11-.045,z0),
                 (rx+.032,side*.11+.045,z1)))
    m.block(((-rx-.032,-ry*.85,z0),(-rx-.012,ry*.85,z1)))
    for s in (-1,1):
        m.block(((-rx-.012,s*ry-.018,z0+.04),(rx+.012,s*ry+.018,z1-.035)))
    return m


def build():
    OUT.mkdir(parents=True,exist_ok=True)
    for prefix,rx,ry in [('dad',.155,.21),('ped',.13,.18)]:
        save(prefix+'_torso',torso(.82,1.42,rx,ry),(.82,1.42))
        save(prefix+'_head',head(1.46,1.70,.105,.10),(1.46,1.70))
        save(prefix+'_hair',hair(1.54,1.74,.111,.105),(1.54,1.74))
        a=Mesh()
        for s in (-1,1):
            a.limb((-.005,s*(ry-.015),1.35),(-.045,s*(ry+.075),1.15),.05)
            a.limb((-.045,s*(ry+.075),1.15),(.14,s*(ry+.045),1.065),.042)
            a.block(((.105,s*(ry+.045)-.046,1.00),(.20,s*(ry+.045)+.046,1.10)))
        # Exact top shoulder silhouette ends at 1.40 m.
        a.block(((-.06,-ry-.045,1.30),(.05,ry+.045,1.40)))
        save(prefix+'_arms',a,(1.00,1.40))
        save(prefix+'_leg',Mesh().loft([(-.39,0,0,.053,.056),(-.29,.004,0,.059,.062),
             (.05,.008,0,.068,.071),(.39,0,0,.077,.079)]),(-.39,.39))
        save(prefix+'_shoe',shoe(-.07,.11,.055,.04),(-.04,.04))
    save('ped_vest',vest(.86,1.39,.13,.18),(.86,1.39))
    k=torso(.58,.98,.105,.145)
    k.block(((-.22,-.115,.64),(-.09,.115,.94)))
    # Raised backpack pocket makes the rear silhouette legible.
    k.block(((-.22,-.085,.69),(-.195,.085,.83)))
    save('kid_torso_pack',k,(.58,.98))
    a=Mesh()
    for s in (-1,1):
        a.limb((0,s*.13,.92),(.015,s*.23,.77),.035)
        a.limb((.015,s*.23,.77),(.10,s*.27,.945),.03)
        a.block(((.065,s*.27-.035,.92),(.14,s*.27+.035,1.00)))
        a.block(((-.02,s*.23-.035,.72),(.05,s*.23+.035,.80)))
    save('kid_arms',a,(.72,1.00))
    save('kid_head',head(.99,1.19,.098,.10),(.99,1.19))
    cap=hair(1.11,1.24,.112,.115)
    # Closed angled bill: front extends clearly beyond the face.
    cap.solid([(.055,-.105,1.145),(.055,.105,1.145),(.23,.085,1.11),(.23,-.085,1.11),
               (.055,-.105,1.163),(.055,.105,1.163),(.23,.085,1.128),(.23,-.085,1.128)],
              [[0,1,2,3],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])
    save('kid_cap',cap,(1.11,1.24))
    kh=hair(1.075,1.22,.109,.108)
    kh.block(((-.075,.055,1.13),(.02,.125,1.21)))
    save('kid_hair',kh,(1.075,1.22))
    save('kid_leg',Mesh().loft([(-.27,0,0,.043,.045),(-.05,.005,0,.049,.05),
                              (.27,0,0,.063,.064)]),(-.27,.27))
    save('kid_shoe',shoe(-.055,.085,.046,.03),(-.03,.03))
    for who,top in [('worker',.85),('manager',.88)]:
        legs=Mesh()
        for s in (-1,1):
            legs.loft([(.09,0,s*.12,.071,.074),(.40,-.01,s*.12,.073,.075),
                       (top,0,s*.105,.088,.083)])
            legs.block(((-.09,s*.12-.08,0),(.17,s*.12+.08,.14)))
        save(who+'_legs',legs,(0,top))
        t=torso(top-.03,1.43,.145,.205)
        if who=='worker':
            # Lean the jacket forward while leaving the hands at handle height.
            for tri in t.triangles:
                tri[:,0] += .06*(tri[:,2]-(top-.03))/(1.43-(top-.03))
            for s in (-1,1):
                t.limb((0,s*.185,1.35),(.08,s*.25,1.13),.06)
                t.limb((.08,s*.25,1.13),(.18,s*.16,.98),.05)
                t.block(((.135,s*.16-.05,.915),(.235,s*.16+.05,1.005)))
        else:
            t.limb((0,-.185,1.34),(.02,-.25,1.08),.052)
            t.limb((.02,-.25,1.08),(.28,-.05,1.06),.044)
            t.block(((.235,-.095,1.015),(.325,-.005,1.105)))
            t.limb((0,.185,1.34),(-.02,.26,1.13),.05)
            t.limb((-.02,.26,1.13),(.035,.19,.99),.043)
            t.block(((-.01,.15,.94),(.08,.235,1.04)))
            save('manager_vest',vest(.90,1.40,.145,.205),(.90,1.40))
        save(who+'_torso',t)
        save(who+'_head',head(1.43,1.64,.105,.103,.085 if who=='worker' else .025),(1.43,1.64))
        hat=hair(1.565,1.70,.137,.137,.025)
        hat.block(((-.135,-.155,1.54),(.215,.155,1.575)))
        # Three raised longitudinal ribs make a classic hardhat silhouette.
        for y in [-.065,0,.065]:
            hat.block(((-.065,y-.012,1.675),(.105,y+.012,1.72)))
        if who=='worker':
            for tri in hat.triangles:
                tri[:,0] += .06
        save(who+'_hardhat',hat,(1.54,1.72))
    body=torso(.04,.56,.115,.155)
    body.triangles.extend(head(.57,.80,.109,.11).triangles)
    save('concrete_kid_body',body,(.04,.80))
    save('concrete_kid_hair',hair(.70,.84,.12,.118),(.70,.84))
    for suffix,s in [('l',1),('r',-1)]:
        arm=Mesh().loft([(-.02,0,s*.025,.037,.025),(.04,0,s*.03,.041,.03),
                        (.17,.01,s*.10,.037,.034),(.28,.015,s*.14,.032,.03)])
        arm.block(((-.025,s*.14-.04,.265),(.065,s*.14+.04,.36)))
        save('concrete_kid_arm_'+suffix,arm,(-.02,.36))


def verify():
    receipts=[]
    for path in sorted(OUT.glob('*.obj')):
        name=path.stem
        lines=path.read_text().splitlines()
        verts=np.array([[float(x) for x in l.split()[1:]] for l in lines if l.startswith('v ')])
        normals=np.array([[float(x) for x in l.split()[1:]] for l in lines if l.startswith('vn ')])
        faces=[l.split()[1:] for l in lines if l.startswith('f ')]
        assert len(verts)==3*len(faces)==3*len(normals),path
        assert not any(l.startswith(('vt ','mtllib ','usemtl ')) for l in lines),path
        for i,face in enumerate(faces):
            assert face==[f'{3*i+j+1}//{i+1}' for j in range(3)],path
            tri=verts[3*i:3*i+3]
            n=np.cross(tri[1]-tri[0],tri[2]-tri[0]); n/=np.linalg.norm(n)
            np.testing.assert_allclose(n,normals[i],atol=2e-7)
        xml=ET.Element('mujoco')
        asset=ET.SubElement(xml,'asset')
        ET.SubElement(asset,'mesh',name=name,file=str(path),inertia='shell')
        world=ET.SubElement(xml,'worldbody')
        ET.SubElement(world,'geom',type='mesh',mesh=name,contype='0',conaffinity='0',mass='0')
        model=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
        data=mujoco.MjData(model)
        mujoco.mj_forward(model,data)
        mid=model.geom_dataid[0]
        start=model.mesh_vertadr[mid]; count=model.mesh_vertnum[mid]
        world_vertices=(data.geom_xmat[0].reshape(3,3) @ model.mesh_vert[start:start+count].T).T+data.geom_xpos[0]
        lo,hi=world_vertices.min(0),world_vertices.max(0)
        # HARD LIMIT: why: imported geometry must retain meter-scale local frames;
        # drop when: requirement changes. Float32 mesh storage needs 2 um tolerance.
        np.testing.assert_allclose([lo,hi],EXPECTED[name],atol=2e-6,rtol=0)
        item=dict(file=str(path.relative_to(ROOT)),triangles=len(faces),vertices=len(verts),
                  mujoco_aabb_min=lo.tolist(),mujoco_aabb_max=hi.tolist(),verified=True)
        receipts.append(item)
        print(f'{item["file"]}: {len(faces)} triangles; AABB {np.round(lo,6).tolist()} -> {np.round(hi,6).tolist()}; PASS')
    (OUT/'verification.json').write_text(json.dumps(dict(mujoco_version=mujoco.__version__,
        mesh_count=len(receipts),triangles=sum(r['triangles'] for r in receipts),parts=receipts),indent=2)+'\n')
    print(f'PASS: {len(receipts)} OBJ assets compiled and forwarded; split indices, normals, and world bounds verified.')


def preview():
    """Save a raw MuJoCo contact sheet; assembly offsets are preview-only."""
    import struct
    import zlib
    rows=[]
    for azimuth in (35, 145, 270):
        panels=[]
        for who in ('dad','ped','kid','worker','manager','concrete_kid'):
            xml=ET.Element('mujoco')
            visual=ET.SubElement(xml,'visual')
            ET.SubElement(visual,'global',offwidth='320',offheight='400')
            ET.SubElement(visual,'headlight',ambient='.5 .5 .5',diffuse='.7 .7 .7',specular='0 0 0')
            assets=ET.SubElement(xml,'asset')
            world=ET.SubElement(xml,'worldbody')
            ET.SubElement(world,'light',pos='2 -3 5',dir='-2 3 -5',diffuse='.8 .8 .8')
            ET.SubElement(world,'geom',type='plane',size='5 5 .1',rgba='.86 .88 .82 1')
            for name in PARTS:
                if not name.startswith(who+'_'):
                    continue
                if who=='kid' and name=='kid_hair':
                    continue
                ET.SubElement(assets,'mesh',name=name,file=str(OUT/(name+'.obj')),inertia='shell')
                color='.25 .43 .53 1'
                if 'head' in name or 'concrete_kid_arm' in name:
                    color='.78 .51 .32 1'
                elif 'hair' in name:
                    color='.18 .105 .07 1'
                elif 'shoe' in name or 'legs' in name or name.endswith('_leg'):
                    color='.13 .20 .26 1'
                elif 'hardhat' in name or 'vest' in name:
                    color='.97 .70 .12 1'
                elif name=='kid_cap':
                    color='.92 .28 .13 1'
                elif who in ('dad','kid','concrete_kid'):
                    color='.68 .25 .15 1'
                elif who=='worker':
                    color='.91 .52 .12 1'
                positions=[(0,0,0)]
                if name.endswith('_leg'):
                    z=.31 if who=='kid' else .47
                    y=.078 if who=='kid' else .10
                    positions=[(0,-y,z),(0,y,z)]
                if name.endswith('_shoe'):
                    z=.03 if who=='kid' else .04
                    y=.078 if who=='kid' else .10
                    positions=[(0,-y,z),(0,y,z)]
                if name=='concrete_kid_arm_l': positions=[(0,.14,.50)]
                if name=='concrete_kid_arm_r': positions=[(0,-.14,.50)]
                for xyz in positions:
                    ET.SubElement(world,'geom',type='mesh',mesh=name,
                        pos=' '.join(map(str,xyz)),rgba=color,contype='0',conaffinity='0',mass='0')
            model=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
            data=mujoco.MjData(model)
            mujoco.mj_forward(model,data)
            cam=mujoco.MjvCamera()
            cam.lookat[:]=[0,0,.88]
            cam.distance=3.2
            cam.azimuth=azimuth
            cam.elevation=-12
            with mujoco.Renderer(model,height=400,width=320) as renderer:
                renderer.update_scene(data,camera=cam)
                panels.append(renderer.render().copy())
        rows.append(np.concatenate(panels,axis=1))
    pixels=np.concatenate(rows,axis=0)
    height,width,_=pixels.shape
    def chunk(kind,body):
        return struct.pack('!I',len(body))+kind+body+struct.pack('!I',zlib.crc32(kind+body)&0xffffffff)
    raw=b''.join(b'\x00'+row.tobytes() for row in pixels)
    png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',width,height,8,2,0,0,0))
    png+=chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b'')
    (OUT/'contact_sheet.png').write_bytes(png)
    print('Rendered contact_sheet.png: columns dad, ped, kid, worker, manager, concrete kid; rows azimuth 35, 145, 270.')


if __name__=='__main__':
    build()
    verify()
    preview()
