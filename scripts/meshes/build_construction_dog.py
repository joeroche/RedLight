#!/usr/bin/env python3
"""Build flat-shaded construction assets; validate each through MuJoCo shell meshes.
Coordinates are meters, +X forward, +Y left, +Z up. No external mesh libraries.
"""
from pathlib import Path
import json
import math
import struct
import zlib
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'assets/cinema_meshes/construction_dog'
PACK = {}
COLORS = {
    'dog_body': (0.43, .32, .21, 1), 'dog_head_ears': (.51, .39, .26, 1),
    'dog_collar': (.30, .36, .27, 1), 'dog_tail': (.43, .32, .21, 1),
    'dog_leg': (.40, .30, .20, 1), 'paw_print_decal': (.22, .23, .21, 1),
    'manager_react_arms': (.74, .53, .31, 1),
    'car_door_panel': (.26, .38, .43, 1), 'car_door_glass': (.15, .24, .28, .82),
    'wet_puddle': (.10, .14, .15, .90), 'tire_smoke_puff': (.73, .74, .71, 1),
}
ROLES = {
    'dog_body': 'warm brown short coat', 'dog_head_ears': 'lighter brown face and ears',
    'dog_collar': 'muted olive woven collar', 'dog_tail': 'brown tail coat',
    'dog_leg': 'brown leg and paw coat', 'paw_print_decal': 'dark wet-concrete impression',
    'manager_react_arms': 'rolled warm ochre sleeves and stylized hands',
    'car_door_panel': 'desaturated blue painted door and window frame',
    'car_door_glass': 'smoky blue glass', 'wet_puddle': 'glossy dark wet asphalt',
    'tire_smoke_puff': 'opaque pale gray smoke',
}

class Mesh:
    def __init__(self):
        self.tris = []
    def convex(self, vertices, faces):
        v = np.asarray(vertices, float)
        center = v.mean(axis=0)
        for face in faces:
            for j in range(1, len(face)-1):
                tri = v[[face[0], face[j], face[j+1]]].copy()
                n = np.cross(tri[1]-tri[0], tri[2]-tri[0])
                if np.dot(n, tri.mean(axis=0)-center) < 0:
                    tri = tri[[0, 2, 1]]
                if np.linalg.norm(n) < 1e-12:
                    raise ValueError('Degenerate triangle')
                self.tris.append(tri)
        return self
    def rings(self, rings):
        n = len(rings[0])
        faces = [list(range(n-1, -1, -1))]
        for j in range(len(rings)-1):
            for i in range(n):
                k = (i+1) % n
                faces.append([j*n+i, j*n+k, (j+1)*n+k, (j+1)*n+i])
        faces.append(list(range((len(rings)-1)*n, len(rings)*n)))
        return self.convex(np.concatenate(rings), faces)
    def box(self, center, size, bevel=.12):
        cx, cy, cz = center
        sx, sy, sz = np.asarray(size)/2
        # A clipped rectangular footprint produces grounded bevels without smoothing.
        b = min(sx, sy)*bevel
        xy = [(-sx+b,-sy),(sx-b,-sy),(sx,-sy+b),(sx,sy-b),
              (sx-b,sy),(-sx+b,sy),(-sx,sy-b),(-sx,-sy+b)]
        return self.rings([[(cx+x,cy+y,cz+z) for x,y in xy] for z in [-sz,sz]])
    def limb(self, start, end, r0, r1, sides=6):
        a, b = np.array(start,float), np.array(end,float)
        w = (b-a)/np.linalg.norm(b-a)
        ref = np.array([0.,0.,1.]) if abs(w[2]) < .9 else np.array([0.,1.,0.])
        u = np.cross(w,ref); u /= np.linalg.norm(u)
        v = np.cross(w,u)
        return self.rings([[c+r*(u*math.cos(t)+v*math.sin(t))
                           for t in np.arange(sides)*2*math.pi/sides]
                          for c,r in [(a,r0),(b,r1)]])
    def ellipsoid(self, center, radii, sides=8):
        # Three latitude rings, capped with small flat polygons, keep flat planes legible.
        center, radii = np.asarray(center), np.asarray(radii)
        rings = []
        for z, scale in [(-1,.40),(-.55,.87),(.35,1),(1,.40)]:
            rings.append([center+radii*np.array([scale*math.cos(t),scale*math.sin(t),z])
                          for t in np.arange(sides)*2*math.pi/sides])
        return self.rings(rings)
    def write(self, name):
        path = OUT / (name+'.obj')
        with path.open('w') as f:
            f.write('# meters; +X forward +Y left +Z up; unique triangle vertices\n')
            for tri in self.tris:
                for p in tri:
                    f.write('v '+' '.join(f'{x:.9f}' for x in p)+'\n')
            for tri in self.tris:
                n=np.cross(tri[1]-tri[0],tri[2]-tri[0]); n/=np.linalg.norm(n)
                f.write('vn '+' '.join(f'{x:.9f}' for x in n)+'\n')
            for i in range(len(self.tris)):
                f.write('f '+' '.join(f'{3*i+j+1}//{i+1}' for j in range(3))+'\n')
        PACK[name]=self


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    body=Mesh()
    # Cross sections along X taper the rump, ribs, and deep chest.
    rings=[]
    for x, ry, bottom, top in [(-.30,.065,.24,.37),(-.21,.100,.195,.415),
                              (.08,.11,.18,.44),(.24,.072,.26,.42)]:
        rings.append([(x,y,z) for y,z in [(-ry*.6,bottom), (ry*.6,bottom),
                     (ry,bottom+.05),(ry,top-.045),(ry*.55,top),
                     (-ry*.55,top),(-ry,top-.045),(-ry,bottom+.05)]])
    body.rings(rings).write('dog_body')
    head=Mesh().rings([[(.18,-.055,.36),(.29,-.055,.36),(.29,.055,.36),(.18,.055,.36)],
                       [(.20,-.062,.48),(.29,-.062,.48),(.29,.062,.48),(.20,.062,.48)]])
    head.ellipsoid((.285,0,.478),(.087,.078,.075),8)
    head.rings([[(.32,-.055,.415),(.32,.055,.415),(.32,.055,.485),(.32,-.055,.485)],
                [(.425,-.035,.421),(.425,.035,.421),(.425,.035,.465),(.425,-.035,.465)]])
    head.box((.432,0,.446),(.016,.066,.032),.25)
    head.convex([(.225,.039,.515),(.305,.038,.525),(.278,.086,.60),
                 (.238,.068,.514),(.303,.067,.526)],[[0,1,2],[0,2,3],[1,4,2],[3,2,4],[0,3,4,1]])
    head.convex([(.224,-.042,.515),(.300,-.039,.527),(.284,-.100,.564),
                 (.235,-.068,.512),(.304,-.072,.524)],[[0,1,2],[0,2,3],[1,4,2],[3,2,4],[0,3,4,1]])
    head.write('dog_head_ears')
    # Open-center collar: outer and inner octagonal surfaces, no solid neck plug.
    collar=Mesh(); axis=np.array([.60,0,.80]); u=np.array([0,1.,0]); v=np.cross(axis,u)
    c=np.array([.203,0,.402]); n=10
    for i in range(n):
        a,b=2*math.pi*i/n,2*math.pi*(i+1)/n
        verts=[c+axis*z+r*(u*math.cos(t)+v*math.sin(t))
               for z in [-.014,.014] for r in [.073,.082] for t in [a,b]]
        collar.convex(verts,[[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]])
    collar.write('dog_collar')
    tail=Mesh().rings([[(x,r*math.sin(t),z+r*math.cos(t))
                       for t in np.arange(6)*2*math.pi/6]
                      for x,z,r in [(0,.022,.022),(-.09,.070,.019),(-.18,.130,.010)]])
    tail.write('dog_tail')
    leg=Mesh().limb((0,0,.10),(0,0,-.065),.032,.023)
    leg.box((.016,0,-.08),(.092,.058,.04),.45).write('dog_leg')
    paw=Mesh().ellipsoid((-.018,0,.006),(.028,.034,.006),7)
    for x,y,rx,ry in [(.020,-.031,.015,.013),(.035,-.011,.016,.013),
                      (.035,.015,.016,.013),(.017,.035,.014,.012)]:
        paw.ellipsoid((x,y,.006),(rx,ry,.006),7)
    paw.write('paw_print_decal')
    arms=Mesh()
    # Adult shoulders at 1.43m; bent left elbow brings the grip to the clipboard edge.
    for a,b,r0,r1 in [((0,.21,1.43),(.12,.25,1.16),.075,.060),
                     ((.12,.25,1.16),(.245,.095,1.09),.055,.035),
                     ((0,-.21,1.43),(.10,-.43,1.27),.075,.058),
                     ((.10,-.43,1.27),(.33,-.56,1.06),.050,.031)]:
        arms.limb(a,b,r0,r1)
    arms.ellipsoid((.26,.08,1.08),(.044,.033,.047),6)
    arms.limb((.33,-.56,1.06),(.38,-.59,1.005),.035,.025,6).write('manager_react_arms')
    panel=Mesh().box((-.525,0,.24),(1.05,.09,.48),.28)
    # Hinge is on the forward (+X) edge. Door extends rearwards along -X.
    panel.box((-.52,0,.48),(.99,.065,.035),.20)
    panel.limb((-.055,0,.47),(-.12,0,.82),.023,.020,4)
    panel.limb((-.12,0,.82),(-.94,0,.85),.020,.021,4)
    panel.limb((-.94,0,.85),(-1.015,0,.47),.021,.024,4)
    panel.box((-.86,-.050,.40),(.14,.018,.028),.30).write('car_door_panel')
    glass=Mesh()
    glass.rings([[(-.09,y,.49),(-.142,y,.799),(-.922,y,.829),(-.987,y,.49)] for y in [-.009,.009]])
    glass.write('car_door_glass')
    # Fan caps and perimeter walls form a closed concave shell without internal faces.
    puddle=Mesh(); outline=[]
    for i,r in enumerate([1,.95,.86,1,.92,.77,.94,1,.83,.76,.9,1,.85,.88,.95,.84]):
        t=2*math.pi*i/16
        outline.append((1.2*r*math.cos(t),.65*r*math.sin(t)))
    for i in range(len(outline)):
        a,b=outline[i],outline[(i+1)%len(outline)]
        puddle.convex([(x,y,z) for z in [0,.008] for x,y in [(0,0),a,b]],
                      [[0,2,1],[3,4,5],[1,2,5,4]])
    puddle.write('wet_puddle')
    phi=(1+math.sqrt(5))/2
    vertices=np.array([(-1,phi,0),(1,phi,0),(-1,-phi,0),(1,-phi,0),
                       (0,-1,phi),(0,1,phi),(0,-1,-phi),(0,1,-phi),
                       (phi,0,-1),(phi,0,1),(-phi,0,-1),(-phi,0,1)],float)
    vertices*=.22/np.linalg.norm(vertices[0])
    faces=[]
    for i in range(12):
        for j in range(i+1,12):
            for k in range(j+1,12):
                if max(np.linalg.norm(vertices[a]-vertices[b]) for a,b in [(i,j),(j,k),(k,i)]) < .24:
                    faces.append([i,j,k])
    assert len(faces)==20
    Mesh().convex(vertices,faces).write('tire_smoke_puff')


def asset_xml(names):
    return '<asset>'+''.join(f'<mesh name="{n}" file="{OUT / (n+".obj")}" inertia="shell"/>' for n in names)+''.join(f'<material name="{n}_mat" specular="{.7 if n=="wet_puddle" else .12}" shininess=".8"/>' for n in names)+'</asset>'


def geom(n,pos=(0,0,0)):
    rgba=' '.join(map(str,COLORS[n])); p=' '.join(map(str,pos))
    gloss=f' material="{n}_mat"'
    return f'<geom{gloss} type="mesh"  mesh="{n}" pos="{p}" rgba="{rgba}" contype="0" conaffinity="0" mass="0"/>'


def verify():
    entries=[]
    for path in sorted(OUT.glob('*.obj')):
        n=path.stem
        xml='<mujoco>'+asset_xml([n])+'<worldbody>'+geom(n)+'</worldbody></mujoco>'
        model=mujoco.MjModel.from_xml_string(xml); data=mujoco.MjData(model)
        mujoco.mj_forward(model,data)
        # MuJoCo recenters and rotates mesh storage. Recover original world coordinates.
        start=int(model.mesh_vertadr[0]); count=int(model.mesh_vertnum[0])
        world=model.mesh_vert[start:start+count].astype(float) @ data.geom_xmat[0].reshape(3,3).T+data.geom_xpos[0]
        measured=np.array([world.min(axis=0),world.max(axis=0)])
        source=np.concatenate(PACK[n].tris)
        expected=np.array([source.min(axis=0),source.max(axis=0)])
        # why: compiled mesh vertices use float32; drop when: MuJoCo changes storage precision.
        np.testing.assert_allclose(measured,expected,atol=2e-6,rtol=0)
        # Confirm face-local vertex indexing and the OBJ contract independently from the builder.
        lines=path.read_text().splitlines(); vs=[s for s in lines if s.startswith('v ')]
        ns=[s for s in lines if s.startswith('vn ')]; fs=[s for s in lines if s.startswith('f ')]
        assert len(vs)==len(fs)*3 and len(ns)==len(fs)
        used=[int(t.split('//')[0]) for f in fs for t in f.split()[1:]]
        assert sorted(used)==list(range(1,len(vs)+1))
        assert int(model.mesh_facenum[0])==len(fs)
        entry=dict(path=str(path.relative_to(ROOT)),material_role=ROLES[n],rgba=COLORS[n],
                   triangles=len(fs),vertices=len(vs),mujoco_world_aabb_m=measured.tolist(),
                   source_aabb_m=expected.tolist(),max_aabb_error_m=float(np.max(abs(measured-expected))))
        entries.append(entry)
        print(n,len(fs),json.dumps(measured.round(6).tolist()))
    return entries


def write_png(path,rgb):
    h,w,_=rgb.shape
    def chunk(kind,data):
        return struct.pack('!I',len(data))+kind+data+struct.pack('!I',zlib.crc32(kind+data)&0xffffffff)
    raw=b''.join(b'\0'+row.tobytes() for row in rgb)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',w,h,8,2,0,0,0))+
                     chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))


def render():
    dog=''.join(geom(n) for n in ['dog_body','dog_head_ears','dog_collar'])
    dog+=geom('dog_tail',(-.28,0,.35))
    dog+=''.join(geom('dog_leg',(x,y,.10)) for x in [-.21,.16] for y in [-.073,.073])
    arms=geom('manager_react_arms')
    # Neutral primitive adult and clipboard provide pose context; these are not delivered meshes.
    arms+='<geom type="box" pos="0 0 1.22" size=".105 .17 .22" rgba=".35 .37 .35 1"/>'
    arms+='<geom type="ellipsoid" pos="0 0 1.62" size=".09 .085 .13" rgba=".59 .46 .35 1"/>'
    for y in [-.09,.09]:
        arms+=f'<geom type="capsule" fromto="0 {y} .96 0 {y} .11" size=".065" rgba=".22 .25 .27 1"/>'
    arms+='<geom type="box" pos=".27 .04 1.10" size=".012 .095 .13" rgba=".31 .34 .30 1"/>'
    panels=[('dog',dog,(.04,0,.28),1.35,135,-20),
            ('paw print',geom('paw_print_decal'),(0,0,0),.21,120,-65),
            ('manager pose',arms,(.1,-.06,.88),2.6,180,-15),
            ('door',geom('car_door_panel')+geom('car_door_glass'),(-.52,0,.43),1.75,80,-18),
            ('puddle',geom('wet_puddle'),(0,0,0),3.7,115,-60),
            ('smoke',geom('tire_smoke_puff'),(0,0,0),.85,130,-15)]
    sheet=np.full((800,1440,3),236,np.uint8)
    for i,(name,body,look,distance,azimuth,elevation) in enumerate(panels):
        floor=-.235 if name=='smoke' else -.004
        xml='<mujoco><visual><headlight ambient=".55 .55 .55" diffuse=".65 .65 .65"/><global offwidth="480" offheight="400"/><quality shadowsize="2048"/></visual>'+asset_xml(PACK)
        xml+=f'<worldbody><light pos="1 -2 4" diffuse=".85 .82 .76"/><light pos="-2 2 3" diffuse=".35 .4 .45"/><geom type="plane" pos="0 0 {floor}" size="8 8 .1" rgba=".79 .79 .75 1"/>'+body+'</worldbody></mujoco>'
        m=mujoco.MjModel.from_xml_string(xml); d=mujoco.MjData(m); mujoco.mj_forward(m,d)
        camera=mujoco.MjvCamera(); camera.lookat[:]=look; camera.distance=distance
        camera.azimuth=azimuth; camera.elevation=elevation
        with mujoco.Renderer(m,height=400,width=480) as renderer:
            renderer.update_scene(d,camera=camera)
            img=renderer.render().copy()
        row,col=divmod(i,3); sheet[row*400:(row+1)*400,col*480:(col+1)*480]=img
    write_png(OUT/'contact_sheet.png',sheet)
    return [p[0] for p in panels]


def main():
    build(); entries=verify(); order=render()
    manifest={'units':'meters','axes':'+X forward, +Y left, +Z up',
              'mujoco_version':mujoco.__version__,'validation':'Every OBJ compiled with inertia=shell, mass=0, contype=0, conaffinity=0; mj_forward; transformed mesh vertex AABBs match source within 2e-6 m.',
              'assets':entries,'contact_sheet':{'path':'assets/cinema_meshes/construction_dog/contact_sheet.png','width':1440,'height':800,'panels_row_major':order,'context':'Manager torso, head, legs and clipboard are render-only primitives. Dog leg instances at x=-0.21/0.16, y=+-0.073, z=0.10; tail root at (-0.28,0,0.35).'},
              'pivots':{'dog_tail':'root-local near origin; attach at (-0.28,0,0.35)',
                        'dog_leg':'local z=-0.10..0.10; ground when placed at z=0.10',
                        'car_door_panel':'origin on front lower hinge edge; extends -X; rotate around Z',
                        'car_door_glass':'shares door panel origin'},
              'notes':['Collar is a polygonal open-center ring.', 'Puddle uses triangle-fan caps and external walls for a closed concave perimeter.', 'Single material per OBJ; no MTL, UVs, or shared face vertices.']}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Wrote manifest.json and contact_sheet.png')

if __name__=='__main__':
    main()
