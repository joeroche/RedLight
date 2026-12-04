"""Deterministic flat-shaded furniture; independent convex pieces, meters, +X forward."""
from pathlib import Path
import json
import numpy as np
import mujoco

OUT = Path(__file__).resolve().parents[2] / 'assets/cinema_meshes/furniture'
ASSETS = {}

class Mesh:
    def __init__(self, name):
        self.name, self.tris = name, []
        ASSETS[name] = self

    def solid(self, vertices, faces):
        v = np.asarray(vertices, dtype=float)
        center = v.mean(axis=0)
        for face in faces:
            for i in range(1, len(face)-1):
                t = v[[face[0], face[i], face[i+1]]].copy()
                n = np.cross(t[1]-t[0], t[2]-t[0])
                assert np.linalg.norm(n) > 1e-10, (self.name, 'degenerate face')
                if np.dot(t.mean(axis=0)-center, n) < 0:
                    t = t[[0, 2, 1]]
                assert np.dot(t.mean(axis=0)-center, np.cross(t[1]-t[0], t[2]-t[0])) > 0
                self.tris.append(t)

    def box(self, lo, hi):
        x,y,z = lo; X,Y,Z = hi
        self.solid([(x,y,z),(X,y,z),(X,Y,z),(x,Y,z),(x,y,Z),(X,y,Z),(X,Y,Z),(x,Y,Z)],
                   [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])

    def rings(self, rings):
        n = len(rings[0]); faces = [tuple(range(n-1,-1,-1)), tuple(range((len(rings)-1)*n,len(rings)*n))]
        for j in range(len(rings)-1):
            for i in range(n):
                k=(i+1)%n
                faces.append((j*n+i,j*n+k,(j+1)*n+k,(j+1)*n+i))
        self.solid(np.concatenate(rings), faces)

    def beam(self, a, b, radius, end_radius=None, sides=6):
        a,b=np.array(a,float),np.array(b,float); d=b-a; d/=np.linalg.norm(d)
        u=np.cross(d,[0,0,1] if abs(d[2])<.9 else [0,1,0]); u/=np.linalg.norm(u)
        w=np.cross(d,u)
        angles=np.arange(sides)*2*np.pi/sides
        circle=np.cos(angles)[:,None]*u+np.sin(angles)[:,None]*w
        self.rings([a+radius*circle,b+(radius if end_radius is None else end_radius)*circle])

    def profile(self, xz, y0, y1):
        # Each profile is convex: winding is checked relative to its own solid center.
        self.rings([np.array([(x,y,z) for x,z in xz]) for y in (y0,y1)])

    def column(self, xy, levels, sides=8):
        a=np.arange(sides)*2*np.pi/sides
        rings=[np.column_stack((xy[0]+r*np.cos(a),xy[1]+r*np.sin(a),np.full(sides,z))) for z,r in levels]
        for bottom,top in zip(rings,rings[1:]):
            self.rings([bottom,top])

    def write(self):
        lines=['# Split triangle vertices; per-face normals; no materials or UVs.']
        for i,t in enumerate(self.tris):
            n=np.cross(t[1]-t[0],t[2]-t[0]); n/=np.linalg.norm(n)
            lines.extend('v '+' '.join(f'{x:.9f}' for x in p) for p in t)
            lines.append('vn '+' '.join(f'{x:.9f}' for x in n))
            lines.append('f '+' '.join(f'{3*i+j+1}//{i+1}' for j in range(3)))
        (OUT/(self.name+'.obj')).write_text('\n'.join(lines)+'\n')


def build():
    frame=Mesh('swing_frame')
    for x in (-1.38,1.38):
        for y in (-.80,.80):
            frame.beam((x,y,.06),(x,0,2.17),.10,.075)
        frame.beam((x,-.54,.76),(x,.54,.76),.045)
    frame.box((-1.50,-.09,2.12),(1.50,.09,2.30))
    # HARD LIMIT: exact grounded feet and footprint; why: scene placement contract; drop when: requirement changes.
    for x in (-1.38,1.38):
        for y in (-.80,.80): frame.box((x-.10,y-.10,0),(x+.10,y+.10,.10))
    seat=Mesh('swing_seat')
    for x in (-.34,.34): seat.beam((x,0,.52),(x,0,2.12),.018,sides=6)
    seat.box((-.36,-.23,.44),(.36,.23,.51))
    for x in (-.36,.30): seat.box((x,-.23,.49),(x+.06,.23,.66))
    seat.box((-.30,.17,.50),(.30,.23,.77))
    body=Mesh('park_slide_body'); chute=Mesh('park_slide_chute')
    for y in (-.39,.39):
        body.beam((-.99,y,.055),(-.48,y,1.35),.055,sides=4)
        body.box((-.63,y-.06,0),(-.51,y+.06,1.45))
        body.beam((-.78,y,.95),(-.48,y,1.40),.04)
    for z in (.20,.43,.66,.89):
        x=-.99+.51*(z/1.295)
        body.box((x-.10,-.39,z),(x+.10,.39,z+.065))
    body.box((-.73,-.45,1.02),(-.30,.45,1.12))
    # Split the chute into convex sections so each solid has outward winding.
    chute.profile([(-.43,1.06),(.73,.03),(.78,.10),(-.38,1.12)],-.35,.35)
    chute.profile([(.73,.03),(1.10,0),(1.10,.06),(.78,.10)],-.35,.35)
    for y in (-.43,.35):
        chute.profile([(-.43,1.06),(.73,.03),(.78,.23),(-.38,1.25)],y,y+.08)
        chute.profile([(.73,.03),(1.10,0),(1.10,.16),(.78,.23)],y,y+.08)
    body.box((-1.10,-.45,0),(-.89,.45,.08))
    fence=Mesh('picket_fence_1m')
    for z in (.22,.69): fence.box((-.50,-.06,z),(.50,.015,z+.10))
    for x in (-.375,-.125,.125,.375):
        fence.profile([(x-.075,0),(x+.075,0),(x+.075,.98),(x+.045,1.04),(x,1.10),(x-.045,1.04),(x-.075,.98)],-.015,.06)
    post=Mesh('gate_post')
    # Octagonal square footprint supplies chamfered corners without round-post styling.
    ring=np.array([[-.08,-.11],[.08,-.11],[.11,-.08],[.11,.08],[.08,.11],[-.08,.11],[-.11,.08],[-.11,-.08]])
    post.rings([np.column_stack((ring,np.full(8,z))) for z in (0,1.23)])
    post.rings([np.column_stack((ring,np.full(8,1.23))),np.column_stack((ring*.04,np.full(8,1.38)))])
    wood=Mesh('park_bench_wood'); iron=Mesh('park_bench_iron')
    for y in (-.225,-.08,.06,.20): wood.box((-.75,y-.055,.39),(.75,y+.055,.45))
    for z in (.55,.69): wood.box((-.75,.215,z),(.75,.28,z+.13))
    for x in (-.60,.60):
        for y in (-.20,.20): iron.beam((x,y,.035),(x,y*.80,.43),.035,sides=6); iron.box((x-.04,y-.04,0),(x+.04,y+.04,.05))
        iron.beam((x,-.25,.365),(x,.25,.365),.035)
        iron.beam((x,.23,.37),(x,.23,.78),.025)
        points=[(x,-.23,.43),(x,-.23,.56),(x,-.16,.61),(x,.13,.61),(x,.22,.55)]
        for a,b in zip(points,points[1:]): iron.beam(a,b,.028)
    hydrant=Mesh('fire_hydrant')
    hydrant.column((0,0),[(0,.16),(.07,.16),(.10,.105),(.51,.105),(.54,.14),(.59,.14),(.67,.105),(.72,.025)])
    for side in (-1,1):
        hydrant.beam((0,side*.07,.38),(0,side*.16,.38),.075,sides=8)
        hydrant.beam((0,side*.15,.38),(0,side*.18,.38),.088,sides=8)
    hydrant.beam((.06,0,.38),(.16,0,.38),.075,sides=8)
    for a in np.arange(8)*np.pi/4:
        hydrant.column((.11*np.cos(a),.11*np.sin(a)),[(.58,.018),(.615,.018)],sides=6)
    trash=Mesh('trash_bin')
    trash.box((-.21,-.21,0),(.21,.21,.07))
    for t in np.linspace(-.19,.19,6):
        for sign in (-1,1):
            trash.box((t-.025,sign*.205-.025,.05),(t+.025,sign*.205+.025,.70))
            trash.box((sign*.205-.025,t-.025,.05),(sign*.205+.025,t+.025,.70))
    trash.box((-.23,-.23,.67),(.23,.23,.73))
    for x in (-.20,.20): trash.box((x-.025,-.20,.70),(x+.025,-.15,.87))
    trash.profile([(-.23,.81),(0,.91),(0,.95),(-.23,.85)],-.23,.23)
    trash.profile([(0,.91),(.23,.81),(.23,.85),(0,.95)],-.23,.23)
    lamp=Mesh('streetlamp_head')
    lamp.rings([np.array([[-.275,-.08,-.04],[.18,-.14,-.08],[.275,-.10,-.08],[.275,.10,-.08],[.18,.14,-.08],[-.275,.08,-.04]]),
                np.array([[-.275,-.08,.04],[.18,-.14,.08],[.275,-.10,.04],[.275,.10,.04],[.18,.14,.08],[-.275,.08,.04]])])
    truck()


def truck():
    body=Mesh('pickup_body'); glass=Mesh('pickup_glass'); trim=Mesh('pickup_trim')
    bed=Mesh('pickup_bedliner'); head=Mesh('pickup_headlamps'); tail=Mesh('pickup_taillamps')
    # Wheel openings are real silhouette gaps. Build convex strips above sampled arch curves.
    edges=sorted(set(round(x,8) for x in [-2.12,2.12,-.86,.10,.72]+[c+d for c in (-1.35,1.35) for d in (-.49,-.40,-.23,0,.23,.40,.49)]))
    def lower(x):
        z=-.30
        for c in (-1.35,1.35):
            d=abs(x-c)
            if d<=.49+1e-9: z=max(z,-.15+np.sqrt(max(0,.49**2-d*d)))
        return z
    for a,b in zip(edges,edges[1:]):
        for y0,y1 in ((-.86,-.75),(.75,.86)):
            body.profile([(a,lower(a)),(b,lower(b)),(b,.42),(a,.42)],y0,y1)
    # Rear bed stays open; the cab occupies x=-.30..+.78 and hood points +X.
    body.box((.78,-.75,.30),(2.12,.75,.43))
    body.box((-.36,-.75,-.22),(.78,.75,.40))
    body.box((-2.12,-.75,-.20),(-2.01,.75,.42))
    body.box((-2.01,-.75,-.20),(-.38,.75,-.12))
    bed.box((-2.005,-.745,-.115),(-.385,.745,-.085))
    for y in (-.747,.715): bed.box((-2.005,y,-.09),(-.385,y+.032,.385))
    bed.box((-2.005,-.715,-.09),(-1.973,.715,.385))
    bed.box((-.417,-.715,-.09),(-.385,.715,.385))
    for y in np.linspace(-.60,.60,9): bed.box((-1.94,y-.012,-.085),(-.45,y+.012,-.071))
    body.box((-.36,-.73,.84),(.43,.73,.92))
    for y in (-.75,.69):
        body.profile([(-.36,.40),(-.28,.40),(-.28,.84),(-.36,.84)],y,y+.06)
        body.profile([(.65,.40),(.77,.40),(.43,.84),(.35,.84)],y,y+.06)
    body.box((-.36,-.69,.40),(-.30,.69,.50))
    body.box((-.36,-.69,.79),(-.30,.69,.84))
    for y in (-.69,.52): body.box((-.36,y,.49),(-.30,y+.17,.79))
    glass.box((-.355,-.52,.50),(-.305,.52,.79))
    for y in (-.751,.731):
        glass.profile([(-.275,.45),(.64,.45),(.345,.83),(-.275,.83)],y,y+.02)
    glass.profile([(.67,.44),(.69,.46),(.405,.835),(.385,.815)],-.68,.68)
    for x in (-2.20,2.08): trim.box((x,-.90,-.25),(x+.12,.90,-.09))
    for side in (-1,1):
        trim.box((.42,min(side*.73,side*.90),.48),(.57,max(side*.73,side*.90),.57))
        trim.box((-.12,min(side*.862,side*.875),.30),(.05,max(side*.862,side*.875),.335))
    trim.box((2.12,-.43,.01),(2.15,.43,.23))
    for y in (-.67,.46): head.box((2.12,y,.07),(2.16,y+.21,.29))
    for y in (-.80,.63): tail.box((-2.135,y,.03),(-2.12,y+.17,.31))


def verify():
    report={}
    # HARD LIMIT: tolerance covers OBJ decimal and MuJoCo float32 vertex storage; why: coordinate verification; drop when: requirement changes.
    tolerance=2e-6
    for path in sorted(OUT.glob('*.obj')):
        mesh=ASSETS[path.stem]
        source=np.concatenate(mesh.tris)
        model=mujoco.MjModel.from_xml_string(f'<mujoco><asset><mesh name="asset" file="{path}" inertia="shell"/></asset><worldbody><geom type="mesh" mesh="asset" contype="0" conaffinity="0" mass="0"/></worldbody></mujoco>')
        data=mujoco.MjData(model); mujoco.mj_forward(model,data)
        world=model.mesh_vert @ data.geom_xmat[0].reshape(3,3).T + data.geom_xpos[0]
        bounds=np.array([world.min(axis=0),world.max(axis=0)])
        expected=np.array([source.min(axis=0),source.max(axis=0)])
        assert np.allclose(bounds,expected,atol=tolerance,rtol=0),(path,bounds,expected)
        text=path.read_text().splitlines()
        assert sum(s.startswith('v ') for s in text)==3*len(mesh.tris)
        assert sum(s.startswith('vn ') for s in text)==len(mesh.tris)
        assert not any(s.startswith(('vt ','mtllib ','usemtl ')) for s in text)
        report[path.name]={'triangles':len(mesh.tris),'vertices':3*len(mesh.tris),'aabb':bounds.round(6).tolist(),'verified':True}
    contracts=[(['swing_frame','swing_seat'],[[-1.5,-.9,0],[1.5,.9,2.3]]),
               (['park_slide_body','park_slide_chute'],[[-1.1,-.45,0],[1.1,.45,1.45]]),
               (['picket_fence_1m'],[[-.5,-.06,0],[.5,.06,1.1]]),
               (['gate_post'],[[-.11,-.11,0],[.11,.11,1.38]]),
               (['park_bench_wood','park_bench_iron'],[[-.75,-.28,0],[.75,.28,.82]]),
               (['trash_bin'],[[-.23,-.23,0],[.23,.23,.95]]),
               (['streetlamp_head'],[[-.275,-.14,-.08],[.275,.14,.08]]),
               ([k for k in ASSETS if k.startswith('pickup_')],[[-2.2,-.9,-.3],[2.2,.9,.92]])]
    for names,expected in contracts:
        boxes=np.array([report[n+'.obj']['aabb'] for n in names]); actual=np.array([boxes[:,0].min(axis=0),boxes[:,1].max(axis=0)])
        assert np.allclose(actual,expected,atol=tolerance,rtol=0),(names,actual,expected)
    (OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    print(f'PASS: {len(report)} OBJ assets compiled; mj_forward, split vertices, outward winding, and AABBs verified.')

def render_contact_sheet():
    """Render raw MuJoCo frames for visual review; no scene or runtime edits."""
    import struct
    import zlib
    groups=[['swing_frame','swing_seat'],['park_slide_body','park_slide_chute'],
            ['picket_fence_1m','gate_post'],['park_bench_wood','park_bench_iron'],
            ['fire_hydrant'],['trash_bin'],['streetlamp_head'],
            [k for k in ASSETS if k.startswith('pickup_')]]
    colors={'swing_frame':'.78 .43 .18 1','swing_seat':'.16 .28 .30 1',
            'park_slide_body':'.85 .59 .23 1','park_slide_chute':'.28 .57 .65 1',
            'park_bench_wood':'.68 .39 .20 1','park_bench_iron':'.12 .19 .18 1',
            'fire_hydrant':'.78 .19 .10 1','pickup_body':'.32 .61 .58 1',
            'pickup_glass':'.12 .23 .28 1','pickup_trim':'.26 .29 .29 1',
            'pickup_bedliner':'.17 .20 .20 1','pickup_headlamps':'.98 .88 .62 1',
            'pickup_taillamps':'.80 .12 .07 1'}
    sheet=np.zeros((600,1200,3),dtype=np.uint8)
    for i,names in enumerate(groups):
        assets=''.join(f'<mesh name="{n}" file="{OUT/(n+".obj")}" inertia="shell"/>' for n in names)
        geoms=''.join(f'<geom type="mesh" mesh="{n}" rgba="{colors.get(n,".47 .39 .27 1")}" contype="0" conaffinity="0" mass="0"/>' for n in names)
        model=mujoco.MjModel.from_xml_string(f'<mujoco><visual><headlight ambient=".45 .45 .45" diffuse=".65 .65 .65"/></visual><asset>{assets}</asset><worldbody><light pos="2 -3 5"/>{geoms}</worldbody></mujoco>')
        data=mujoco.MjData(model); mujoco.mj_forward(model,data)
        v=np.concatenate([np.concatenate(ASSETS[n].tris) for n in names])
        cam=mujoco.MjvCamera(); cam.lookat[:]=(v.min(0)+v.max(0))/2
        cam.distance=float(np.max(np.ptp(v,axis=0))*2.0); cam.azimuth=135 if i==7 else 55; cam.elevation=-22
        with mujoco.Renderer(model,height=300,width=300) as renderer:
            renderer.update_scene(data,camera=cam)
            sheet[(i//4)*300:(i//4+1)*300,(i%4)*300:(i%4+1)*300]=renderer.render()
    def chunk(kind,data):
        return struct.pack('!I',len(data))+kind+data+struct.pack('!I',zlib.crc32(kind+data)&0xffffffff)
    raw=b''.join(b'\0'+row.tobytes() for row in sheet)
    png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',1200,600,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b'')
    (OUT/'contact_sheet.png').write_bytes(png)
    print('Rendered contact_sheet.png: swing, slide, fence/post, bench; hydrant, bin, lamp, pickup (front three-quarter view).')


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    build()
    for asset in ASSETS.values(): asset.write()
    verify()
    render_contact_sheet()
