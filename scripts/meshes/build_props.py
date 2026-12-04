"""Deterministic, flat-shaded corridor props; no optional geometry dependencies."""
from pathlib import Path
import json
import math
import numpy as np
import mujoco

OUT = Path(__file__).resolve().parents[2] / 'assets/cinema_meshes/props'
PARTS = {}
CURRENT = None

def asset(name):
    global CURRENT
    CURRENT = []
    PARTS[name] = CURRENT

def tri(a, b, c, center):
    a, b, c = map(lambda v: np.asarray(v, dtype=float), (a, b, c))
    n = np.cross(b-a, c-a)
    if np.linalg.norm(n) < 1e-12:
        return
    if np.dot((a+b+c)/3-np.asarray(center), n) < 0:
        b, c = c, b
    assert np.dot((a+b+c)/3-np.asarray(center), np.cross(b-a,c-a)) >= -1e-12
    CURRENT.append((a,b,c))

def solid(vertices, faces):
    v = np.array(vertices, float)
    center = v.mean(axis=0)
    for face in faces:
        for j in range(1,len(face)-1):
            tri(v[face[0]], v[face[j]], v[face[j+1]], center)

def box(lo, hi):
    x,y,z = lo; X,Y,Z = hi
    solid([(x,y,z),(X,y,z),(X,Y,z),(x,Y,z),(x,y,Z),(X,y,Z),(X,Y,Z),(x,Y,Z)],
          [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])

def rings(rows, n=8, phase=0):
    # Each ring is (center_x, center_y, z, radius_x, radius_y).
    verts = [(x+rx*math.cos(phase+2*math.pi*i/n),y+ry*math.sin(phase+2*math.pi*i/n),z)
             for x,y,z,rx,ry in rows for i in range(n)]
    faces = [tuple(range(n-1,-1,-1)),tuple((len(rows)-1)*n+i for i in range(n))]
    for k in range(len(rows)-1):
        for i in range(n):
            j=(i+1)%n
            faces.append((k*n+i,k*n+j,(k+1)*n+j,(k+1)*n+i))
    solid(verts,faces)

def beam(a,b,r,n=6):
    a,b=np.array(a,float),np.array(b,float)
    axis=(b-a)/np.linalg.norm(b-a)
    u=np.cross(axis,[0,0,1] if abs(axis[2])<.9 else [0,1,0]); u/=np.linalg.norm(u)
    v=np.cross(axis,u)
    verts=[p+r*(u*math.cos(2*math.pi*i/n)+v*math.sin(2*math.pi*i/n)) for p in (a,b) for i in range(n)]
    solid(verts,[tuple(range(n)),tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)])

def ellipsoid(center, radii, n=12, bands=6):
    # Ring poles have zero radius; degenerate triangles are excluded on export.
    cx,cy,cz=center; rx,ry,rz=radii
    rings([(cx,cy,cz+rz*math.cos(math.pi*j/bands),rx*math.sin(math.pi*j/bands),ry*math.sin(math.pi*j/bands)) for j in range(bands+1)],n)

def ico(center, scale):
    p=(1+math.sqrt(5))/2
    v=np.array([(-1,p,0),(1,p,0),(-1,-p,0),(1,-p,0),(0,-1,p),(0,1,p),(0,-1,-p),(0,1,-p),(p,0,-1),(p,0,1),(-p,0,-1),(-p,0,1)],float)/p
    faces=[(0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),(1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),(3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),(4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1)]
    solid(v*np.array(scale)+np.array(center), faces)

asset('cone_orange')
box((-.15,-.15,0),(.15,.15,.04))
rings([(0,0,.04,.125,.125),(0,0,.45,.027,.027),(0,0,.48,.022,.022)])
asset('cone_stripe')
radius=lambda z:.125+(z-.04)/.41*(.027-.125)
rings([(0,0,z,radius(z)+.002,radius(z)+.002) for z in (.22,.33)])

asset('barricade_orange')
for y in (-.66,.66):
    for s in (-1,1):
        # Bounded prism legs splay in depth and meet beneath the plank.
        solid([(s*.14,y-.055,0),(s*.075,y-.055,0),(s*.075,y+.055,0),(s*.14,y+.055,0),
               (s*.055,y-.055,.70),(0,y-.055,.70),(0,y+.055,.70),(s*.055,y+.055,.70)],
              [(0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)])
box((-.06,-.8,.57),(.06,.8,.84))
box((-.045,-.71,.27),(.045,.71,.34))
asset('barricade_stripe')
for side in (-1,1):
    for y in np.arange(-.69,.65,.30):
        x0,x1=sorted((side*.061,side*.064))
        solid([(x,y+dy,z) for x in (x0,x1) for dy,z in [(0,.60),(.13,.60),(.26,.81),(.13,.81)]],
              [(0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)])
asset('caution_post')
rings([(0,0,0,.15,.15),(0,0,.065,.15,.15),(0,0,.095,.11,.11)])
rings([(0,0,.08,.037,.037),(0,0,.90,.03,.03)])
box((-.045,-.14,.90),(.045,.14,.96))

# Ribbon occupies the requested full envelope. Thin prisms follow a shallow sag.
def ribbon(short=False,ticks=False):
    length=1.64 if short else 5.5
    def point(t,depth,h):
        sag=-.012*(1-(2*t/length)**2)
        return (depth,t,h+sag) if short else (t,depth,h+sag)
    if not ticks:
        steps=20
        for i in range(steps):
            a=-length/2+length*i/steps; b=-length/2+length*(i+1)/steps
            solid([point(t,d,h) for t in (a,b) for d,h in [(-.02,-.033),(.02,-.033),(.02,.045),(-.02,.045)]],
                  [(0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)])
    else:
        for t in np.arange(-length/2+.10,length/2-.15,.27):
            for sign in (-1,1):
                solid([point(t+dt,sign*d,h) for d in (.022,.024) for dt,h in [(0,-.030),(.075,-.030),(.125,.040),(.05,.040)]],
                      [(0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)])
for short in (False,True):
    suffix='short' if short else 'long'
    asset('caution_ribbon_'+suffix); ribbon(short)
    asset('caution_ticks_'+suffix); ribbon(short,True)

asset('wet_concrete_slab')
boundary=[(-2.1,-.40),(-1.70,-.56),(-.80,-.52),(.1,-.56),(1.25,-.49),(2.10,-.40),(2.03,.28),(1.65,.56),(.65,.52),(-.45,.56),(-1.55,.50),(-2.10,.30)]
for i,(x,y) in enumerate(boundary):
    X,Y=boundary[(i+1)%len(boundary)]
    z=.044+.009*(i%3)/2; Z=.044+.009*((i+1)%3)/2
    solid([(0,0,0),(x,y,0),(X,Y,0),(0,0,.06),(x,y,z),(X,Y,Z)],[(0,2,1),(3,4,5),(0,1,4,3),(1,2,5,4),(2,0,3,5)])
asset('concrete_puddle')
# Annular organic rim leaves the central depression visible around the kid.
n=16
for i in range(n):
    a,b=2*math.pi*i/n,2*math.pi*(i+1)/n
    verts=[]
    for angle in (a,b):
        r=.31+.015*math.cos(3*angle)
        verts.extend([(radius*math.cos(angle),radius*math.sin(angle),z) for radius,z in [(r,0),(r,.035),(.245,.08),(.18,.028),(.18,0)]])
    solid(verts,[tuple(range(5)),tuple(range(5,10))]+[(j,(j+1)%5,(j+1)%5+5,j+5) for j in range(5)])

asset('jackhammer_bit'); rings([(0,0,0,.012,.028),(0,0,.08,.023,.023),(0,0,.34,.023,.023)],6)
asset('jackhammer_body')
rings([(0,0,.34,.045,.045),(0,0,.42,.072,.072),(0,0,.76,.067,.067),(0,0,.88,.045,.045)],8)
for z in np.linspace(.44,.73,6): rings([(0,0,z,.079,.079),(0,0,z+.018,.079,.079)],8)
asset('jackhammer_handle')
box((-.035,-.24,.90),(.035,.24,.96))
for y in (-.19,.19): box((-.046,y-.05,.88),(.046,y+.05,.98))

asset('clipboard_board')
# X is board thickness; the front face is +X.
solid([(x,y,z) for x in (-.015,.012) for y,z in [(-.12,0),(.12,0),(.14,.02),(.14,.34),(.12,.36),(-.12,.36),(-.14,.34),(-.14,.02)]],
      [tuple(range(8)),tuple(range(8,16))]+[(i,(i+1)%8,(i+1)%8+8,i+8) for i in range(8)])
asset('clipboard_paper')
box((.013,-.115,.025),(.016,.115,.325))
# Upper clip is a separately disconnected island, allowing renderer material grouping.
box((.016,-.045,.316),(.022,.045,.351))
for z in (.08,.13,.18,.23,.28):
    box((.016,-.088,z),(.018,-.073,z+.012))
    box((.016,-.052,z+.003),(.017,.085,z+.007))

asset('tree_trunk')
rings([(0,0,0,.30,.27),(.02,0,.18,.18,.16),(-.06,.02,1.20,.13,.12),(.10,.01,2.05,.10,.09),(.05,.04,2.60,.065,.06)],6)
beam((0,0,1.65),(-.51,.16,2.55),.085)
beam((.06,0,1.9),(.47,-.22,2.55),.075)
asset('tree_canopy')
ico((-.42,.05,2.95),(.93,1.03,.85))
ico((.36,-.12,3.22),(.99,1.02,.95))
ico((-.08,.08,3.78),(.88,.84,.72))
ico((.04,.55,3.18),(.91,.78,.80))

asset('signal_pole')
rings([(0,0,0,.24,.24),(0,0,.30,.24,.24),(0,0,.38,.15,.15)],8)
rings([(0,0,.38,.085,.085),(0,0,5.36,.065,.065),(0,0,5.4,.055,.055)],8)
asset('signal_housing')
box((-.16,-.17,-.47),(.16,.10,.47))
# Front is +Y. Three polygonal pocket rims and upper visor arcs.
for z in (-.30,0,.30):
    for i in range(8):
        a=2*math.pi*i/8; b=2*math.pi*(i+1)/8
        verts=[(r*math.cos(t),y,z+r*math.sin(t)) for y in (.10,.13) for r,t in [(.105,a),(.105,b),(.080,b),(.080,a)]]
        solid(verts,[(0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)])
    for i in range(4):
        a=math.pi*i/4; b=math.pi*(i+1)/4
        solid([(r*math.cos(t),y,z+r*math.sin(t)) for y in (.10,.17) for r,t in [(.12,a),(.12,b),(.105,b),(.105,a)]],
              [(0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)])
box((-.18,-.16,-.45),(-.16,.08,.45)); box((.16,-.16,-.45),(.18,.08,.45))

asset('football'); ellipsoid((0,0,0),(.085,.142,.085),16,8)
asset('football_laces')
for y in np.linspace(-.045,.045,7):
    z=.085*math.sqrt(1-(y/.142)**2)
    beam((-.022,y,z),(.022,y,z),.003,6)
beam((0,-.056,.081),(0,.056,.081),.004,6)

asset('awning')
solid([(-.5,0,1),(.5,0,1),(-.5,-1,.65),(.5,-1,.65),(-.5,0,.94),(.5,0,.94),(-.5,-1,.59),(.5,-1,.59)],
      [(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)])
for i in range(10):
    x=-.5+i*.1
    solid([(X,y,z) for y in (-1,-.97) for X,z in [(x,.65),(x+.1,.65),(x+.1,.52),(x+.075,.49),(x+.025,.49),(x,.52)]],
          [tuple(range(6)),tuple(range(6,12))]+[(j,(j+1)%6,(j+1)%6+6,j+6) for j in range(6)])
asset('window_frame')
for x in (-.55,.55): box((x-.05,-.09,0),(x+.05,.09,1.3))
for z in (.05,1.25): box((-.5,-.09,z-.05),(.5,.09,z+.05))
box((-.025,-.055,.10),(.025,.035,1.20))
box((-.50,-.055,.625),(.50,.035,.675))
asset('doorway')
box((-.8,-.12,0),(.8,.12,.08))
for x in (-.74,.74): box((x-.06,-.10,.08),(x+.06,.12,2.3))
box((-.68,-.10,2.18),(.68,.12,2.3))
for x in (-.34,.34):
    for edge in (-.30,.30): box((x+edge-.025,.025,.08),(x+edge+.025,.09,2.18))
    for z in (.13,1.0,2.13): box((x-.30,.025,z-.04),(x+.30,.09,z+.04))
    box((x-.025,-.025,.92),(x+.025,.02,1.12))
asset('rooftop_ac')
box((-1,-.8,0),(1,.8,.12))
box((-.94,-.74,.12),(.94,.74,.79))
rings([(0,0,.79,.60,.60),(0,0,.88,.58,.58),(0,0,1,.50,.50)],12)
for y in np.linspace(-.60,.60,7): box((-.951,y-.025,.24),(-.941,y+.025,.66))
for i in range(6):
    angle=i*math.pi/3
    beam((0,0,.99),(.45*math.cos(angle),.45*math.sin(angle),.99),.009,4)


# Ground the awning valance; the clipboard is explicitly origin-centered.
for name, offset in [('awning', -.49), ('clipboard_board', -.18), ('clipboard_paper', -.18)]:
    PARTS[name] = [tuple(v + np.array([0,0,offset]) for v in face) for face in PARTS[name]]

# HARD LIMIT: specified asset envelopes in meters; drop when: requirement changes.
ENVELOPES = {
    'cone_orange': ((-.15,-.15,0),(.15,.15,.48)),
    'cone_stripe': ((-.15,-.15,.22),(.15,.15,.33)),
    'barricade_orange': ((-.14,-.8,0),(.14,.8,.84)),
    'caution_post': ((-.15,-.15,0),(.15,.15,.96)),
    'caution_ribbon_long': ((-2.75,-.02,-.045),(2.75,.02,.045)),
    'caution_ribbon_short': ((-.02,-.82,-.045),(.02,.82,.045)),
    'wet_concrete_slab': ((-2.1,-.56,0),(2.1,.56,.06)),
    'jackhammer_bit': ((-.05,-.05,0),(.05,.05,.34)),
    'jackhammer_body': ((-.10,-.10,.34),(.10,.10,.88)),
    'jackhammer_handle': ((-.05,-.24,.88),(.05,.24,.98)),
    'tree_trunk': ((-.7,-.7,0),(.7,.7,2.6)),
    'tree_canopy': ((-1.35,-1.35,2.1),(1.35,1.35,4.5)),
    'signal_pole': ((-.24,-.24,0),(.24,.24,5.4)),
    'signal_housing': ((-.18,-.17,-.47),(.18,.17,.47)),
    'football': ((-.085,-.142,-.085),(.085,.142,.085)),
    'window_frame': ((-.6,-.09,0),(.6,.09,1.3)),
    'doorway': ((-.8,-.12,0),(.8,.12,2.3)),
    'rooftop_ac': ((-1,-.8,0),(1,.8,1)),
}

def write_and_verify():
    OUT.mkdir(parents=True,exist_ok=True)
    expected={}
    for name, triangles in PARTS.items():
        vertices=np.array(triangles).reshape(-1,3)
        expected[name]=[vertices.min(axis=0),vertices.max(axis=0)]
        lines=['# Flat-shaded geometry; meters; unique vertices per triangle.']
        for a,b,c in triangles:
            for v in (a,b,c): lines.append('v '+' '.join(f'{x:.9f}' for x in v))
        for a,b,c in triangles:
            normal=np.cross(b-a,c-a); normal/=np.linalg.norm(normal)
            lines.append('vn '+' '.join(f'{x:.9f}' for x in normal))
        for i in range(len(triangles)):
            lines.append('f '+' '.join(f'{3*i+j+1}//{i+1}' for j in range(3)))
        (OUT/(name+'.obj')).write_text('\n'.join(lines)+'\n')
    report=[]
    for path in sorted(OUT.glob('*.obj')):
        model=mujoco.MjModel.from_xml_string(f'<mujoco><asset><mesh name="prop" file="{path}" inertia="shell"/></asset><worldbody><geom type="mesh" mesh="prop" contype="0" conaffinity="0" mass="0"/></worldbody></mujoco>')
        data=mujoco.MjData(model); mujoco.mj_forward(model,data)
        world=model.mesh_vert @ data.geom_xmat[0].reshape(3,3).T + data.geom_xpos[0]
        bounds=np.array([world.min(axis=0),world.max(axis=0)])
        # ASSUMPTION: 2 micrometers covers float32 mesh storage; drop when: loader precision changes.
        assert np.allclose(bounds,expected[path.stem],atol=2e-6,rtol=0),(path,bounds,expected[path.stem])
        if path.stem in ENVELOPES:
            lo,hi=np.array(ENVELOPES[path.stem])
            assert np.all(bounds[0]>=lo-2e-6) and np.all(bounds[1]<=hi+2e-6),(path,'specified envelope',bounds)
        text=path.read_text().splitlines()
        nv=sum(line.startswith('v ') for line in text)
        nf=sum(line.startswith('f ') for line in text)
        nn=sum(line.startswith('vn ') for line in text)
        assert nv==3*nf and nn==nf
        assert not any(line.startswith(('vt ','mtllib ','usemtl ')) for line in text)
        row={'path':str(path),'triangles':nf,'vertices':nv,'mujoco_aabb':bounds.round(6).tolist(),'verified':True}
        report.append(row)
        print(f'{path.name}: {nf} triangles; AABB {row["mujoco_aabb"]}; PASS')
    (OUT/'verification.json').write_text(json.dumps({'mujoco_version':mujoco.__version__,'assets':report,'errors':0},indent=2)+'\n')
    print(f'PASS: {len(report)} assets compiled and forwarded; split vertices, normals, and world bounds verified; zero errors.')

def render_contact_sheet():
    """Save raw MuJoCo views; colors are preview-only, OBJ remains material-free."""
    import struct
    import zlib
    from xml.sax.saxutils import escape
    groups=[
        ('cone', [('cone_orange','1 .32 .055'),('cone_stripe','.95 .94 .82')]),
        ('barricade',[('barricade_orange','.95 .36 .08'),('barricade_stripe','.96 .95 .84')]),
        ('post',[('caution_post','.98 .63 .10')]),
        ('long_ribbon',[('caution_ribbon_long','1 .72 .11'),('caution_ticks_long','.10 .12 .10')]),
        ('short_ribbon',[('caution_ribbon_short','1 .72 .11'),('caution_ticks_short','.10 .12 .10')]),
        ('slab',[('wet_concrete_slab','.47 .51 .48')]),
        ('puddle',[('concrete_puddle','.45 .49 .46')]),
        ('jackhammer',[('jackhammer_body','.79 .35 .12'),('jackhammer_handle','.18 .21 .20'),('jackhammer_bit','.46 .48 .45')]),
        ('clipboard',[('clipboard_board','.55 .32 .17'),('clipboard_paper','.92 .91 .80')]),
        ('tree',[('tree_trunk','.40 .27 .17'),('tree_canopy','.39 .53 .35')]),
        ('pole',[('signal_pole','.36 .39 .36')]),
        ('signal',[('signal_housing','.16 .20 .17')]),
        ('football',[('football','.48 .22 .10'),('football_laces','.96 .91 .77')]),
        ('awning',[('awning','.65 .34 .23')]),
        ('window',[('window_frame','.73 .64 .45')]),
        ('doorway',[('doorway','.35 .44 .37')]),
        ('HVAC',[('rooftop_ac','.58 .63 .60')]),
    ]
    tile=320; columns=4
    sheet=np.full((math.ceil(len(groups)/columns)*tile,columns*tile,3),225,np.uint8)
    index=[]
    for k,(label,items) in enumerate(groups):
        assets=''.join(f'<mesh name="{name}" file="{escape(str(OUT/(name+".obj")))}" inertia="shell"/>' for name,_ in items)
        geoms=''.join(f'<geom type="mesh" mesh="{name}" rgba="{color} 1" mass="0" contype="0" conaffinity="0"/>' for name,color in items)
        xml=f'<mujoco><visual><global offwidth="320" offheight="320"/><headlight ambient=".4 .4 .4" diffuse=".7 .7 .7" specular="0 0 0"/></visual><asset>{assets}</asset><worldbody><light pos="-3 -4 8"/>{geoms}</worldbody></mujoco>'
        model=mujoco.MjModel.from_xml_string(xml); data=mujoco.MjData(model); mujoco.mj_forward(model,data)
        vertices=np.concatenate([np.array(PARTS[name]).reshape(-1,3) for name,_ in items])
        lo,hi=vertices.min(0),vertices.max(0)
        camera=mujoco.MjvCamera(); camera.lookat[:]=(lo+hi)/2
        camera.distance=float(np.linalg.norm(hi-lo)*1.65); camera.azimuth=220 if label in ('clipboard','signal') else 40; camera.elevation=-22
        with mujoco.Renderer(model,height=tile,width=tile) as renderer:
            renderer.update_scene(data,camera=camera)
            rgb=renderer.render()
        row,col=divmod(k,columns); sheet[row*tile:(row+1)*tile,col*tile:(col+1)*tile]=rgb
        index.append({'row':row+1,'column':col+1,'group':label})
    def chunk(kind,body):
        return struct.pack('>I',len(body))+kind+body+struct.pack('>I',zlib.crc32(kind+body)&0xffffffff)
    height,width=sheet.shape[:2]
    raw=b''.join(b'\x00'+row.tobytes() for row in sheet)
    png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',width,height,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b'')
    (OUT/'contact_sheet.png').write_bytes(png)
    (OUT/'contact_sheet_index.json').write_text(json.dumps(index,indent=2)+'\n')
    print('Saved raw MuJoCo contact_sheet.png (rows indexed in contact_sheet_index.json).')

if __name__=='__main__':
    write_and_verify()
    render_contact_sheet()
