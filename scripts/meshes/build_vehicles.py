"""Deterministic, flat-shaded vehicle assets. Run with .venv/bin/python.

Axes: +X forward, +Y left, +Z up. All dimensions are meters.
Each convex construction piece has its own winding reference center.
"""
from pathlib import Path
import json
import math
import numpy as np
import mujoco

OUT = Path(__file__).resolve().parents[2] / 'assets/cinema_meshes/vehicles'
MESHES = {}


class Mesh:
    def __init__(self, name):
        self.name = name
        self.tris = []
        MESHES[name] = self

    def solid(self, vertices, faces):
        v = np.asarray(vertices, dtype=float)
        center = v.mean(axis=0)
        for face in faces:
            for j in range(1, len(face)-1):
                tri = v[[face[0], face[j], face[j+1]]].copy()
                n = np.cross(tri[1]-tri[0], tri[2]-tri[0])
                assert np.linalg.norm(n) > 1e-12
                if np.dot(tri.mean(axis=0)-center, n) < 0:
                    tri = tri[[0, 2, 1]]
                    n = -n
                assert np.dot(tri.mean(axis=0)-center, n) > 1e-12
                self.tris.append((tri, n / np.linalg.norm(n)))

    def box(self, lo, hi):
        x,y,z = lo
        X,Y,Z = hi
        self.hexa([(x,y,z),(X,y,z),(X,Y,z),(x,Y,z),
                   (x,y,Z),(X,y,Z),(X,Y,Z),(x,Y,Z)])

    def hexa(self, v):
        self.solid(v, [(0,3,2,1),(4,5,6,7),(0,1,5,4),
                       (1,2,6,5),(2,3,7,6),(3,0,4,7)])

    def panel(self, corners, offset):
        a = np.asarray(corners)
        self.hexa(np.concatenate([a, a + np.asarray(offset)]))

    def write(self):
        lines = ['# Flat shaded, meters, +X forward +Y left +Z up; no materials/UVs.']
        for tri, n in self.tris:
            lines.extend('v %.9f %.9f %.9f' % tuple(p) for p in tri)
        lines.extend('vn %.9f %.9f %.9f' % tuple(n) for _, n in self.tris)
        lines.extend(f'f {3*i+1}//{i+1} {3*i+2}//{i+1} {3*i+3}//{i+1}'
                     for i in range(len(self.tris)))
        (OUT / (self.name + '.obj')).write_text('\n'.join(lines)+'\n')


def shell(m, xs, lower, upper, width):
    """Independent convex transverse sections leave full-depth wheel openings."""
    for a,b in zip(xs[:-1], xs[1:]):
        za,zb = lower(a),lower(b)
        ta,tb = upper(a),upper(b)
        wa,wb = width(a),width(b)
        m.hexa([(a,-wa,za),(b,-wb,zb),(b,wb,zb),(a,wa,za),
                (a,-wa,ta),(b,-wb,tb),(b,wb,tb),(a,wa,ta)])


def arch_bottom(x, axle, wheel_z, base):
    d = min(abs(x-a) for a in axle)
    # HARD LIMIT: why: clear 0.35 m tire plus bevel skirt; drop when: requirement changes.
    return max(base, wheel_z + math.sqrt(max(0, .42**2-d*d))) if d < .42 else base


def arch_stations(length, axle):
    return sorted(set([-length,length,0.] + [a+d for a in axle
                  for d in [-.43,-.42,-.36,-.25,-.12,0,.12,.25,.36,.42,.43]]))


def cabin(m, rear, front, roof_rear, roof_front, bottom, top, wide, narrow):
    m.hexa([(rear,-wide,bottom),(front,-wide,bottom),(front,wide,bottom),(rear,wide,bottom),
            (roof_rear,-narrow,top),(roof_front,-narrow,top),
            (roof_front,narrow,top),(roof_rear,narrow,top)])


def car(kind):
    body,glass,trim,head,tail = [Mesh(f'{kind}_{p}') for p in
                               ['body','glass','trim','headlamps','taillamps']]
    length,wide,roof = {'ego':(2.20,.90,.90),'sedan':(2.18,.88,.82),'suv':(2.20,.90,.98)}[kind]
    deck = .34 if kind != 'suv' else .42
    def top(x):
        return deck - .14 * max(0., (abs(x)-1.55)/(length-1.55))
    shell(body, arch_stations(length-.012,[-1.35,1.35]),
          lambda x: arch_bottom(x,[-1.35,1.35],-.15,-.30), top,
          lambda x: wide - .10*max(0.,(abs(x)-1.65)/(length-1.65)))
    rear,front,rr,rf = {'ego':(-1.52,.85,-.86,.16),
                        'sedan':(-1.24,.82,-.80,.14),
                        'suv':(-1.91,.89,-1.72,.38)}[kind]
    cabin(body,rear,front,rr,rf,deck,roof,wide-.12,wide-.24)
    # Glass sits inside the cabin outline, with a tiny outward offset to avoid z fighting.
    def blend(a,b,t): return np.asarray(a)*(1-t)+np.asarray(b)*t
    for side in [-1,1]:
        low0=np.array([rear,side*(wide-.12),deck]); low1=np.array([front,side*(wide-.12),deck])
        high0=np.array([rr,side*(wide-.24),roof]); high1=np.array([rf,side*(wide-.24),roof])
        for u,v in [(.08,.46),(.51,.92)]:
            p=[blend(blend(low0,high0,.14),blend(low1,high1,.14),u),
               blend(blend(low0,high0,.14),blend(low1,high1,.14),v),
               blend(blend(low0,high0,.88),blend(low1,high1,.88),v),
               blend(blend(low0,high0,.88),blend(low1,high1,.88),u)]
            glass.panel(p,[0,side*.006,0])
        # Mirrors and short stems; body envelope exception only for the explicit ego mirrors.
        my = .94 if kind == 'ego' else wide-.05
        body.box((.45,side*my-.05,.23),(.67,side*my+.05,.33))
        trim.box((.49,min(side*(wide-.12),side*my),.245),(.55,max(side*(wide-.12),side*my),.27))
        trim.box((-.84,side*(wide-.025)-.015,-.25),(.84,side*(wide-.025)+.015,-.18))
        for axle in [-1.35,1.35]:
            # Faceted fender lip follows the opening; no solid slab covers the rim.
            for a,b in zip(np.linspace(.10,math.pi-.10,9)[:-1], np.linspace(.10,math.pi-.10,9)[1:]):
                pts=[]
                for y in [side*(wide-.045),side*wide]:
                    pts.extend([(axle+r*math.cos(t),y,-.15+r*math.sin(t)) for r,t in
                                [(.425,a),(.425,b),(.465,b),(.465,a)]])
                body.hexa(pts)
    for x0,x1,direction in [(front,rf,1),(rear,rr,-1)]:
        p=[]
        for t,s in [(.13,-1),(.13,1),(.88,1),(.88,-1)]:
            p.append([x0*(1-t)+x1*t,s*((wide-.12)*(1-t)+(wide-.24)*t-.065),deck*(1-t)+roof*t])
        glass.panel(p,[direction*.006,0,.002])
    trim.box((length-.08,-.70,-.19),(length,.70,-.09))
    trim.box((-length,-.70,-.19),(-length+.08,.70,-.09))
    trim.box((length-.02,-.38,-.025),(length,.38,.115))
    for s in [-1,1]:
        y0,y1=sorted([s*.47,s*.76])
        head.hexa([(length-.055,y0,.08),(length,y0,.08),(length,y1,.11),(length-.055,y1,.11),
                   (length-.055,y0,.19),(length,y0,.19),(length,y1,.21),(length-.055,y1,.21)])
        if kind=='suv':
            tail.box((-length,y0,.02),(-length+.025,y1,.27))
        else:
            tail.box((-length,y0,.10),(-length+.025,y1,.18))
    if kind in ['ego','suv']:
        for s in [-1,1]:
            trim.box((rr+.12,s*.48-.025,roof-.018),(rf-.05,s*.48+.025,roof))
    if kind=='ego':
        body.box((-1.54,-.68,.44),(-1.36,.68,.49))


def wheel(prefix):
    tire,rim=Mesh(prefix+'_tire'),Mesh(prefix+'_rim')
    # Separate convex annular wedges retain correct inward-facing hole normals.
    profile=[(-.11,.21),(-.11,.29),(-.075,.35),(.075,.35),(.11,.29),(.11,.21)]
    for i in range(16):
        a,b = i*math.tau/16,(i+1)*math.tau/16
        verts=[(r*math.cos(t),y,r*math.sin(t)) for t in [a,b] for y,r in profile]
        tire.solid(verts,[tuple(range(5,-1,-1)),tuple(range(6,12))]+
                   [(j,(j+1)%6,(j+1)%6+6,j+6) for j in range(6)])
        for s in [-1,1]:
            v=[(r*math.cos(t),s*y,r*math.sin(t)) for y in [.085,.115]
               for r,t in [(.183,a),(.183,b),(.215,b),(.215,a)]]
            rim.hexa(v)
    for i in range(5):
        a=i*math.tau/5
        for s in [-1,1]:
            pts=[]
            for y in [.025,.109]:
                for x,z in [(.035,-.040),(.198,-.024),(.198,.024),(.035,.040)]:
                    pts.append((x*math.cos(a)-z*math.sin(a),s*y,x*math.sin(a)+z*math.cos(a)))
            rim.hexa(pts)
    # Faceted hub closes the central spokes and makes the dish legible from either side.
    verts=[(.064*math.cos(i*math.tau/10),y,.064*math.sin(i*math.tau/10))
           for y in [-.115,.115] for i in range(10)]
    rim.solid(verts,[tuple(range(9,-1,-1)),tuple(range(10,20))]+
              [(i,(i+1)%10,(i+1)%10+10,i+10) for i in range(10)])


def van():
    body,stripe,glass,trim,head,hazard,brake=[Mesh('van_'+p) for p in
                    ['body','stripe','glass','trim','headlamps','hazards','brakelamps']]
    shell(body,arch_stations(2.56,[-1.62,1.62]),
          lambda x:arch_bottom(x,[-1.62,1.62],.35,.22),
          lambda x: 1.10 if x>1.48 else 1.14,
          lambda x:.94-.05*max(0,(abs(x)-2.3)/.26))
    # Chamfered cargo box and tall sloping cab form one continuous silhouette.
    cabin(body,-2.56,1.48,-2.48,1.35,1.14,2.55,.94,.87)
    cabin(body,1.25,2.32,1.25,1.75,1.10,2.46,.90,.82)
    body.box((1.61,-.99,1.48),(1.88,-.90,1.66))
    body.box((1.61,.90,1.48),(1.88,.99,1.66))
    glass.panel([(2.25,-.73,1.27),(2.25,.73,1.27),(1.81,.73,2.30),(1.81,-.73,2.30)],[.009,0,.004])
    for s in [-1,1]:
        glass.panel([(1.39,s*.901,1.28),(2.14,s*.901,1.28),(1.72,s*.831,2.29),(1.39,s*.831,2.29)], [0,s*.006,0])
        stripe.box((-2.44,s*.944-.003,1.22),(1.26,s*.944+.003,1.40))
        for axle in [-1.62,1.62]:
            for a,b in zip(np.linspace(.06,math.pi-.06,9)[:-1],np.linspace(.06,math.pi-.06,9)[1:]):
                trim.hexa([(axle+r*math.cos(t),y,.35+r*math.sin(t))
                    for y in [s*.94,s*.98] for r,t in [(.425,a),(.425,b),(.48,b),(.48,a)]])
    stripe.box((-.35,-.26,2.55),(.15,.26,2.58))
    trim.box((2.49,-.93,.28),(2.60,.93,.52))
    trim.box((-2.60,-.93,.28),(-2.49,.93,.52))
    trim.box((2.555,-.40,.62),(2.58,.40,.92))
    for z in np.linspace(1.05,2.35,8):
        trim.box((-2.575,-.73,z),(-2.561,.73,z+.018))
    trim.box((-2.59,-.19,.96),(-2.565,.19,1.00))
    for s in [-1,1]:
        head.box((2.556,s*.65-.15,.71),(2.585,s*.65+.15,.91))
        brake.box((-2.59,s*.60-.10,.54),(-2.565,s*.60+.10,.70))
        for x in [-2.57,2.57]:
            hazard.box((x-.018,s*.80-.07,.84),(x+.018,s*.80+.07,.92))


def verify():
    records=[]
    for path in sorted(OUT.glob('*.obj')):
        xml=f'<mujoco><asset><mesh name="asset" file="{path}" inertia="shell"/></asset><worldbody><geom type="mesh" mesh="asset" contype="0" conaffinity="0" mass="0"/></worldbody></mujoco>'
        model=mujoco.MjModel.from_xml_string(xml)
        data=mujoco.MjData(model)
        mujoco.mj_forward(model,data)
        world=model.mesh_vert @ data.geom_xmat[0].reshape(3,3).T+data.geom_xpos[0]
        lo,hi=world.min(axis=0),world.max(axis=0)
        text=path.read_text().splitlines()
        vertices=np.array([[float(x) for x in line.split()[1:]] for line in text if line.startswith('v ')])
        nf=sum(line.startswith('f ') for line in text)
        nn=sum(line.startswith('vn ') for line in text)
        assert len(vertices)==3*nf and nn==nf
        assert not any(line.startswith(('vt ','mtllib ','usemtl ')) for line in text)
        assert np.allclose(lo,vertices.min(axis=0),atol=2e-6)
        assert np.allclose(hi,vertices.max(axis=0),atol=2e-6)
        name=path.stem
        if name.endswith(('_tire','_rim')):
            radius=.35 if name.endswith('_tire') else .215
            width=.11 if name.endswith('_tire') else .115
            boundlo=np.array([-radius,-width,-radius]); boundhi=-boundlo
            assert np.allclose(lo,boundlo,atol=2e-6) and np.allclose(hi,boundhi,atol=2e-6)
        elif name.startswith('van_'):
            boundlo=np.array([-2.60,-1.,0.]); boundhi=np.array([2.60,1.,2.58])
        else:
            kind=name.split('_')[0]
            length,width,height={'ego':(2.20,.90,.90),'sedan':(2.18,.88,.82),'suv':(2.20,.90,.98)}[kind]
            # HARD LIMIT: why: requested mirrors at y=+/-0.94 require overhang;
            # drop when: requirement changes. Other mirrors stay inside the body width.
            width=.99 if kind=='ego' else width
            boundlo=np.array([-length,-width,-.30]); boundhi=np.array([length,width,height])
        assert np.all(lo>=boundlo-2e-6) and np.all(hi<=boundhi+2e-6), (name,lo,hi)
        records.append(dict(path=str(path),triangles=nf,vertices=len(vertices),
                            aabb_min=lo.tolist(),aabb_max=hi.tolist(),verified=True))
        print(f'{name}: {nf} triangles; AABB {np.round(lo,6).tolist()} -> {np.round(hi,6).tolist()}; PASS')
    (OUT/'verification.json').write_text(json.dumps(dict(mujoco=mujoco.__version__,meshes=records),indent=2)+'\n')
    print(f'PASS: {len(records)} OBJ files compiled; mj_forward, split vertices, normals, world AABBs verified.')


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    for kind in ['ego','sedan','suv']: car(kind)
    van()
    wheel('car')
    wheel('van')
    for mesh in MESHES.values(): mesh.write()
    verify()
