"""Build flat-shaded street furniture; verify compiled world bounds and render a sheet."""
from pathlib import Path
import json, math, struct, zlib
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'assets/cinema_meshes/street_dressing'
PARTS = {}

class Mesh:
    def __init__(self, name, rgba, role):
        self.name, self.rgba, self.role = name, rgba, role
        self.tris = []
        PARTS[name] = self
    def poly(self, vertices, faces):
        v = np.asarray(vertices, dtype=float)
        center = v.mean(axis=0)
        for face in faces:
            for i in range(1, len(face)-1):
                t = v[[face[0], face[i], face[i+1]]].copy()
                n = np.cross(t[1]-t[0], t[2]-t[0])
                if np.dot(t.mean(axis=0)-center, n) < 0:
                    t = t[[0,2,1]]
                if np.linalg.norm(n) > 1e-12:
                    assert np.dot(t.mean(axis=0)-center, np.cross(t[1]-t[0],t[2]-t[0])) > 0
                    self.tris.append(t)
    def box(self, c, size):
        c, s = np.array(c), np.array(size)/2
        v = [c+s*np.array(a) for a in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
        self.poly(v, [(0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
    def rod(self, a, b, r, n=8, r2=None):
        a,b = np.array(a,float),np.array(b,float)
        d=b-a; d/=np.linalg.norm(d)
        u=np.cross(d, [0,0,1] if abs(d[2])<.9 else [0,1,0]); u/=np.linalg.norm(u)
        w=np.cross(d,u)
        v=[p+rr*(math.cos(i*2*math.pi/n)*u+math.sin(i*2*math.pi/n)*w) for p,rr in [(a,r),(b,r if r2 is None else r2)] for i in range(n)]
        faces=[tuple(range(n)),tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
        self.poly(v,faces)
    def path(self, points, r, n=8):
        for a,b in zip(points,points[1:]): self.rod(a,b,r,n)
    def write(self):
        lines=['# Grounded SI units. Unique triangle vertices and flat normals.']
        for i,t in enumerate(self.tris):
            n=np.cross(t[1]-t[0],t[2]-t[0]); n/=np.linalg.norm(n)
            lines += ['v '+' '.join(f'{x:.9f}' for x in p) for p in t]
            lines += ['vn '+' '.join(f'{x:.9f}' for x in n), 'f '+' '.join(f'{i*3+j+1}//{i+1}' for j in range(3))]
        (OUT/(self.name+'.obj')).write_text('\n'.join(lines)+'\n')

steel=(.47,.55,.56,1); dark=(.105,.15,.16,1); wood=(.65,.34,.15,1)
f=Mesh('chainlink_frame',steel,'galvanized posts and rails')
for x in [-.465,.465]: f.rod((x,0,0),(x,0,1.15),.035)
for z,r in [(.13,.012),(1.105,.025)]: f.rod((-.465,0,z),(.465,0,z),r)
m=Mesh('chainlink_mesh',(.63,.68,.66,1),'galvanized diamond lattice')
# Clip both diagonal families to the clear frame opening.
for slope in [-1,1]:
    for intercept in np.arange(-1.4,1.65,.16):
        points=[]
        for x in [-.445,.445]:
            z=slope*x+intercept
            if .14 <= z <=1.08: points.append((x,0,z))
        for z in [.14,1.08]:
            x=(z-intercept)/slope
            if -.445 < x < .445: points.append((x,0,z))
        if len(points)==2: m.rod(*points,.006,4)

f=Mesh('dressing_slide_frame',(.72,.39,.18,1),'warm timber tower and safety rails')
for x in [-.85,-.38]:
    for y in [-.38,.38]: f.box((x,y,.76),(.075,.075,1.52))
f.box((-.615,0,1.04),(.58,.8,.1))
for z in [.18,.39,.60,.81]: f.box((-.9,0,z),(.14,.68,.065))
for y in [-.4,.4]:
    f.box((-.62,y,1.51),(.64,.06,.08))
    f.rod((-.34,y,1.50),(.35,y,.84),.025)
f.box((-.88,0,1.51),(.065,.8,.08))
c=Mesh('dressing_slide_chute',(.23,.57,.62,1),'matte teal chute and raised side walls')
profile=[(-.35,1.09),(-.15,1.04),(.12,.84),(.45,.48),(.73,.24),(.98,.17),(1.15,.17)]
for (x,z),(xx,zz) in zip(profile,profile[1:]):
    c.poly([(x,-.32,z),(x,.32,z),(xx,.32,zz),(xx,-.32,zz),(x,-.32,z-.045),(x,.32,z-.045),(xx,.32,zz-.045),(xx,-.32,zz-.045)],[(0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
    for y in [-.345,.345]:
        c.poly([(a,b,d) for a,d in [(x,z-.03),(xx,zz-.03),(xx,zz+.13),(x,z+.13)] for b in [y-.025,y+.025]],[(0,2,4,6),(1,3,5,7),(0,1,3,2),(2,3,5,4),(4,5,7,6),(6,7,1,0)])

f=Mesh('dressing_swing_frame',(.78,.39,.19,1),'painted ochre A frame')
for x in [-1.38,1.38]:
    for y in [-.83,.83]:
        f.rod((x,y,.04),(x,0,2.22),.055)
        f.box((x,y,.025),(.18,.14,.05))
    f.rod((x,-.51,.9),(x,.51,.9),.035)
f.rod((-1.5,0,2.24),(1.5,0,2.24),.06)
s=Mesh('dressing_swing_seats',dark,'dark chain hangers and curved rubber seats')
for x in [-.65,.65]:
    for dx in [-.24,.24]: s.rod((x+dx,0,2.19),(x+dx,0,.53),.012,6)
    for dx in [-.2,-.1,0,.1,.2]: s.box((x+dx,0,.46+.06*(dx/.2)**2),(.105,.34,.045))

p=Mesh('dressing_lamp_pole',(.25,.31,.31,1),'flanged tapered pole and swept mast')
p.rod((0,0,0),(0,0,.09),.19,n=8)
p.rod((0,0,.09),(0,0,.38),.105,r2=.075)
p.rod((0,0,.38),(0,0,5.12),.075,r2=.042)
p.path([(0,0,5.08),(0,.05,5.32),(0,.19,5.49),(0,.40,5.57),(0,.68,5.59),(0,.95,5.59)],.04)
for x in [-.105,.105]:
    for y in [-.105,.105]: p.rod((x,y,.09),(x,y,.12),.018,n=6)
h=Mesh('dressing_lamp_head',dark,'cobra shroud with recessed underside')
h.poly([(-.18,.68,5.54),(.18,.68,5.54),(.22,1.13,5.54),(-.22,1.13,5.54),(-.12,.72,5.65),(.12,.72,5.65),(.16,1.10,5.65),(-.16,1.10,5.65)],[(0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
for x in [-.19,.19]: h.box((x,.92,5.51),(.04,.44,.06))
for y in [.71,1.13]: h.box((0,y,5.51),(.38,.04,.06))
b=Mesh('dressing_lamp_bulb',(.99,.90,.63,1),'warm emissive recessed glass diffuser'); b.box((0,.92,5.525),(.33,.36,.025))

h=Mesh('dressing_hydrant',(.78,.19,.11,1),'red hydrant with pentagonal operating nut')
for z0,z1,r,r2 in [(0,.07,.19,.19),(.07,.15,.14,.14),(.15,.48,.125,.125),(.46,.51,.165,.165),(.51,.62,.14,.09),(.62,.66,.09,.035)]: h.rod((0,0,z0),(0,0,z1),r,r2=r2)
h.rod((0,0,.66),(0,0,.75),.045,n=5)
for y in [-1,1]:
    h.rod((0,y*.08,.36),(0,y*.22,.36),.085)
    h.rod((0,y*.20,.36),(0,y*.26,.36),.105,n=8)
    h.rod((0,y*.26,.36),(0,y*.285,.36),.035,n=5)
h.rod((.08,0,.32),(.19,0,.32),.10)
h.rod((.19,0,.32),(.24,0,.32),.12)

b=Mesh('dressing_trash_bin',(.18,.32,.29,1),'green slatted cylindrical bin')
for i in range(16):
    a=i*math.tau/16
    b.rod((.235*math.cos(a),.235*math.sin(a),.05),(.235*math.cos(a),.235*math.sin(a),.70),.026,n=4)
for z in [.03,.65]: b.rod((0,0,z-.03),(0,0,z+.03),.265,n=16)
l=Mesh('dressing_trash_lid',dark,'hooded cover with open front chute')
for y in [-.22,.22]: l.box((0,y,.79),(.40,.055,.22))
l.box((-.205,0,.79),(.05,.44,.22))
l.poly([(-.27,-.27,.88),(.27,-.27,.88),(.27,.27,.88),(-.27,.27,.88),(-.19,-.21,.96),(.19,-.21,.96),(.19,.21,.96),(-.19,.21,.96)],[(0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])

w=Mesh('dressing_bench_wood',wood,'warm wood seat and back slats')
for y in [-.18,-.06,.06,.18]: w.box((0,y,.43),(1.5,.10,.055))
for z in [.61,.71,.81]: w.box((0,.25,z),(1.5,.055,.06))
i=Mesh('dressing_bench_iron',dark,'curved cast iron legs and arm rests')
for x in [-.59,.59]:
    for y in [-.22,.22]: i.path([(x,y,0),(x,y*.8,.16),(x,y*.65,.39)],.025)
    i.rod((x,-.25,.39),(x,.26,.39),.026)
    i.path([(x,.19,.39),(x,.245,.57),(x,.265,.81)],.024)
    i.path([(x,-.22,.42),(x,-.22,.60),(x,-.15,.66),(x,.15,.66),(x,.25,.60)],.025)

p=Mesh('crosswalk_pole',(.32,.37,.36,1),'pedestrian signal pedestal')
p.rod((0,0,0),(0,0,.10),.14)
p.rod((0,0,.10),(0,0,2.45),.055)
h=Mesh('crosswalk_ped_head',(.12,.15,.16,1),'signal box and deep front visor')
h.box((.085,0,2.15),(.19,.37,.43))
h.box((.23,0,2.385),(.29,.43,.04))
for y in [-.205,.205]: h.box((.22,y,2.16),(.27,.04,.45))
h.box((.195,0,1.93),(.04,.41,.04))
b=Mesh('crosswalk_button',(.73,.66,.41,1),'ADA push-button plaque and raised button')
b.box((.078,0,1.04),(.055,.17,.26))
b.rod((.105,0,1.02),(.135,0,1.02),.048,n=12)

# Place the complete slide about the origin and ground the curved bench feet.
for name in ['dressing_slide_frame', 'dressing_slide_chute']:
    for triangle in PARTS[name].tris: triangle[:,0] -= .09
foot_min = min(t[:,2].min() for t in PARTS['dressing_bench_iron'].tris)
for triangle in PARTS['dressing_bench_iron'].tris: triangle[:,2] -= foot_min

def xml(names):
    assets=''.join(f'<mesh name="{name}" file="{OUT/name}.obj" inertia="shell"/>' for name in names)
    mats=''.join(f'<material name="mat_{name}" rgba="{" ".join(map(str,PARTS[name].rgba))}" emission="{0.7 if name.endswith("bulb") else 0}" specular="0" shininess="0"/>' for name in names)
    geoms=''.join(f'<geom name="{name}" type="mesh" mesh="{name}" material="mat_{name}" contype="0" conaffinity="0" mass="0"/>' for name in names)
    return f'<mujoco><visual><global offwidth="640" offheight="640"/><quality shadowsize="2048"/><headlight ambient=".45 .45 .45" diffuse=".65 .65 .65"/></visual><asset><texture type="skybox" builtin="flat" rgb1=".65 .67 .65" width="32" height="32"/>{assets}{mats}</asset><worldbody><light pos="-3 -4 8" diffuse=".7 .7 .7"/><geom type="plane" size="200 200 .1" rgba=".87 .87 .81 1" contype="0" conaffinity="0"/>{geoms}</worldbody></mujoco>'

def png(path, array):
    height,width,_=array.shape
    def chunk(t,data): return struct.pack('!I',len(data))+t+data+struct.pack('!I',zlib.crc32(t+data)&0xffffffff)
    raw=b''.join(b'\0'+row.tobytes() for row in array)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',width,height,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest={'units':'meters','axes':'+X forward, +Y left, +Z up','mujoco_version':mujoco.__version__,'assets':[],'contact_sheet_panels':['fence','slide','swing','lamp','hydrant','trash bin','bench','crosswalk signal']}
    # HARD LIMIT: why: canonical assembly dimensions supplied by user; drop when: requirement changes.
    for names, expected in [(['chainlink_frame','chainlink_mesh'], [[-.5,-.035,0],[.5,.035,1.15]]), (['dressing_swing_frame','dressing_swing_seats'], [[-1.5,-.9,0],[1.5,.9,2.3]])]:
        vertices=np.concatenate([np.concatenate(PARTS[n].tris) for n in names])
        assert np.max(np.abs(np.array([vertices.min(0),vertices.max(0)])-expected)) < .001
    for names, height in [(['dressing_slide_frame','dressing_slide_chute'],1.55), (['dressing_lamp_pole','dressing_lamp_head','dressing_lamp_bulb'],5.65), (['dressing_hydrant'],.75), (['dressing_trash_bin','dressing_trash_lid'],.96), (['dressing_bench_wood','dressing_bench_iron'],.84), (['crosswalk_pole','crosswalk_ped_head','crosswalk_button'],2.45)]:
        vertices=np.concatenate([np.concatenate(PARTS[n].tris) for n in names])
        assert abs(vertices[:,2].min()) < .001 and abs(vertices[:,2].max()-height) < .001
    for name,part in PARTS.items():
        part.write()
        model=mujoco.MjModel.from_xml_string(xml([name])); data=mujoco.MjData(model); mujoco.mj_forward(model,data)
        gid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name)
        mid=model.geom_dataid[gid]; adr=model.mesh_vertadr[mid]; count=model.mesh_vertnum[mid]
        verts=model.mesh_vert[adr:adr+count].astype(float)@data.geom_xmat[gid].reshape(3,3).T+data.geom_xpos[gid]
        bounds=np.array([verts.min(0),verts.max(0)])
        source=np.concatenate(part.tris); expected=np.array([source.min(0),source.max(0)])
        # HARD LIMIT: why: requested world AABB tolerance; drop when: requirement changes.
        assert np.max(np.abs(bounds-expected)) <= .001, (name,bounds,expected)
        record={'path':str((OUT/(name+'.obj')).relative_to(ROOT)),'material_role':part.role,'rgba':part.rgba,'triangles':len(part.tris),'expected_aabb':expected.tolist(),'mujoco_world_aabb':bounds.tolist(),'max_aabb_error_m':float(np.max(np.abs(bounds-expected)))}
        manifest['assets'].append(record)
        print(name,len(part.tris),np.round(bounds,6).tolist())
    groups=[['chainlink_frame','chainlink_mesh'],['dressing_slide_frame','dressing_slide_chute'],['dressing_swing_frame','dressing_swing_seats'],['dressing_lamp_pole','dressing_lamp_head','dressing_lamp_bulb'],['dressing_hydrant'],['dressing_trash_bin','dressing_trash_lid'],['dressing_bench_wood','dressing_bench_iron'],['crosswalk_pole','crosswalk_ped_head','crosswalk_button']]
    sheet=np.full((1280,2560,3),242,np.uint8)
    for idx,names in enumerate(groups):
        model=mujoco.MjModel.from_xml_string(xml(names)); data=mujoco.MjData(model); mujoco.mj_forward(model,data)
        vertices=np.concatenate([np.concatenate(PARTS[n].tris) for n in names]); lo,hi=vertices.min(0),vertices.max(0)
        camera=mujoco.MjvCamera(); camera.lookat[:]=(lo+hi)/2; camera.distance=float(np.linalg.norm(hi-lo)*1.65); camera.azimuth=135; camera.elevation=-18 if idx==3 else -22
        with mujoco.Renderer(model,640,640) as renderer:
            renderer.update_scene(data,camera=camera); picture=renderer.render()
        row,col=divmod(idx,4); sheet[row*640:(row+1)*640,col*640:(col+1)*640]=picture
    png(OUT/'contact_sheet.png',sheet)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Verified',len(PARTS),'meshes. Contact sheet:',OUT/'contact_sheet.png')

if __name__=='__main__': main()
