"""Build Cinema-only action meshes; +X forward, +Y left, +Z up, metres.
Run with .venv/bin/python scripts/meshes/build_action_poses.py.
Only writes assets/cinema_meshes/action_poses. No external mesh dependencies.
"""
from pathlib import Path
import json
import math
import struct
import zlib
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'assets/cinema_meshes/action_poses'
OUT.mkdir(parents=True, exist_ok=True)
MESHES = {}
COLORS = {'jacket': [.68,.28,.12,1], 'skin': [.91,.67,.44,1], 'hair': [.19,.115,.075,1], 'hoodie': [.19,.57,.53,1], 'shirt': [.55,.42,.70,1], 'alloy': [.61,.68,.73,1], 'chrome': [.79,.82,.79,1]}

class Mesh:
    def __init__(self, name, role):
        self.name, self.role, self.tris = name, role, []
        MESHES[name] = self
    def tri(self, a,b,c, outward):
        a,b,c = map(lambda p: np.array(p,dtype=float), (a,b,c))
        n = np.cross(b-a,c-a)
        if np.linalg.norm(n) < 1e-12:
            return
        if np.dot(n,outward) < 0: b,c = c,b
        self.tris.append(np.array([a,b,c]))
    def solid(self, rings, center):
        rings = np.asarray(rings); center=np.asarray(center)
        n = len(rings[0])
        for lo,hi in zip(rings[:-1],rings[1:]):
            for j in range(n):
                k=(j+1)%n
                for a,b,c in [(lo[j],lo[k],hi[k]),(lo[j],hi[k],hi[j])]:
                    self.tri(a,b,c,(a+b+c)/3-center)
        for ring in [rings[0],rings[-1]]:
            mid=ring.mean(axis=0)
            for j in range(n): self.tri(mid,ring[j],ring[(j+1)%n],mid-center)
    def ellipsoid(self, center, radii, yaw=0, n=10):
        center=np.array(center); radii=np.array(radii)
        rot=np.array([[math.cos(yaw),-math.sin(yaw),0],[math.sin(yaw),math.cos(yaw),0],[0,0,1]])
        rings=[]
        for lat in [-80,-52,-22,22,52,80]:
            p=math.radians(lat)
            rings.append([center+rot@(radii*np.array([math.cos(p)*math.cos(t),math.cos(p)*math.sin(t),math.sin(p)])) for t in np.arange(n)*2*math.pi/n])
        self.solid(rings,center)
    def limb(self,a,b,r1,r2,n=8):
        a,b=np.array(a),np.array(b); axis=b-a; axis/=np.linalg.norm(axis)
        u=np.cross(axis,[0,1,0] if abs(axis[1])<.9 else [1,0,0]); u/=np.linalg.norm(u); v=np.cross(axis,u)
        rings=[]
        for t,r in [(0,r1*.76),(.12,r1),(.85,r2),(1,r2*.76)]:
            rings.append([a+(b-a)*t+r*(math.cos(q)*u+math.sin(q)*v) for q in np.arange(n)*2*math.pi/n])
        self.solid(rings,(a+b)/2)
    def write(self):
        path=OUT/(self.name+'.obj')
        with path.open('w') as f:
            f.write('# Cinema-only flat-shaded mesh. Metres; +X forward, +Y left, +Z up.\n')
            for tri in self.tris:
                for p in tri: f.write('v '+' '.join(f'{x:.12f}' for x in p)+'\n')
            for tri in self.tris:
                normal=np.cross(tri[1]-tri[0],tri[2]-tri[0]); normal/=np.linalg.norm(normal)
                f.write('vn '+' '.join(f'{x:.12f}' for x in normal)+'\n')
            for i in range(len(self.tris)):
                f.write('f '+' '.join(f'{3*i+j+1}//{i+1}' for j in range(3))+'\n')
        # Audit the serialized OBJ, including unique per-triangle indices.
        lines=path.read_text().splitlines()
        vertices=np.array([[float(x) for x in line.split()[1:]] for line in lines if line.startswith('v ')])
        normals=np.array([[float(x) for x in line.split()[1:]] for line in lines if line.startswith('vn ')])
        faces=[line.split()[1:] for line in lines if line.startswith('f ')]
        assert len(vertices)==3*len(faces) and len(normals)==len(faces)
        for i,face in enumerate(faces):
            assert face==[f'{3*i+j+1}//{i+1}' for j in range(3)]
        triangles=vertices.reshape(-1,3,3)
        measured=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        measured/=np.linalg.norm(measured,axis=1)[:,None]
        # ASSUMPTION: decimal serialization changes normals by less than 1e-7; drop when: export precision changes.
        assert np.max(np.abs(measured-normals))<1e-7
        return path

def torso(name,role,z0,z1,width,depth,pitch=0,yaw=0):
    m=Mesh(name,role); rings=[]; angle=math.radians(yaw)
    for t,scale in [(0,.85),(.14,1),(.64,1.07),(.88,.97),(1,.69)]:
        z=z0+t*(z1-z0); x=(z-(z0+z1)/2)*math.tan(math.radians(pitch))
        rings.append([[x+depth*scale*math.cos(q)*math.cos(angle)-width*scale*math.sin(q)*math.sin(angle),depth*scale*math.cos(q)*math.sin(angle)+width*scale*math.sin(q)*math.cos(angle),z] for q in np.arange(8)*math.pi/4])
    m.solid(rings,[0,0,(z0+z1)/2]); return m

def arm(m,points,r=.055):
    for a,b in zip(points[:-1],points[1:]): m.limb(a,b,r,r*.87)
    m.ellipsoid(points[-1],[.060,.048,.065])

def head(name,hairname,center,yaw):
    m=Mesh(name,'skin'); m.ellipsoid(center,[.105,.092,.126],yaw)
    direction=np.array([math.cos(yaw),math.sin(yaw),0]); c=np.array(center)
    m.ellipsoid(c+direction*.102+[0,0,.004],[.045,.029,.032],yaw,n=6)
    h=Mesh(hairname,'hair')
    h.ellipsoid(c+[-.008*math.cos(yaw),-.008*math.sin(yaw),.081],[.110,.098,.049],yaw)
    # A back hair mass makes the look direction readable from every view.
    h.ellipsoid(c-direction*.072+[0,0,.034],[.045,.094,.078],yaw)

def build():
    torso('dad_sprint_torso','jacket',.80,1.40,.205,.125,16)
    a=Mesh('dad_sprint_arms','skin')
    arm(a,[(.065,.204,1.32),(-.23,.225,1.12),(-.30,.22,1.24)])
    arm(a,[(.065,-.204,1.32),(.10,-.23,.98),(.30,-.22,1.20)])
    a=Mesh('dad_grab_arms','skin')
    for s in [-1,1]:
        a.limb((.055,s*.185,1.33),(.285,s*.196,1.17),.054,.047)
        a.limb((.285,s*.196,1.17),(.455,s*.145,1.26),.047,.037)
        a.ellipsoid((.475,s*.145,1.27),[.044,.050,.032])
        for i in range(4):
            y=s*.145+(i-1.5)*.021
            a.limb((.49,y,1.275),(.55-abs(i-1.5)*.008,y+(i-1.5)*.008,1.30),.010,.008,n=5)
        a.limb((.46,s*.177,1.26),(.489,s*.212,1.285),.015,.010,n=5)
    head('dad_head_lookback','dad_hair_lookback',(.06,0,1.565),math.radians(65))
    k=torso('kid_grabbed_torso','hoodie',.56,.98,.140,.092,-14)
    k.ellipsoid((-.105,0,.77),[.075,.112,.155])
    # Backpack pocket and thick hood are in the same material mesh.
    k.ellipsoid((-.165,0,.73),[.029,.087,.078])
    k.ellipsoid((-.043,0,.941),[.082,.105,.035])
    a=Mesh('kid_grabbed_arms','skin')
    arm(a,[(-.034,.13,.92),(.005,.25,.80),(.08,.30,1.075)],.039)
    arm(a,[(-.034,-.13,.92),(.06,-.25,.93),(.12,-.30,1.08)],.039)
    torso('ped_startled_torso','shirt',.82,1.42,.178,.108,-7,25)
    a=Mesh('ped_startled_arms','skin')
    arm(a,[(-.10,.16,1.32),(.12,.24,1.12),(.25,.24,1.435)],.048)
    a.ellipsoid((.26,.24,1.442),[.026,.056,.055])
    arm(a,[(.06,-.16,1.32),(-.19,-.24,1.17),(-.30,-.13,1.12)],.048)
    head('ped_startled_head','ped_startled_hair',(-.045,.018,1.565),math.radians(-60))
    rim=Mesh('sport_rim_spoke','alloy')
    # HARD LIMIT: radial envelope fits the supplied tire bore; drop when: requirement changes.
    def annulus(m, profile,n=48):
        orientation = np.sign(sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(profile,profile[1:]+profile[:1])))
        for (r0,y0),(r1,y1) in zip(profile,profile[1:]+profile[:1]):
            for i in range(n):
                t0=i*2*math.pi/n; t1=(i+1)*2*math.pi/n
                p=[np.array([r*math.cos(t),y,r*math.sin(t)]) for r,y,t in [(r0,y0,t0),(r0,y0,t1),(r1,y1,t1),(r1,y1,t0)]]
                # Profile is CCW in radius/axial plane; outward is the right normal.
                outward=np.array([(y1-y0)*math.cos((t0+t1)/2),-(r1-r0),(y1-y0)*math.sin((t0+t1)/2)])
                m.tri(p[0],p[1],p[2],outward*orientation); m.tri(p[0],p[2],p[3],outward*orientation)
    annulus(rim,[(.183,-.105),(.208,-.105),(.215,-.093),(.215,.093),(.208,.105),(.183,.105),(.177,.085),(.177,-.085)])
    for s in [-1,1]:
        for i in range(6):
            t=2*math.pi*i/6
            rim.limb((.052*math.cos(t),s*.057,.052*math.sin(t)),(.187*math.cos(t+.06),s*.085,.187*math.sin(t+.06)),.025,.034,n=6)
    hub=Mesh('sport_hubcap','chrome')
    for s in [-1,1]:
        annulus(hub,[(.001,s*.036),(.070,s*.036),(.085,s*.055),(.076,s*.073),(.036,s*.079),(.031,s*.110),(.001,s*.113)],n=12)
        for i in range(6):
            t=i*math.pi/3
            hub.limb((.060*math.cos(t),s*.071,.060*math.sin(t)),(.060*math.cos(t),s*.088,.060*math.sin(t)),.010,.008,n=6)
    vintage=Mesh('vintage_hubcap','chrome')
    annulus(vintage,[(.001,-.105),(.085,-.097),(.155,-.072),(.195,-.033),(.205,-.018),(.205,.018),(.195,.033),(.155,.072),(.085,.097),(.001,.105)],n=48)


def png(path,array):
    h,w,_=array.shape
    def chunk(t,d): return struct.pack('!I',len(d))+t+d+struct.pack('!I',zlib.crc32(t+d)&0xffffffff)
    raw=b''.join(b'\0'+r.tobytes() for r in array)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))

def xml(names,render=False):
    assets=''.join(f'<mesh name="{n}" file="{OUT / (n+".obj")}" inertia="shell"/>' for n in names)
    geoms=''.join(f'<geom type="mesh" mesh="{n}" rgba="{" ".join(map(str,COLORS[MESHES[n].role]))}" contype="0" conaffinity="0" mass="0"/>' for n in names)
    return f'<mujoco><visual><global offwidth="640" offheight="640"/><quality shadowsize="2048"/></visual><asset><texture type="skybox" builtin="flat" rgb1=".18 .22 .25" rgb2=".18 .22 .25" width="32" height="32"/>{assets}</asset><worldbody><light pos="2 -3 5" ambient=".3 .3 .3" diffuse=".9 .9 .9"/><light pos="-2 2 3" diffuse=".5 .5 .5"/>{geoms}</worldbody></mujoco>'

def main():
    build(); records=[]
    for n,m in MESHES.items():
        path=m.write(); model=mujoco.MjModel.from_xml_string(xml([n])); data=mujoco.MjData(model); mujoco.mj_forward(model,data)
        verts=model.mesh_vert[model.mesh_vertadr[0]:model.mesh_vertadr[0]+model.mesh_vertnum[0]]
        world=verts@data.geom_xmat[0].reshape(3,3).T+data.geom_xpos[0]
        actual=np.array([world.min(0),world.max(0)])
        source=np.concatenate(m.tris); expected=np.array([source.min(0),source.max(0)])
        error=float(np.abs(actual-expected).max())
        # ASSUMPTION: 2 micrometres covers float32 mesh compilation; drop when: measured compiler precision changes.
        if error>2e-6: raise RuntimeError(f'{n}: world AABB mismatch {error}')
        rec={'path':str(path.relative_to(ROOT)),'material_role':m.role,'triangles':len(m.tris),'obj_vertices':3*len(m.tris),'mujoco_world_aabb_m':actual.tolist(),'source_aabb_m':expected.tolist(),'aabb_max_error_m':error}
        records.append(rec); print(n,len(m.tris),np.round(actual,6).tolist(),flush=True)
    groups=[['dad_sprint_torso','dad_sprint_arms','dad_head_lookback','dad_hair_lookback'],['dad_sprint_torso','dad_grab_arms','dad_head_lookback','dad_hair_lookback'],['kid_grabbed_torso','kid_grabbed_arms'],['ped_startled_torso','ped_startled_arms','ped_startled_head','ped_startled_hair'],['sport_rim_spoke','sport_hubcap'],['sport_rim_spoke'],['sport_hubcap'],['vintage_hubcap']]
    sheet=np.full((960,1920,3),235,dtype=np.uint8)
    for i,names in enumerate(groups):
        model=mujoco.MjModel.from_xml_string(xml(names,True)); data=mujoco.MjData(model); mujoco.mj_forward(model,data)
        camera=mujoco.MjvCamera(); camera.type=mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:]=[0,0,1.20 if i<2 else .85 if i==2 else 1.23 if i==3 else 0]
        camera.distance=1.65 if i<4 else .94; camera.azimuth=135 if i<4 else 115; camera.elevation=-15 if i<4 else -12
        with mujoco.Renderer(model,height=480,width=480) as renderer:
            renderer.update_scene(data,camera=camera); tile=renderer.render().copy()
        sheet[(i//4)*480:(i//4+1)*480,(i%4)*480:(i%4+1)*480]=tile
    png(OUT/'contact_sheet.png',sheet)
    manifest={'schema_version':1,'generator':'scripts/meshes/build_action_poses.py','mujoco_version':mujoco.__version__,'frame':'+X forward, +Y left, +Z up; metres; wheel axle +Y','cinema_only':True,'obj_format':'three unique vertices and one flat normal per triangle; no UV or material library','materials':COLORS,'assets':records,'contact_sheet':{'path':'assets/cinema_meshes/action_poses/contact_sheet.png','layout':'2 rows x 4 columns, row-major','groups':groups,'render':'MuJoCo actual compiled meshes; no context geometry'},'verification':'Every OBJ compiled separately with shell inertia, zero mass and disabled contacts; mj_forward; world mesh AABBs compared with original vertices.'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__': main()
