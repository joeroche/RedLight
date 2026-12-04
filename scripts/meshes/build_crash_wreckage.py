"""Build flat-shaded cinema wreckage; validate and render with MuJoCo.

Car coordinates are relative to body origin (world z=0.50). All other
objects use road z=0; the crack uses a wall plane parallel to XZ.
No collision geometry or simulation semantics are changed.
"""
from pathlib import Path
import json
import math
import struct
import zlib
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'assets/cinema_meshes/crash_wreckage'

class Mesh:
    def __init__(self):
        self.tris = []

    def tri(self, a, b, c):
        a, b, c = map(lambda p: np.asarray(p, dtype=float), (a, b, c))
        if np.linalg.norm(np.cross(b-a, c-a)) > 1e-10:
            self.tris.append([a, b, c])

    def solid(self, verts, faces):
        verts = np.asarray(verts, dtype=float)
        center = verts.mean(axis=0)
        for face in faces:
            for i in range(1, len(face)-1):
                a,b,c = verts[[face[0], face[i], face[i+1]]]
                if np.dot(np.cross(b-a,c-a), (a+b+c)/3-center) < 0:
                    b,c = c,b
                self.tri(a,b,c)

    def box(self, center, size, rotation=0):
        points = np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)]) * np.array(size)/2
        r = np.array([[math.cos(rotation),-math.sin(rotation),0], [math.sin(rotation),math.cos(rotation),0],[0,0,1]])
        self.solid(points@r.T+center, [(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)])

    def rod(self, a,b,r,n=6):
        a,b = np.array(a),np.array(b)
        axis=(b-a)/np.linalg.norm(b-a)
        u=np.cross(axis,[0,0,1] if abs(axis[2])<0.9 else [0,1,0]); u/=np.linalg.norm(u)
        v=np.cross(axis,u)
        ring=np.array([r*(math.cos(t)*u+math.sin(t)*v) for t in np.arange(n)*2*math.pi/n])
        faces=[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))]
        faces += [(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
        self.solid(np.concatenate([ring+a,ring+b]),faces)

    def hoop(self, center, rx,ry, height, tube, warp=0,n=16):
        # Each closed tube segment has outward faces and deliberate flat facets.
        pts=[]
        for t in np.arange(n)*2*math.pi/n:
            pts.append(np.array(center)+[rx*math.cos(t),ry*math.sin(t),height+warp*math.sin(2*t)])
        for i in range(n): self.rod(pts[i],pts[(i+1)%n],tube,6)

    def write(self,path):
        lines=['# Cinema-only flat mesh: unique triangle vertices; no UV or MTL.']
        for tri in self.tris:
            a,b,c=tri
            normal=np.cross(b-a,c-a); normal/=np.linalg.norm(normal)
            for p in tri: lines.append('v '+' '.join(f'{x:.8f}' for x in p))
            lines.append('vn '+' '.join(f'{x:.8f}' for x in normal))
        for i in range(len(self.tris)):
            lines.append('f '+' '.join(f'{3*i+j+1}//{i+1}' for j in range(3)))
        path.write_text('\n'.join(lines)+'\n')


def build():
    meshes={}
    def new(name,role,color):
        m=Mesh(); meshes[name]=(m,role,color); return m
    body=new('wreck_car_body','crumpled painted steel',[0.76,0.23,0.12,1])
    # Main body is dented asymmetrically at the left front corner.
    body.solid([[-2.12,-.88,-.23],[-2.12,.88,-.23],[1.88,.78,-.23],[2.04,-.88,-.23],[-2.08,-.86,.24],[-2.08,.86,.24],[1.59,.60,.20],[1.97,-.83,.33]],[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
    # Accordion folds are alternating ridges across a narrowed, crushed hood.
    xs=[.42,.70,.87,1.07,1.27,1.43,1.60,1.83]
    zs=[.34,.43,.26,.49,.25,.44,.18,.25]
    for i in range(len(xs)-1):
        x0,x1=xs[i:i+2]; z0,z1=zs[i:i+2]
        w0=.83-.17*i/7; w1=.83-.17*(i+1)/7
        body.solid([[x0,-w0,.14],[x0,w0,.14],[x1,w1,.14],[x1,-w1,.14],[x0,-w0,z0],[x0,w0,z0-.04],[x1,w1,z1-.04],[x1,-w1,z1]],[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
    body.box([-.53,0,.83],[1.34,1.42,.13],.025)
    for side in (-1,1):
        body.rod([.44,side*.81,.30],[.12,side*.68,.82],.065)
        body.rod([-1.46,side*.82,.29],[-1.17,side*.69,.82],.07)
        body.rod([-.65,side*.82,.27],[-.64,side*.70,.81],.055)
    body.rod([1.65,.72,.04],[1.34,.86,.42],.085)
    glass=new('wreck_car_glass','opaque pale fractured safety glass',[.37,.65,.70,1])
    # Leave broad irregular gaps in both the windshield and side windows.
    for points in [ [[.39,-.72,.35],[.13,-.63,.77],[.25,-.22,.58]], [[.13,.63,.77],[.36,.70,.38],[.24,.31,.61]], [[.12,-.60,.78],[.12,.57,.78],[.21,.08,.64]], [[-.66,-.77,.34],[-.65,-.69,.76],[-.93,-.73,.53]], [[-1.38,.80,.34],[-1.15,.68,.76],[-.91,.74,.51]], [[-.57,.76,.35],[-.57,.69,.75],[-.22,.72,.57]] ]:
        p=np.array(points); glass.solid(np.concatenate([p,p+[0,.012,-.012]]),[(0,1,2),(3,5,4),(0,3,4,1),(1,4,5,2),(2,5,3,0)])
    trim=new('wreck_car_trim','charcoal bent bumper and sill',[.12,.15,.17,1])
    trim.rod([2.06,-.85,-.15],[1.80,.18,-.20],.09)
    trim.rod([1.80,.18,-.20],[1.58,.76,-.10],.09)
    trim.rod([-1.65,-.90,-.17],[.92,-.88,-.24],.048)
    trim.box([1.89,-.36,.06],[.09,.62,.16],.18)
    frame=new('wreck_bike_frame','bent ochre steel tubing',[.96,.57,.10,1])
    rear=[-.43,0,.10]; crank=[.02,.09,.13]; seat=[-.22,.33,.27]; head=[.43,.17,.32]; front=[.48,-.12,.10]
    for a,b in [(rear,crank),(crank,seat),(seat,rear),(seat,head),(head,crank),(head,front)]: frame.rod(a,b,.028)
    frame.rod(seat,[-.28,.36,.35],.025)
    frame.box([-.29,.36,.36],[.22,.12,.055],-.2)
    frame.rod(head,[.48,.22,.39],.025)
    frame.rod([.48,.22,.39],[.60,.39,.34],.025)
    frame.rod([.48,.22,.39],[.35,.03,.42],.025)
    wheels=new('wreck_bike_wheels','bent dark rubber hoops and spokes',[.075,.09,.10,1])
    for center,rx,ry,warp in [([-.43,0,0],.30,.25,.022),([.45,-.09,0],.28,.19,.065)]:
        wheels.hoop(center,rx,ry,.10,.032,warp)
        for t in np.arange(8)*math.pi/4:
            wheels.rod(np.array(center)+[0,0,.10],np.array(center)+[rx*math.cos(t),ry*math.sin(t),.10+warp*math.sin(2*t)],.009,4)
    bumper=new('debris_bumper_chunk','torn charcoal polymer',[.19,.23,.25,1])
    bumper.solid([[-.325,-.15,0],[.325,-.11,.02],[.26,.14,0],[-.21,.15,.03],[-.30,-.13,.14],[.30,-.09,.18],[.18,.09,.10],[-.18,.13,.12]],[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
    wheel=new('debris_wheel_loose','dark wheel with integral faceted rim',[.15,.17,.18,1])
    wheel.hoop([0,0,0],.265,.265,.095,.075,.018,14)
    wheel.hoop([0,0,0],.17,.17,.10,.025,.012,10)
    for t in np.arange(5)*2*math.pi/5:
        wheel.rod([0,0,.10],[.17*math.cos(t),.17*math.sin(t),.10],.027,4)
    shards=new('debris_shards','pale blue angular plastic and glass scraps',[.48,.73,.76,1])
    for x,y,s,t in [(-.28,-.25,.12,.2),(.03,-.27,.11,1),(.28,-.18,.10,2),(-.30,.07,.11,3),(-.09,.08,.16,.7),(.25,.16,.13,1.8),(-.13,.30,.09,2.7)]:
        base=np.array([[s,0,0],[-s*.8,s*.6,0],[-s*.6,-s*.65,0]])
        r=np.array([[math.cos(t),-math.sin(t),0],[math.sin(t),math.cos(t),0],[0,0,1]])
        base=base@r.T+[x,y,.004]
        shards.solid(np.vstack([base,[x,y,.055]]),[(0,1,2),(0,3,1),(1,3,2),(2,3,0)])
    crack=new('wall_impact_crack','dark wall scar and radiating fractures',[.13,.115,.10,1])
    # Wall is y=0; visible relief extends toward -Y, bottom is ground level.
    center=[0,-.10,.65]
    for i in range(11):
        t=i*2*math.pi/11; t2=(i+1)*2*math.pi/11
        a=[.35*math.cos(t),-.015,.65+.30*math.sin(t)]
        b=[.35*math.cos(t2),-.015,.65+.30*math.sin(t2)]
        crack.solid([center,a,b,[0,0,.65]],[(0,1,2),(3,2,1),(0,3,1),(0,2,3)])
        end=[.78*math.cos(t),-.008,.65+.64*math.sin(t)]
        mid=[.49*math.cos(t+.13),-.018,.65+.43*math.sin(t+.13)]
        for p,q,width in [(a,mid,.027),(mid,end,.012)]:
            p=np.array(p);q=np.array(q); d=q-p; side=np.array([-d[2],0,d[0]]); side*=width/np.linalg.norm(side)
            crack.solid([p-side,p+side,q,[*p[:1],-.04,p[2]]],[(0,1,2),(0,3,1),(1,3,2),(2,3,0)])
    rubble=new('masonry_rubble','warm broken concrete and brick',[.55,.47,.36,1])
    for x,y,z,size,angle in [(-.37,-.16,.08,[.29,.21,.16],.2),(-.05,-.22,.065,[.30,.19,.13],-.3),(.32,-.12,.075,[.31,.23,.15],.4),(-.25,.10,.09,[.31,.23,.18],-.4),(.10,.09,.12,[.34,.26,.24],.3),(.38,.17,.055,[.20,.22,.11],-.2),(-.08,.08,.23,[.23,.18,.10],-.3)]:
        rubble.box([x,y,z],size,angle)
    return meshes


def png(path,pixels):
    h,w,_=pixels.shape
    def chunk(kind,data): return struct.pack('!I',len(data))+kind+data+struct.pack('!I',zlib.crc32(kind+data)&0xffffffff)
    raw=b''.join(b'\0'+row.tobytes() for row in pixels)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assets=build(); records=[]; tiles=[]
    for name,(mesh,role,color) in assets.items():
        path=OUT/(name+'.obj'); mesh.write(path)
        offset=.5 if name.startswith('wreck_car_') else 0
        xml=f'''<mujoco><visual><global offwidth="480" offheight="360"/><headlight ambient=".4 .4 .4" diffuse=".8 .8 .8"/></visual><asset><mesh name="asset" file="{path}" inertia="shell"/></asset><worldbody><light pos="2 -3 6"/><geom name="asset" type="mesh" mesh="asset" pos="0 0 {offset}" rgba="{' '.join(map(str,color))}" contype="0" conaffinity="0" mass="0"/><geom type="plane" size="10 10 .1" rgba=".83 .81 .74 1" contype="0" conaffinity="0" mass="0" pos="0 0 {-.32+offset if name.startswith('wreck_car_') else -.005}"/></worldbody></mujoco>'''
        model=mujoco.MjModel.from_xml_string(xml); data=mujoco.MjData(model); mujoco.mj_forward(model,data)
        # MuJoCo recenters/rotates mesh vertices; geom_xmat restores world coordinates.
        vertices=model.mesh_vert[model.mesh_vertadr[0]:model.mesh_vertadr[0]+model.mesh_vertnum[0]]
        world=vertices@data.geom_xmat[0].reshape(3,3).T+data.geom_xpos[0]
        actual=np.array([world.min(axis=0),world.max(axis=0)])
        source=np.array(mesh.tris).reshape(-1,3)+[0,0,offset]
        expected=np.array([source.min(axis=0),source.max(axis=0)])
        # HARD LIMIT: why: user requires the car body envelope; drop when: requirement changes.
        if name.startswith('wreck_car_'):
            local = expected - [0,0,offset]
            assert np.all(local[0] >= [-2.25,-.96,-.30])
            assert np.all(local[1] <= [2.25,.96,.92])
        # ASSUMPTION: why: float32 MuJoCo vertex roundoff; drop when: precision changes.
        np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=0)
        records.append(dict(path=str(path.relative_to(ROOT)),material_role=role,rgba=color,triangles=len(mesh.tris),obj_vertices=len(mesh.tris)*3,origin_world_z=offset,mujoco_world_aabb=actual.tolist(),local_aabb=(expected-[0,0,offset]).tolist(),max_aabb_error_m=float(abs(actual-expected).max())))
        renderer=mujoco.Renderer(model,height=360,width=480)
        camera=mujoco.MjvCamera(); camera.lookat[:]=actual.mean(axis=0)
        camera.distance=float(max(np.ptp(world,axis=0))*1.8+.25); camera.azimuth=135 if name!='wall_impact_crack' else 265; camera.elevation=-28
        renderer.update_scene(data,camera=camera); tiles.append(renderer.render().copy()); renderer.close()
        print(name,len(mesh.tris),'triangles; world AABB',actual.tolist())
    sheet=np.full((360*5,480*2,3),220,dtype=np.uint8)
    for i,tile in enumerate(tiles): sheet[(i//2)*360:(i//2+1)*360,(i%2)*480:(i%2+1)*480]=tile
    png(OUT/'contact_sheet.png',sheet)
    manifest=dict(schema_version=1,mujoco_version=mujoco.__version__,units='meters',axes='+X forward, +Y left, +Z up',cinema_only=True,car_world_origin_z=.50,validation='Every OBJ compiled with shell inertia, zero mass, disabled contacts; mj_forward world vertex AABBs compared to source within 2e-6 m.',contact_sheet=dict(path='assets/cinema_meshes/crash_wreckage/contact_sheet.png',layout='2 columns x 5 rows; row-major asset order',asset_order=list(assets)),assets=records)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('PASS: all mesh world AABBs match source; contact_sheet.png rendered.')

if __name__=='__main__': main()
