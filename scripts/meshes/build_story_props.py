"""Build flat-shaded story props. Coordinates are metres; +X forward, +Y left.
Only numpy, MuJoCo and the Python standard library are required.
"""
from pathlib import Path
import json, math, struct, zlib
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'assets/cinema_meshes/story_props'
MESH = {}
COLORS = {}
ROLES = {}

def asset(name, color, role):
    MESH[name] = []
    COLORS[name] = color
    ROLES[name] = role
    return name

def tri(name, a, b, c):
    a, b, c = map(lambda p: np.asarray(p, dtype=float), (a, b, c))
    if np.linalg.norm(np.cross(b-a, c-a)) > 1e-12:
        MESH[name].append(np.array([a,b,c]))

def quad(name, a,b,c,d):
    tri(name,a,b,c); tri(name,a,c,d)

def rot(axis, angle):
    angle = math.radians(angle)
    c,s = math.cos(angle),math.sin(angle)
    if axis == 'z': return np.array([[c,-s,0],[s,c,0],[0,0,1]])
    if axis == 'y': return np.array([[c,0,s],[0,1,0],[-s,0,c]])
    return np.array([[1,0,0],[0,c,-s],[0,s,c]])

def box(name, center, size, R=None):
    R = np.eye(3) if R is None else R
    v = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]]) * np.array(size)/2
    v = v@R.T + center
    for f in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]: quad(name,*(v[i] for i in f))

def beam(name,a,b,width,depth=None):
    a,b=np.array(a),np.array(b); z=(b-a)/np.linalg.norm(b-a)
    ref=np.array([0,0,1]) if abs(z[2])<.9 else np.array([0,1,0])
    x=np.cross(ref,z); x/=np.linalg.norm(x); y=np.cross(z,x)
    box(name,(a+b)/2,(width,depth or width,np.linalg.norm(b-a)),np.column_stack([x,y,z]))

def cylinder(name, center, r, h, n=12, rtop=None, R=None):
    R=np.eye(3) if R is None else R
    rt=r if rtop is None else rtop
    lo=[np.array([r*math.cos(i*2*math.pi/n),r*math.sin(i*2*math.pi/n),-h/2])@R.T+center for i in range(n)]
    hi=[np.array([rt*math.cos(i*2*math.pi/n),rt*math.sin(i*2*math.pi/n),h/2])@R.T+center for i in range(n)]
    cb=np.array([0,0,-h/2])@R.T+center; ct=np.array([0,0,h/2])@R.T+center
    for i in range(n):
        j=(i+1)%n
        quad(name,lo[i],lo[j],hi[j],hi[i]); tri(name,cb,lo[j],lo[i]); tri(name,ct,hi[i],hi[j])

def ring(name, center, ro, ri, h, n=12, R=None):
    R=np.eye(3) if R is None else R
    v=[np.array([[r*math.cos(i*2*math.pi/n),r*math.sin(i*2*math.pi/n),z] for i in range(n)])@R.T+center for r,z in [(ro,-h/2),(ro,h/2),(ri,-h/2),(ri,h/2)]]
    for i in range(n):
        j=(i+1)%n
        for a,b,c,d in [(v[0][i],v[0][j],v[1][j],v[1][i]),(v[2][j],v[2][i],v[3][i],v[3][j]),(v[1][i],v[1][j],v[3][j],v[3][i]),(v[0][j],v[0][i],v[2][i],v[2][j])]: quad(name,a,b,c,d)

def make():
    latch=asset('van_door_latch',(.22,.25,.26),'dark galvanized locking rods and handle hardware; rear-center origin')
    for side,sign in [('l',1),('r',-1)]:
        name=asset('van_door_'+side,(.76,.79,.71),'painted cargo door, hinge-bottom origin')
        R=rot('z',-110*sign)
        def p(x,y,z): return R@np.array([x,-sign*y,z])
        box(name,p(0,.46,.925),(.055,.92,1.85),R)
        for y in [.035,.885]: box(name,p(-.042,y,.925),(.05,.07,1.85),R)
        for z in [.04,1.81,.66]: box(name,p(-.042,.46,z),(.05,.85,.065),R)
        for z in [.20,.92,1.64]: cylinder(name,p(0,0,z),.045,.14)
        offset=np.array([0,sign*.92,0])
        beam(latch,p(-.09,.74,.12)+offset,p(-.09,.74,1.73)+offset,.024)
        for z in [.22,.86,1.63]: box(latch,p(-.1,.74,z)+offset,(.065,.1,.055),R)
        beam(latch,p(-.14,.74,.85)+offset,p(-.14,.57,.85)+offset,.03)
    cardboard=asset('cardboard_box_stack',(.62,.39,.19),'warm kraft cardboard')
    tape=asset('cardboard_tape',(.88,.72,.43),'matte buff packing tape')
    for center,size,angle in [((-.2,-.17,.22),(.43,.40,.44),-6),((.22,.12,.19),(.39,.43,.38),8),((-.15,-.11,.695),(.40,.37,.51),5),((.24,.14,.54),(.30,.32,.32),-10)]:
        R=rot('z',angle); c=np.array(center); sx,sy,sz=size
        box(cardboard,c,size,R)
        for d,s in [((0,0,sz/2+.001),(.07,sy+.002,.003)),((0,-sy/2-.001,0),(.07,.003,sz)),((0,sy/2+.001,0),(.07,.003,sz))]: box(tape,c+R@d,s,R)
    frame=asset('hand_truck_frame',(.16,.39,.35),'painted steel dolly, axle, exposed wheel spokes')
    wheel=asset('hand_truck_wheels',(.075,.08,.075),'rubber wheel treads')
    # Tilt is part of the mesh, with wheel bottoms kept on the ground.
    for y in [-.20,.20]: beam(frame,(-.04,y,.16),(.22,y,1.19),.035)
    for z in [.30,.57,.84,1.17]: beam(frame,(-.08+.255*z,-.20,z),(-.08+.255*z,.20,z),.032)
    box(frame,(-.16,0,.055),(.38,.45,.035))
    beam(frame,(0,-.32,.12),(0,.32,.12),.035)
    for y in [-.28,.28]:
        ring(wheel,(0,y,.12),.12,.075,.065,R=rot('x',90))
        cylinder(frame,(0,y,.12),.034,.07,R=rot('x',90))
        for i in range(6):
            a=i*math.pi/3
            beam(frame,(0,y,.12),(.087*math.cos(a),y,.12+.087*math.sin(a)),.013)
    phone=asset('dropped_phone',(.12,.14,.18),'dark chunky phone shell and screen crack strokes')
    screen=asset('dropped_phone_screen',(.28,.81,.86),'lit turquoise glass')
    box(phone,(0,0,.015),(.14,.24,.03)); box(screen,(0,0,.031),(.117,.192,.003))
    for a,b in [((-.04,-.07,.033),(.015,.012,.033)),((.015,.012,.033),(.053,.066,.033)),((.015,.012,.033),(-.05,.048,.033)),((.015,.012,.033),(.051,-.015,.033))]: beam(phone,a,b,.002,.002)
    box(phone,(0,.108,.032),(.035,.006,.003))
    cup=asset('coffee_cup',(.88,.76,.55),'paper cup with embossed same-material sleeve')
    lid=asset('coffee_cup_lid',(.24,.18,.14),'popped dark lid and coffee spill')
    cylinder(cup,(0,0,.09),.048,.18,rtop=.07)
    cylinder(cup,(0,0,.085),.059,.065,rtop=.067)
    ring(cup,(0,0,.182),.072,.062,.008)
    cylinder(lid,(.15,.035,.021),.075,.021,rtop=.067,R=rot('y',8))
    cylinder(lid,(-.05,-.09,.002),.065,.004,rtop=.06)
    bag=asset('dropped_backpack',(.47,.29,.22),'matte rust canvas with flap and front pocket')
    strap=asset('dropped_backpack_straps',(.19,.16,.13),'dark woven straps, handle and buckle')
    box(bag,(0,0,.19),(.27,.25,.35),rot('y',-6))
    box(bag,(-.015,0,.375),(.29,.27,.055),rot('y',-6))
    box(bag,(.155,0,.15),(.065,.18,.17),rot('y',-6))
    for y in [-.08,.08]:
        for a,b in [((-.14,y,.32),(-.19,y,.24)),((-.19,y,.24),(-.18,y,.09)),((-.18,y,.09),(-.12,y,.05))]: beam(strap,a,b,.025,.017)
        box(strap,(.145,y,.30),(.018,.025,.12))
    for a,b in [((-.045,-.055,.40),(-.045,-.055,.43)),((-.045,-.055,.43),(-.045,.055,.43)),((-.045,.055,.43),(-.045,.055,.40))]: beam(strap,a,b,.018)
    base=asset('beacon_base',(.25,.27,.25),'heavy olive battery base')
    lens=asset('beacon_lens',(1.0,.39,.035),'amber faceted Fresnel lens; emission is scene-controlled')
    cage=asset('beacon_cage',(.12,.14,.14),'protective dark steel guard')
    box(base,(0,0,.07),(.27,.27,.14)); box(base,(.105,0,.13),(.035,.065,.02))
    cylinder(lens,(0,0,.205),.091,.13,rtop=.08)
    cylinder(lens,(0,0,.283),.08,.026,rtop=.045)
    for z in [.158,.18,.202,.224,.246]: ring(lens,(0,0,z),.095-(z-.158)*.07,.075,.008)
    ring(cage,(0,0,.149),.11,.098,.016)
    ring(cage,(0,0,.302),.065,.055,.013)
    for i in range(4):
        a=i*math.pi/2
        beam(cage,(.105*math.cos(a),.105*math.sin(a),.15),(.105*math.cos(a),.105*math.sin(a),.265),.012)
        beam(cage,(.105*math.cos(a),.105*math.sin(a),.265),(.06*math.cos(a),.06*math.sin(a),.303),.012)


def write_obj(name):
    lines=['# Flat triangle vertices, outward face normals, metres.']
    for t in MESH[name]:
        for v in t: lines.append('v '+' '.join(f'{x:.9f}' for x in v))
    for t in MESH[name]:
        n=np.cross(t[1]-t[0],t[2]-t[0]); n/=np.linalg.norm(n)
        lines.append('vn '+' '.join(f'{x:.9f}' for x in n))
    for i in range(len(MESH[name])):
        lines.append('f '+' '.join(f'{3*i+j+1}//{i+1}' for j in range(3)))
    (OUT/(name+'.obj')).write_text('\n'.join(lines)+'\n')

def xml(names,positions=None, ground=False):
    positions=positions or {}
    materials=''.join(f'<material name="mat_{n}" rgba="{" ".join(map(str,COLORS[n]))} 1" specular="0" shininess="0" emission="{.22 if n == "dropped_phone_screen" else .08 if n == "beacon_lens" else 0}"/>' for n in names)
    meshes=''.join(f'<mesh name="{n}" file="{OUT / (n+".obj")}" inertia="shell"/>' for n in names)
    geoms=''.join(f'<geom type="mesh" mesh="{n}" material="mat_{n}" pos="{" ".join(map(str,positions.get(n,(0,0,0))))}" rgba="{" ".join(map(str,COLORS[n]))} 1" contype="0" conaffinity="0" mass="0"/>' for n in names)
    if ground: geoms+='<geom type="plane" size="200 200 .1" rgba=".83 .84 .78 1" contype="0" conaffinity="0" mass="0"/>'
    return f'<mujoco><visual><global offwidth="640" offheight="480"/><quality shadowsize="2048"/><headlight ambient=".45 .45 .45" diffuse=".65 .65 .65" specular="0 0 0"/></visual><asset>{meshes}{materials}</asset><worldbody><light pos="-3 -4 7" diffuse=".8 .8 .8"/>{geoms}</worldbody></mujoco>'

def png(path, arr):
    h,w,_=arr.shape
    def chunk(k,b): return struct.pack('!I',len(b))+k+b+struct.pack('!I',zlib.crc32(k+b)&0xffffffff)
    raw=b''.join(b'\x00'+row.tobytes() for row in arr)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))

def main():
    OUT.mkdir(parents=True,exist_ok=True); make()
    records=[]
    for name in MESH:
        write_obj(name)
        model=mujoco.MjModel.from_xml_string(xml([name])); data=mujoco.MjData(model); mujoco.mj_forward(model,data)
        verts=np.array(model.mesh_vert[:]); world=verts@data.geom_xmat[0].reshape(3,3).T+data.geom_xpos[0]
        actual=np.array([world.min(0),world.max(0)])
        source=np.array(MESH[name]).reshape(-1,3); expected=np.array([source.min(0),source.max(0)])
        assert np.allclose(actual,expected,atol=2e-6), (name,actual,expected)
        assert model.mesh_facenum[0]==len(MESH[name])
        records.append(dict(path=str((OUT/(name+'.obj')).relative_to(ROOT)),material_role=ROLES[name],rgba=[*COLORS[name],1],triangles=len(MESH[name]),mujoco_world_aabb=actual.round(7).tolist(),max_aabb_error=float(np.abs(actual-expected).max())))
    groups=[['van_door_l','van_door_r','van_door_latch'],['cardboard_box_stack','cardboard_tape'],['hand_truck_frame','hand_truck_wheels'],['dropped_phone','dropped_phone_screen'],['coffee_cup','coffee_cup_lid'],['dropped_backpack','dropped_backpack_straps'],['beacon_base','beacon_lens','beacon_cage']]
    sheet=np.full((960,2560,3),225,dtype=np.uint8)
    for i,names in enumerate(groups):
        pos={'van_door_l':(0,.92,0),'van_door_r':(0,-.92,0)} if i==0 else {}
        model=mujoco.MjModel.from_xml_string(xml(names,pos,True)); data=mujoco.MjData(model); mujoco.mj_forward(model,data)
        v=np.concatenate([np.array(MESH[n]).reshape(-1,3)+pos.get(n,(0,0,0)) for n in names]); lo,hi=v.min(0),v.max(0)
        camera=mujoco.MjvCamera(); mujoco.mjv_defaultCamera(camera); camera.lookat[:]=(lo+hi)/2
        camera.distance=float(np.max(hi-lo)*2.25); camera.azimuth=135 if i==0 else 135; camera.elevation=-30
        with mujoco.Renderer(model,height=480,width=640) as renderer:
            renderer.update_scene(data,camera); img=renderer.render().copy()
        y,x=divmod(i,4); sheet[y*480:(y+1)*480,x*640:(x+1)*640]=img
    png(OUT/'contact_sheet.png',sheet)
    manifest=dict(generator='scripts/meshes/build_story_props.py',mujoco_version=mujoco.__version__,units='meters',axes='+X forward, +Y left, +Z up',normal_convention='outward CCW; unique 3 vertices per triangle; one flat vn per face',door_placement={'van_door_l':[-2.56,.92,.45],'van_door_r':[-2.56,-.92,.45],'van_door_latch':[-2.56,0,.45]},door_open_angle_degrees=110,contact_sheet={'path':'assets/cinema_meshes/story_props/contact_sheet.png','tiles_row_major':['open rear doors','parcel stack','hand truck','dropped phone','coffee and popped lid','backpack','construction beacon','blank']},verification='Every OBJ independently compiled with mesh inertia=shell; noncolliding mass=0 geom; mj_forward; transformed compiled vertices checked against source AABB at 2e-6 m tolerance.',assets=records)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for r in records: print(r['path'],r['triangles'],r['mujoco_world_aabb'])
    print('Wrote',OUT/'contact_sheet.png')

if __name__=='__main__': main()
