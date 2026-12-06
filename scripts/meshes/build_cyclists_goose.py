"""Build flat-shaded cinema props. +X forward, +Y left, +Z up; metres."""
from pathlib import Path
import json
import math
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'assets/cinema_meshes/cyclists_goose'
PARTS = {}


def tri(mesh, a, b, c, center):
    a, b, c, center = map(lambda p: np.asarray(p, dtype=float), (a, b, c, center))
    n = np.cross(b-a, c-a)
    if np.dot((a+b+c)/3-center, n) < 0:
        b, c = c, b
        n = -n
    assert np.linalg.norm(n) > 1e-12
    assert np.dot((a+b+c)/3-center, n) >= -1e-12
    mesh.append(np.array([a, b, c]))


def solid(mesh, rings):
    """Convex ring solid, outward winding checked against its interior center."""
    rings = np.array(rings)
    center = rings.mean(axis=(0, 1))
    count = rings.shape[1]
    for lo, hi in zip(rings[:-1], rings[1:]):
        for i in range(count):
            j = (i+1) % count
            tri(mesh, lo[i], lo[j], hi[j], center)
            tri(mesh, lo[i], hi[j], hi[i], center)
    for ring in (rings[0], rings[-1]):
        cap = ring.mean(axis=0)
        for i in range(count):
            tri(mesh, cap, ring[i], ring[(i+1) % count], center)


def tube(mesh, a, b, r, r2=None, sides=6):
    a, b = np.array(a, float), np.array(b, float)
    d = (b-a)/np.linalg.norm(b-a)
    ref = np.array([0., 1., 0.]) if abs(d[1]) < .9 else np.array([1., 0., 0.])
    u = np.cross(d, ref); u /= np.linalg.norm(u)
    v = np.cross(d, u)
    circle = np.array([math.cos(t)*u+math.sin(t)*v for t in np.arange(sides)*2*np.pi/sides])
    solid(mesh, [a+r*circle, b+(r if r2 is None else r2)*circle])


def ellipsoid(mesh, center, radii, sides=8, levels=4):
    center, radii = np.array(center), np.array(radii)
    rings = []
    for phi in np.linspace(-np.pi/2, np.pi/2, levels+1)[1:-1]:
        rings.append([center+radii*np.array([np.cos(phi)*np.cos(t), np.cos(phi)*np.sin(t), np.sin(phi)]) for t in np.arange(sides)*2*np.pi/sides])
    for lo, hi in zip(rings[:-1], rings[1:]):
        for i in range(sides):
            j = (i+1)%sides
            tri(mesh, lo[i], lo[j], hi[j], center)
            tri(mesh, lo[i], hi[j], hi[i], center)
    for ring, sign in ((rings[0], -1), (rings[-1], 1)):
        pole = center + [0, 0, sign*radii[2]]
        for i in range(sides):
            tri(mesh, pole, ring[i], ring[(i+1)%sides], center)


def prism(mesh, outline, bottom, top):
    solid(mesh, [[[x,y,bottom] for x,y in outline], [[x,y,top] for x,y in outline]])


def hoop(mesh, radius, radial, width, sides=20, cross=6):
    # Each surface normal is tested against the local tube center, not the axle.
    for i in range(sides):
        ts = [2*np.pi*i/sides, 2*np.pi*(i+1)/sides]
        rings = []
        for t in ts:
            rings.append([[(radius+radial*np.cos(p))*np.cos(t), width*np.sin(p), (radius+radial*np.cos(p))*np.sin(t)] for p in np.arange(cross)*2*np.pi/cross])
        center = np.mean([[radius*np.cos(t), 0, radius*np.sin(t)] for t in ts], axis=0)
        for j in range(cross):
            k=(j+1)%cross
            tri(mesh, rings[0][j], rings[1][j], rings[1][k], center)
            tri(mesh, rings[0][j], rings[1][k], rings[0][k], center)


def part(name):
    mesh=[]; PARTS[name]=mesh; return mesh


def build():
    m=part('bike_frame')
    bb=(0,0,.35); seat=(-.14,0,.76); head=(.44,0,.76)
    for a,b in [(bb,seat),(seat,head),(head,bb),(seat,(-.17,0,.88)),((.44,0,.70),(.44,0,.83)),((.44,0,.81),(.42,0,.88))]:
        tube(m,a,b,.023)
    for y in [-.05,.05]:
        rear=(-.56,y,.34)
        for a,b in [(bb,rear),(seat,rear),((.44,0,.78),(.56,y,.34))]: tube(m,a,b,.017)
    for sign in [-1,1]:
        tube(m,(.42,0,.88),(.45,sign*.16,.90),.014)
        tube(m,(.45,sign*.16,.90),(.42,sign*.26,.88),.014)
    m=part('bike_trim')
    prism(m,[(-.29,-.085),(-.17,-.09),(-.055,-.035),(-.045,.035),(-.17,.09),(-.29,.085)],.875,.905)
    for s in [-1,1]:
        tube(m,(.435,s*.19,.89),(.42,s*.26,.88),.022)
        tube(m,(0,s*.055,.35),(.10*s,s*.055,.27),.015)
        tube(m,(.10*s,s*.035,.27),(.10*s,s*.12,.27),.023)
    tube(m,(0,-.045,.35),(0,-.060,.35),.083,sides=12)
    prism(m,[(-.31,-.045),(-.285,-.045),(-.285,.045),(-.31,.045)],.80,.85)
    m=part('bike_tire'); hoop(m,.308,.032,.032,cross=8)
    m=part('bike_rim'); hoop(m,.267,.013,.013,cross=6)
    tube(m,(0,-.055,0),(0,.055,0),.039,sides=10)
    for t in np.arange(6)*2*np.pi/6:
        tube(m,(.032*np.cos(t),0,.032*np.sin(t)),(.26*np.cos(t),0,.26*np.sin(t)),.009,sides=4)
    m=part('cyclist_torso')
    solid(m,[[(-.24,-.12,.90),(-.06,-.12,.90),(-.06,.12,.90),(-.24,.12,.90)],[(.035,-.17,1.34),(.23,-.17,1.38),(.23,.17,1.38),(.035,.17,1.34)]])
    for s in [-1,1]:
        shoulder=(.14,s*.16,1.32); elbow=(.29,s*.21,1.08); hand=(.42,s*.23,.89)
        tube(m,shoulder,elbow,.065,.048,sides=7)
        ellipsoid(m,elbow,(.05,.05,.055))
        tube(m,elbow,hand,.043,.031,sides=7)
        ellipsoid(m,hand,(.042,.033,.038))
    tube(m,(.17,0,1.36),(.20,0,1.47),.055)
    m=part('cyclist_head'); ellipsoid(m,(.20,0,1.54),(.089,.075,.11),levels=6)
    ellipsoid(m,(.282,0,1.535),(.026,.028,.029))
    m=part('cyclist_helmet')
    # Separate raised longitudinal ribs leave real silhouette gaps for vents.
    for y in [-.078,-.039,0,.039,.078]:
        solid(m,[[(-.015,y-.012,1.57),(.30,y-.012,1.57),(.30,y+.012,1.57),(-.015,y+.012,1.57)],[(.06,y-.010,1.66),(.25,y-.010,1.68),(.25,y+.010,1.68),(.06,y+.010,1.66)]])
    tube(m,(.04,-.086,1.585),(.04,.086,1.585),.016)
    prism(m,[(.24,-.097),(.34,-.085),(.355,0),(.34,.085),(.24,.097)],1.575,1.598)
    m=part('cyclist_leg')
    # HARD LIMIT: animated pivot needs exact local z extent; drop when: requirement changes.
    solid(m,[[(-.046,-.048,-.23),(.046,-.048,-.23),(.046,.048,-.23),(-.046,.048,-.23)],[(.005,-.058,0),(.115,-.058,0),(.115,.058,0),(.005,.058,0)],[(-.055,-.065,.23),(.055,-.065,.23),(.055,.065,.23),(-.055,.065,.23)]])
    m=part('goose_body')
    # Pear body has explicit cardinal extents and broad back for the overhead silhouette.
    solid(m,[[(-.22,-.065,.16),(.09,-.065,.16),(.15,0,.16),(.09,.065,.16),(-.22,.065,.16),(-.29,0,.16)], [(-.23,-.15,.29),(.11,-.12,.29),(.20,0,.29),(.11,.12,.29),(-.23,.15,.29),(-.32,0,.29)],[(-.21,-.09,.42),(.08,-.075,.42),(.13,0,.42),(.08,.075,.42),(-.21,.09,.42),(-.27,0,.42)]])
    for y in [-.06,0,.06]:
        solid(m,[[(-.23,y-.033,.30),(-.22,y+.033,.30),(-.30,y+.035,.35),(-.31,y-.035,.35)],[(-.37,y-.023,.43),(-.35,y+.023,.44),(-.38,y+.017,.47),(-.39,y-.017,.46)]])
    # Sweeping S: broad base, slender upright shaft, forward-curled crown.
    centers=[(.135,0,.34),(.192,0,.43),(.183,0,.53),(.161,0,.61),(.184,0,.685),(.218,0,.716)]
    radii=[.057,.054,.041,.037,.043,.048]
    neck_rings = [np.array(c)+np.array([[r*np.cos(t),r*np.sin(t),0] for t in np.arange(8)*2*np.pi/8]) for c,r in zip(centers,radii)]
    for lower,upper in zip(neck_rings[:-1],neck_rings[1:]):
        solid(m,[lower,upper])
    ellipsoid(m,(.21,0,.725),(.07,.057,.065),sides=10,levels=6)
    m=part('goose_beak')
    solid(m,[[ (.26,-.045,.697),(.45,-.041,.687),(.45,.041,.687),(.26,.045,.697)],[(.26,-.052,.730),(.43,-.045,.711),(.43,.045,.711),(.26,.052,.730)]])
    solid(m,[[ (.27,-.044,.680),(.445,-.037,.665),(.445,.037,.665),(.27,.044,.680)],[(.27,-.045,.693),(.448,-.039,.683),(.448,.039,.683),(.27,.045,.693)]])
    for s,label in [(1,'l'),(-1,'r')]:
        m=part('goose_wing_'+label)
        # Layered convex feather shields retain the separate wing animation mesh.
        ellipsoid(m,(-.045,s*.133,.319),(.205,.037,.082),sides=8,levels=4)
        for i in range(3):
            ellipsoid(m,(-.16+i*.035,s*(.139+i*.006),.288+i*.016),(.095,.021,.028),sides=6,levels=4)
    m=part('goose_eyes')
    for s in [-1,1]: ellipsoid(m,(.23,s*.058,.74),(.012,.010,.012),sides=8,levels=4)
    m=part('goose_leg'); tube(m,(0,0,-.09),(0,0,.09),.016,sides=6)
    m=part('goose_foot')
    # Three individually capped toe wedges form the webbed, scalloped paddle outline.
    prism(m,[(-.06,-.022),(.065,-.055),(.09,-.041),(.077,-.016),(.09,0),(.077,.016),(.09,.041),(.065,.055),(-.06,.022)],-.014,.014)


def write_mesh(name, triangles):
    lines=['# Flat triangle soup; metres, +X forward, +Y left, +Z up.']
    for t in triangles:
        lines += ['v '+ ' '.join(f'{v:.9f}' for v in p) for p in t]
    for t in triangles:
        n=np.cross(t[1]-t[0],t[2]-t[0]); n/=np.linalg.norm(n)
        lines.append('vn '+' '.join(f'{v:.9f}' for v in n))
    for i in range(len(triangles)):
        lines.append('f '+' '.join(f'{3*i+j+1}//{i+1}' for j in range(3)))
    (OUT/(name+'.obj')).write_text('\n'.join(lines)+'\n')


def verify():
    report={}
    for path in sorted(OUT.glob('*.obj')):
        model=mujoco.MjModel.from_xml_string(f'<mujoco><asset><mesh name="asset" file="{path}" inertia="shell"/></asset><worldbody><geom type="mesh" mesh="asset" contype="0" conaffinity="0" mass="0"/></worldbody></mujoco>')
        data=mujoco.MjData(model); mujoco.mj_forward(model,data)
        vertices=model.mesh_vert[model.mesh_vertadr[0]:model.mesh_vertadr[0]+model.mesh_vertnum[0]]
        world=vertices@data.geom_xmat[0].reshape(3,3).T+data.geom_xpos[0]
        actual=np.array([world.min(axis=0),world.max(axis=0)])
        source=np.array(PARTS[path.stem]).reshape(-1,3)
        expected=np.array([source.min(axis=0),source.max(axis=0)])
        np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=0)
        text=path.read_text().splitlines()
        assert sum(line.startswith('v ') for line in text)==3*len(PARTS[path.stem])
        assert sum(line.startswith('vn ') for line in text)==len(PARTS[path.stem])
        assert np.isfinite(world).all()
        report[path.name]={'triangles':len(PARTS[path.stem]),'world_aabb_m':actual.round(6).tolist(),'verified':True}
    # HARD LIMIT: local animated extents; drop when: requirement changes.
    for name,zlo,zhi in [('cyclist_leg.obj',-.23,.23),('goose_leg.obj',-.09,.09),('goose_foot.obj',-.014,.014)]:
        assert abs(report[name]['world_aabb_m'][0][2]-zlo)<2e-6
        assert abs(report[name]['world_aabb_m'][1][2]-zhi)<2e-6
    (OUT/'verification.json').write_text(json.dumps({'mujoco_version':mujoco.__version__,'assets':report},indent=2)+'\n')
    print(json.dumps(report,indent=2))
    print(f'PASS: {len(report)} OBJ assets compiled; mj_forward and world AABB checks passed.')


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    build()
    for name,mesh in PARTS.items(): write_mesh(name,mesh)
    verify()


def preview():
    """Save raw MuJoCo overhead and low-angle frames for visual inspection."""
    import struct
    import zlib
    def png(path, rgb):
        h,w,_=rgb.shape
        def chunk(kind,payload):
            return struct.pack('!I',len(payload))+kind+payload+struct.pack('!I',zlib.crc32(kind+payload)&0xffffffff)
        raw=b''.join(b'\x00'+row.tobytes() for row in rgb)
        path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))
    assets=''.join(f'<mesh name="{name}" file="{OUT/name}.obj" inertia="shell"/>' for name in PARTS)
    def geom(name,pos=(0,0,0),color='.95 .95 .91 1',quat=None):
        q='' if quat is None else f' quat="{quat}"'
        return f'<geom type="mesh" mesh="{name}" pos="{" ".join(map(str,pos))}" rgba="{color}" mass="0" contype="0" conaffinity="0"{q}/>'
    for subject in ['goose','cyclist']:
        if subject=='goose':
            geoms=''.join(geom(n,color='.95 .95 .91 1' if n not in ['goose_beak','goose_eyes'] else ('1 .34 .025 1' if n=='goose_beak' else '.018 .022 .025 1')) for n in ['goose_body','goose_wing_l','goose_wing_r','goose_beak','goose_eyes'])
            for y in [-.075,.075]:
                geoms+=geom('goose_leg',(-.025,y,.105),'1 .34 .025 1')+geom('goose_foot',(.005,y,.014),'1 .34 .025 1')
            distance=1.9; look=[.03,0,.36]
        else:
            colors={'bike_frame':'.04 .55 .54 1','bike_trim':'.035 .04 .05 1','cyclist_torso':'.95 .20 .08 1','cyclist_head':'.73 .43 .27 1','cyclist_helmet':'.99 .71 .11 1'}
            geoms=''.join(geom(n,color=c) for n,c in colors.items())
            for x in [-.56,.56]:
                geoms+=geom('bike_tire',(x,0,.34),'.025 .03 .04 1')+geom('bike_rim',(x,0,.34),'.68 .73 .77 1')
            for s in [-1,1]: geoms+=geom('cyclist_leg',(-.08,s*.10,.67),'.07 .11 .17 1')
            distance=3.4; look=[0,0,.8]
        xml=f'<mujoco><visual><global offwidth="900" offheight="700"/><quality shadowsize="2048"/></visual><asset>{assets}</asset><worldbody><light pos="1 -2 5" diffuse=".8 .8 .8" ambient=".4 .4 .4"/><light pos="-2 3 4" diffuse=".5 .5 .5" castshadow="false"/><geom type="plane" size="20 20 .1" rgba=".25 .34 .31 1"/>{geoms}</worldbody></mujoco>'
        model=mujoco.MjModel.from_xml_string(xml); data=mujoco.MjData(model); mujoco.mj_forward(model,data)
        with mujoco.Renderer(model,height=700,width=900) as renderer:
            for label,elev in [('overhead',-85),('driver',-12)]:
                camera=mujoco.MjvCamera(); camera.lookat[:]=look; camera.distance=distance; camera.azimuth=120; camera.elevation=elev
                renderer.update_scene(data,camera)
                png(OUT/f'{subject}_{label}.png',renderer.render())


if __name__=='__main__':
    preview()
