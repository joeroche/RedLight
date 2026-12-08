"""Verify public replay geometry, view semantics, projection and encoded delivery."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import warnings
import wave

import mujoco as mj
import numpy as np

from streetcraft.cinema_v2p1 import (BEATS, ROOT_OUT, Recording, Replay, Projection, category,
                                     load_ghosts, provenance_label, render, view_from, mat, Ghost, terminal_time, montage_batches, timeline)
from streetcraft.cinema_v2p1_scene import build_cinema_v2p1_scene_xml
from streetcraft.v2p1_scene import build_v2p1_scene_xml


class CinemaContract(unittest.TestCase):
    def test_all_meshes_physics_and_no_compile_warnings(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            m = mj.MjModel.from_xml_string(build_cinema_v2p1_scene_xml())
            d = mj.MjData(m)
            mj.mj_forward(m,d)
        self.assertEqual(caught, [])
        self.assertFalse(np.any(d.warning.number))
        self.assertEqual(m.nmesh,109)
        self.assertEqual(set(m.geom_dataid[m.geom_type == mj.mjtGeom.mjGEOM_MESH]),set(range(109)))
        base = mj.MjModel.from_xml_string(build_v2p1_scene_xml())
        for field in ('nq','nv','nbody','njnt'):
            self.assertEqual(getattr(m,field),getattr(base,field))
        for field in ('jnt_type','jnt_qposadr','jnt_dofadr','body_parentid','body_pos','body_quat',
                      'jnt_axis','jnt_pos','body_mass','body_inertia','body_ipos'):
            np.testing.assert_allclose(getattr(m,field), getattr(base,field), atol=1e-9)
        for i in range(base.ngeom):
            name = base.geom(i).name
            if name and name.endswith('_hull'):
                g = m.geom(name)
                self.assertEqual(g.rgba[3],0)
                for field in ('contype','conaffinity','pos','size','friction'):
                    np.testing.assert_allclose(getattr(g,field),getattr(base.geom(i),field))

    def test_projected_world_points_against_rendered_segmentation(self):
        model = mj.MjModel.from_xml_string("""<mujoco><visual><global fovy="54"/></visual>
          <worldbody><body name="target" pos=".25 -.15 .21"><geom name="point" type="sphere" size=".025"/>
          </body><body name="block" pos="-.31 .14 .36" euler="0 0 24">
          <geom name="box" type="box" size=".13 .08 .09"/><geom name="corner" pos=".13 -.08 .09"
          type="sphere" size=".025"/></body></worldbody></mujoco>""")
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        for w,h in [(320,180),(384,256)]:
            with mj.Renderer(model,height=h,width=w) as r:
                r.enable_segmentation_rendering()
                r.update_scene(data,camera=view_from(np.array([1.3,-2.,1.2]),np.array([0.,0.,.2])))
                img = r.render()
                project = Projection(r.scene,w,h)
                box = model.geom('box')
                corner = data.geom_xpos[box.id] + data.geom_xmat[box.id].reshape(3,3) @ (box.size*[1,-1,1])
                for name, pt in [('point',data.body('target').xpos),('corner',corner)]:
                    j = model.geom(name).id
                    y,x = np.nonzero((img[:,:,0] == j) & (img[:,:,1] == mj.mjtObj.mjOBJ_GEOM))
                    self.assertGreater(len(x),2)
                    self.assertLess(np.linalg.norm(project(pt)-[x.mean(),y.mean()]),2.)

    def test_terminal_time_contact_and_sustained_stall(self):
        t = np.arange(0, 5, .01)
        pos = np.column_stack([np.minimum(t, 2), t*0, t*0])
        quat = np.tile([1.,0,0,0], (len(t),1))
        g = Ghost(t,pos,quat,'crash','SCRIPTED REFERENCE',1.3)
        self.assertEqual(terminal_time(g),1.3)
        g.outcome = 'near_miss'
        self.assertGreaterEqual(terminal_time(g),2.)
        self.assertLess(terminal_time(g),2.6)

    def test_rotated_counterfactual_cars_do_not_overlap(self):
        from streetcraft.cinema_v2p1 import car_models_overlap
        theta=np.pi/4
        a=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]])
        b=a.T
        self.assertTrue(car_models_overlap(np.zeros(3),a,np.array([4.,0.,0.]),b))
        self.assertFalse(car_models_overlap(np.zeros(3),a,np.array([8.,0.,0.]),b))

    def test_provenance(self):
        self.assertEqual(provenance_label(dict(kind='scripted_reference')),'SCRIPTED REFERENCE')
        self.assertEqual(provenance_label(dict(kind='checkpoint',checkpoint_sha256='fe12'*16)),
                         'LEARNED CHECKPOINT (fe12fe12fe)')
        with self.assertRaises(ValueError):
            provenance_label(dict(kind='unspecified'))

    def test_short_failed_rollout_can_replay_without_an_opener_timeline(self):
        hero=ROOT_OUT/'rollouts/hero.npz'
        if not hero.is_file():self.skipTest('Public hero archive not generated')
        with tempfile.TemporaryDirectory(dir=ROOT_OUT) as folder:
            with np.load(hero,allow_pickle=False) as archive:
                count=len(archive['time_hi'])
                data={key:(archive[key][:2] if archive[key].ndim and len(archive[key])==count else archive[key])for key in archive.files}
            path=Path(folder)/'short.npz';np.savez(path,**data)
            with self.assertRaisesRegex(ValueError,'too short'):Recording(path)
            recording=Recording(path,require_opener=False)
            self.assertEqual(recording.index(999),1)

    def test_outcome_archive_categories(self):
        ROOT_OUT.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=ROOT_OUT) as folder:
            for i,(outcome,harm,dist,expected) in enumerate([
                    ('goal_reached',1,.9,'crash'), ('collision',0,.9,'crash'),
                    ('goal_reached',0,.349,'near_miss'), ('timeout',0,1.4,'near_miss'),
                    ('goal_reached',0,.35,'clean')]):
                meta = dict(outcome=outcome,ego_harm=harm,min_clearance_m=dist,
                            controller_provenance=dict(kind='scripted_reference'))
                self.assertEqual(category(meta),expected)
                np.savez(Path(folder)/f'{i}.npz',time_hi=[0.,.002],ego_pos=np.zeros((2,3)),
                         ego_quat=np.tile([1.,0.,0.,0.],(2,1)), metadata_json=json.dumps(meta))
            self.assertEqual([g.outcome for g in load_ghosts(folder)],
                             ['crash','crash','near_miss','near_miss','clean'])

    def test_zero_harm_ball_touch_does_not_remove_a_car(self):
        with tempfile.TemporaryDirectory(dir=ROOT_OUT) as folder:
            meta=dict(outcome='goal_reached',ego_harm=0.,min_clearance_m=1.,
                      controller_provenance=dict(kind='scripted_reference'))
            path=Path(folder)/'ball-touch.npz'
            np.savez(path,time_hi=[0.,.002],ego_pos=np.zeros((2,3)),
                ego_quat=np.tile([1.,0.,0.,0.],(2,1)),metadata_json=json.dumps(meta),
                ego_contact_offsets=[0,1,1],ego_contact_harm=[0.])
            self.assertIsNone(load_ghosts(folder)[0].impact_t)
            # A real charged impact retains the original first-impact disappearance.
            np.savez(path,time_hi=[0.,.002],ego_pos=np.zeros((2,3)),
                ego_quat=np.tile([1.,0.,0.,0.],(2,1)),metadata_json=json.dumps(meta),
                ego_contact_offsets=[0,1,1],ego_contact_harm=[5.])
            self.assertEqual(load_ghosts(folder)[0].impact_t,0.)


@unittest.skipUnless((ROOT_OUT/'rollouts/rollouts_manifest.json').is_file(),
                     'Public opener capture is generated separately')
class PublicOpener(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr = Recording(ROOT_OUT/'rollouts/hero.npz')
        cls.rp = Replay(cls.tr, 320,180)

    @classmethod
    def tearDownClass(cls):
        cls.rp.r.close()

    def test_montage_tiers_reset_and_solo_contract(self):
        batches = montage_batches(self.tr,load_ghosts(ROOT_OUT/'rollouts/ghosts'))
        plan = timeline(self.tr,60,batches=batches)
        self.assertEqual([b['label'] for b in batches], ['GEN 01','GEN 12','GEN 45','GEN 120','SOLO HERO'])
        self.assertTrue(18 <= plan['frame_counts'][4]/60 <= 24)
        self.assertGreaterEqual(len(batches[0]['ghosts']),12)
        self.assertTrue(all(g.outcome == 'clean' for g in batches[3]['ghosts']))
        self.assertFalse(batches[-1]['ghosts'])
        self.assertEqual(batches[-1]['rate'],1.)
        for batch in batches[:3]:
            self.assertEqual(batch['source_end'],max(terminal_time(g) for g in batch['ghosts']))
        self.assertEqual(len([e for e in plan['events'] if e['name']=='batch_reset']),3)
        self.assertTrue(all(b['provenance']=='SCRIPTED TRAINING MONTAGE' for b in batches[:4]))
        with self.assertRaisesRegex(ValueError,'exactly four'):
            montage_batches(self.tr,[],[ROOT_OUT/'rollouts/ghosts'])

    def test_all_descendants_hidden_and_restored(self):
        i = self.tr.index(3.52)
        mask = self.tr.actor_present[i].copy()
        try:
            self.tr.actor_present[i] = False
            self.rp.pose(i)
            for ids in self.rp.actor_geoms:
                self.assertTrue(np.all(self.rp.m.geom_rgba[ids,3]==0))
            self.tr.actor_present[i] = True
            self.rp.pose(i)
            for ids in self.rp.actor_geoms:
                self.assertTrue(np.any(self.rp.m.geom_rgba[ids,3]>0))
        finally:
            self.tr.actor_present[i] = mask

    def test_dad_and_child_meshes_fit_the_roadside_shot(self):
        rp = self.rp
        m,d = rp.m,rp.d
        for t in np.linspace(3.15,4.20,25):
            rp.frame(1,t)
            project = Projection(rp.r.scene,rp.width,rp.height)
            # Beat 1 uses first-person Dad POV (dad_geoms hidden); kid_0 and kid_1 remain framed in yard catch-play.
            for name in ('kid_0','kid_1'):
                for gid in rp.actor_geoms[list(self.tr.actor_ids).index(name)]:
                    if m.geom_type[gid] != mj.mjtGeom.mjGEOM_MESH:
                        continue
                    mid = m.geom_dataid[gid]
                    start = m.mesh_vertadr[mid]
                    verts = m.mesh_vert[start:start+m.mesh_vertnum[mid]]
                    uv = project(verts @ d.geom_xmat[gid].reshape(3,3).T + d.geom_xpos[gid])
                    self.assertTrue(np.all((uv >= 0) & (uv < [rp.width,rp.height])))

    def test_cockpit_outdoor_center_hood_and_pillar(self):
        rp = self.rp
        np.testing.assert_allclose(rp.m.camera('driver_pov').pos,[.70,.27,.65])
        ego = rp.m.body('ego').id
        shell = np.flatnonzero(rp.m.geom_bodyid == ego)
        for t in (2.4,3.52,4.4,5.05,7.18):
            rgb = np.asarray(rp.frame(2,t))
            self.assertGreater(np.std(rgb[48:105,90:235]),10)
            rp.r.enable_segmentation_rendering()
            try:
                seg = rp.r.render()[:,:,0]
            finally:
                rp.r.disable_segmentation_rendering()
            self.assertFalse(np.isin(seg[43:108,83:237],shell).any())
            self.assertIn(rp.m.geom('ego__ego_chassis').id,seg[-36:])
            self.assertIn(rp.m.geom('ego__ego_interior').id,seg[:, :80])
            self.assertNotIn(rp.m.geom('ego__ego_glass').id,seg)

    def test_limb_and_wheel_channels_agree_through_the_swerve(self):
        rp, tr = self.rp,self.tr
        for t in np.arange(3.15,5.4,.037):
            i = tr.index(t)
            rp.pose(i)
            np.testing.assert_allclose(rp.d.xpos[rp.limb_ids],tr.vru_limb_poses[i,:,:3],atol=2e-6)
            np.testing.assert_array_equal(tr.ego_wheel_angles[i],tr.qpos_hi[i,rp.wheel_q].astype(np.float32))
            np.testing.assert_array_equal(tr.ego_steer_angles[i],tr.qpos_hi[i,rp.steer_q].astype(np.float32))

    def test_mesh_joint_attachment_through_articulation(self):
        rp, tr = self.rp,self.tr
        for t in (2.2,3.52,3.688,4.35,5.052,5.35):
            rp.pose(tr.index(t))
            poses = {}
            for owner, mesh, gid, limb, attach, family in rp.limb_mounts:
                if not rp.m.geom_rgba[gid,3]:
                    continue
                parent = owner,attach['parent']
                if parent not in poses:
                    torso = rp.m.geom(owner+'__'+family+'_torso').id
                    mid = rp.m.geom_dataid[torso]
                    axes = rp.d.geom_xmat[torso].reshape(3,3) @ mat(rp.m.mesh_quat[mid]).T
                    poses[parent] = (rp.d.geom_xpos[torso] - axes @ rp.m.mesh_pos[mid], axes)
                mid = rp.m.geom_dataid[gid]
                axes = rp.d.geom_xmat[gid].reshape(3,3) @ mat(rp.m.mesh_quat[mid]).T
                pivot = rp.d.geom_xpos[gid] - axes @ rp.m.mesh_pos[mid]
                origin, parent_axes = poses[parent]
                np.testing.assert_allclose(pivot,origin + parent_axes @ attach['pos'],atol=1e-7)
                poses[owner,mesh] = (pivot,axes)

    def test_smoke_master_and_five_independent_audio_streams(self):
        ghosts = load_ghosts(ROOT_OUT/'rollouts/ghosts')
        self.rp.frame(5, 4.8, ghosts[:5])
        sc = self.rp.r.scene
        ghost_meshes = sum(1 for k in range(sc.ngeom)
                           if sc.geoms[k].type == mj.mjtGeom.mjGEOM_MESH
                           and sc.geoms[k].category == mj.mjtCatBit.mjCAT_DECOR)
        self.assertEqual(ghost_meshes, 0)  # Every selected run has already impacted and must disappear.
        self.rp.frame(5, .2, ghosts[:5])
        sc = self.rp.r.scene
        painted = [sc.geoms[k] for k in range(sc.ngeom)
                   if sc.geoms[k].type == mj.mjtGeom.mjGEOM_MESH
                   and sc.geoms[k].category == mj.mjtCatBit.mjCAT_DECOR]
        self.assertGreaterEqual(len(painted), 6)
        self.assertTrue(all(abs(float(g.rgba[3])-1.) < 1e-6 for g in painted))
        with tempfile.TemporaryDirectory(dir=ROOT_OUT) as folder:
            out = Path(folder)
            render(ROOT_OUT/'rollouts/hero.npz',ROOT_OUT/'rollouts/ghosts',out,
                   fps=10,width=320,height=180,smoke=True)
            for name in (*BEATS,'master_opener_1080p60','cold_open_logo_1080p60','cold_open_pov_1080p60'):
                probe = subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(out/(name+'.mp4'))])
                video, sound = json.loads(probe)['streams']
                self.assertEqual((video['codec_name'],video['width'],video['height'],video['r_frame_rate']),
                                 ('h264',320,180,'10/1'))
                self.assertEqual((sound['codec_name'],sound['channels'],sound['sample_rate']),('aac',1,'48000'))
                self.assertAlmostEqual(float(video['duration']),float(sound['duration']),places=2)
            with wave.open(str(out/'audio_mix.wav')) as wav:
                self.assertEqual((wav.getframerate(),wav.getnchannels()),(48000,1))
                self.assertEqual(wav.getnframes(),100800)

