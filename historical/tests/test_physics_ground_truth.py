"""Physical contacts, persistent pedestrian death and corridor-bounded completion."""
import unittest
import pickle

import mujoco
import numpy as np

from streetcraft.legacy.env import UrbanStreetEnv


class GroundTruthTests(unittest.TestCase):
    def place_pedestrian(self, env, name, x, y):
        body = env.model.body(name).id
        for axis, value in (("x", x), ("y", y)):
            joint = env.model.joint(f"{name}_{axis}").id
            env.data.qpos[env.model.jnt_qposadr[joint]] = value - env.model.body_pos[body, "xyz".index(axis)]
            env.data.qvel[env.model.jnt_dofadr[joint]] = 0.0
        mujoco.mj_forward(env.model, env.data)

    def impact(self, env, vehicle="tailgater", pedestrian="ped_0"):
        env.reset(seed=4000, options={"randomize": False})  # ASSUMPTION: fixed dev seed and canonical actors isolate contact semantics.
        env.traffic.ego.reset_state(env.model, env.data, -60.0, -1.8, 0.0, 0.0)  # ASSUMPTION: keep ego away from NPC contact.
        car = getattr(env.traffic, vehicle)
        car.reset_state(env.model, env.data, 20.0, -1.8, 0.0, 8.0)  # ASSUMPTION: a moving sedan drives the real impact path.
        self.place_pedestrian(env, pedestrian, 22.35, -1.8)  # ASSUMPTION: 0.1 m initial hull overlap guarantees first-substep contact.
        return env.step(np.zeros(2))

    def test_every_building_has_physical_terminal_contact(self):
        env = UrbanStreetEnv()
        try:
            buildings = [i for i in range(env.model.ngeom) if (env.model.geom(i).name or "").startswith("building_")]
            self.assertTrue(buildings)
            for geom in buildings:
                env.reset(seed=4000, options={"randomize": False})  # ASSUMPTION: fixed dev fixture for every existing building.
                x, y, _ = env.model.geom_pos[geom]
                wall_y = y - np.sign(y) * env.model.geom_size[geom, 1]
                car_y = wall_y - np.sign(y) * 0.8  # ASSUMPTION: 0.1 m of the 0.9 m half-width overlaps the wall.
                env.traffic.ego.reset_state(env.model, env.data, x, car_y, 0.0, 0.0)
                mujoco.mj_forward(env.model, env.data)
                _, _, term, trunc, info = env.step(np.zeros(2))
                self.assertTrue(term, env.model.geom(geom).name)
                self.assertFalse(trunc)
                self.assertEqual(info["collision_partner"], "building")
                self.assertLess(np.sign(y) * (info["ego_y"] - car_y), 0.0)  # HARD LIMIT: the physical wall pushes the overlapping hull away from the building.
                self.assertEqual(info["reward_parts"]["terminal"], -8.0)  # HARD LIMIT: ego physical impact receives the existing crash cost.
        finally:
            env.close()

    def test_finish_requires_full_hull_in_lanes_or_open_shoulder(self):
        env = UrbanStreetEnv()
        try:
            for y, yaw, expected in ((-1.8, 0.0, True), (1.4, 0.0, True), (-4.8, 0.0, True),
                                     (10.0, 0.0, False), (2.9, 0.0, False), (-4.8, np.pi / 4, False)):
                env.reset(seed=4000, options={"randomize": False})  # ASSUMPTION: finish placements isolate physical footprint checks.
                env._ever_oob = True  # HARD LIMIT: an earlier soft excursion cannot veto a valid re-entry and finish.
                env.traffic.ego.reset_state(env.model, env.data, env.road.goal_x + 0.1, y, yaw, 0.0)  # ASSUMPTION: front progress and bicycle pass are already satisfied.
                mujoco.mj_forward(env.model, env.data)
                self.assertEqual(env._in_finish_corridor(), expected, (y, yaw))
                _, _, term, _, info = env.step(np.zeros(2))
                self.assertEqual(info["goal_reached"], expected, (y, yaw, info))
                self.assertEqual(term, expected or info["ego_collision"], (y, yaw, info))
                self.assertEqual(info["reward_parts"]["terminal"], 20.0 if expected else -8.0 if info["ego_collision"] else 0.0)  # HARD LIMIT: only an actual corridor finish earns the clear bonus.
        finally:
            env.close()

    def test_ego_pedestrian_impact_penalizes_and_terminates(self):
        env = UrbanStreetEnv()
        try:
            _, _, term, trunc, info = self.impact(env, "ego")
            self.assertTrue(term)
            self.assertFalse(trunc)
            self.assertEqual(info["collision_partner"], "ped_0")
            self.assertEqual(info["reward_parts"]["terminal"], -8.0)  # HARD LIMIT: pedestrian impact uses ego crash semantics.
            self.assertEqual(info["dead_pedestrians"], ["ped_0"])
            self.assertEqual(len(info["ego_pedestrian_impacts"]), 1)  # HARD LIMIT: one event per vehicle-pedestrian pair, not per substep.
            self.assertFalse(info["npc_pedestrian_impacts"])
        finally:
            env.close()

    def test_finish_checks_edges_across_concave_shoulder_end(self):
        env = UrbanStreetEnv()
        try:
            env.reset(seed=4000, options={"randomize": False})  # ASSUMPTION: fixed dev pose isolates the shoulder-end geometry.
            env.traffic.ego.reset_state(env.model, env.data, 89.8, -3.0, np.pi / 4, 0.0)  # ASSUMPTION: all hull corners fit the union, but an edge extends past the open shoulder.
            mujoco.mj_forward(env.model, env.data)
            self.assertFalse(env._in_finish_corridor())
            _, _, term, _, info = env.step(np.zeros(2))
            self.assertFalse(term)
            self.assertFalse(info["goal_reached"])
        finally:
            env.close()

    def test_npc_pedestrian_impacts_do_not_penalize_or_terminate_ego(self):
        env = UrbanStreetEnv()
        try:
            for vehicle, ped in (("tailgater", "ped_0"), ("blocker", "ped_0"), ("tailgater", "sidewalk_ped")):
                _, reward, term, trunc, info = self.impact(env, vehicle, ped)
                self.assertFalse(term)
                self.assertFalse(trunc)
                self.assertFalse(info["ego_collision"])
                self.assertEqual(info["reward_parts"]["terminal"], 0.0)  # HARD LIMIT: NPC impact has no ego crash cost.
                self.assertAlmostEqual(reward, 0.0)  # HARD LIMIT: the isolated stationary ego has no progress, control, lane or speed-window costs yet.
                self.assertEqual(info["dead_pedestrians"], [ped])
                self.assertEqual(info["npc_crash_pairs"], [tuple(sorted((vehicle, ped)))])
                self.assertEqual(info["npc_pedestrian_impacts"][0]["vehicle"], vehicle)
                self.assertFalse(info["ego_pedestrian_impacts"])
        finally:
            env.close()

    def test_death_survives_snapshot_and_reset_isolated_from_original(self):
        env = UrbanStreetEnv(terminate_on_collision=False)
        restored = None
        try:
            self.impact(env)
            restored = pickle.loads(pickle.dumps(env))
            self.assertEqual(restored.traffic.dead_pedestrians, {"ped_0"})
            action = np.array([-1.0, 0.0])
            env.step(action)
            restored.step(action)
            np.testing.assert_array_equal(restored.data.qpos, env.data.qpos)
            restored.reset(seed=4000)
            self.assertFalse(restored.traffic.dead_pedestrians)
            self.assertEqual(env.traffic.dead_pedestrians, {"ped_0"})
            acts = list(env.traffic.pedestrian_controls["ped_0"])
            np.testing.assert_array_equal(env.model.actuator_gainprm[acts], 0.0)
            self.assertTrue(np.any(restored.model.actuator_gainprm[acts] != 0.0))
        finally:
            env.close()
            if restored is not None:
                restored.close()

    def test_death_disables_actuation_persists_and_physically_falls(self):
        env = UrbanStreetEnv(terminate_on_collision=False)
        try:
            self.impact(env)
            acts = list(env.traffic.pedestrian_controls["ped_0"])
            for _ in range(round(6.0 / env.dt)):  # ASSUMPTION: six seconds permits impact knockdown and ground settling.
                _, _, _, _, info = env.step(np.array([-1.0, 0.0]))
            self.assertIn("ped_0", info["dead_pedestrians"])
            events = [event for event in info["npc_pedestrian_impacts"] if event["pedestrian"] == "ped_0"]
            self.assertEqual(len([event for event in events if event["vehicle"] == "tailgater"]), 1)  # HARD LIMIT: continuing hull contact cannot duplicate the first vehicle impact.
            self.assertEqual(sum(event["caused_death"] for event in events), 1)  # HARD LIMIT: later vehicles can contact the corpse but cannot kill it again.
            np.testing.assert_array_equal(env.model.actuator_gainprm[acts], 0.0)
            np.testing.assert_array_equal(env.model.actuator_biasprm[acts], 0.0)
            np.testing.assert_array_equal(env.data.ctrl[acts], 0.0)
            np.testing.assert_array_equal(env.data.actuator_force[acts], 0.0)
            hull = env.model.geom("ped_0_hull").id
            self.assertLess(abs(env.data.geom_xmat[hull].reshape(3, 3)[2, 2]), 0.5)  # ASSUMPTION: at least 60 degrees of tilt demonstrates physical knockdown.
            ground = env.model.geom("road_ground").id
            self.assertTrue(any({int(c.geom1), int(c.geom2)} == {hull, ground} for c in env.data.contact))
            self.assertTrue(np.all(np.isfinite(env.data.qpos)))
            self.assertNotIn(("ped_0", "static"), info["npc_crash_pairs"])
            _, reset = env.reset(seed=4000)
            self.assertFalse(reset["dead_pedestrians"])
            self.assertFalse(reset["npc_pedestrian_impacts"])
            self.assertTrue(np.any(env.model.actuator_gainprm[acts] != 0.0))
        finally:
            env.close()
