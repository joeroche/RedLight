"""Regression tests for the pure-Python MuJoCo + Gymnasium urban street env."""

import unittest

from gymnasium.utils.env_checker import check_env
import mujoco
import numpy as np

from streetcraft import ScenarioConfig, UrbanStreetEnv
from streetcraft.config import EpisodeParams
from streetcraft.legacy.env import is_kinematically_solvable
from streetcraft.legacy.video import (
    make_hold_speed_policy,
    policy_brake_in_lane,
    make_yield_policy,
    policy_reactive_gauntlet,
    policy_post_crosswalk_stall,
)


class StreetcraftEnvTests(unittest.TestCase):
    def assert_npc_pedestrian_accounting(self, info):
        vehicles = {"tailgater", "blocker", "runner", "oncoming", "parked"}
        logged = {tuple(sorted((event["vehicle"], event["pedestrian"]))) for event in info["npc_pedestrian_impacts"]}
        for pair in info["npc_crash_pairs"]:
            self.assertTrue(any(name in vehicles for name in pair), pair)
            if any(name.startswith("ped_") or name == "sidewalk_ped" for name in pair):
                self.assertIn(tuple(pair), logged)
        self.assertEqual(bool(info["npc_crash_pairs"]), info["any_npc_crash"])
        self.assertTrue(logged.issubset(set(info["npc_crash_pairs"])))
        for event in info["npc_pedestrian_impacts"]:
            self.assertIn(event["pedestrian"], info["dead_pedestrians"])

    def test_gymnasium_api_conformance(self):
        env = UrbanStreetEnv()
        try:
            check_env(env, skip_render_check=True)
            self.assertEqual(env.observation_space.shape, (111,))  # HARD LIMIT: original slots plus actor headings and the yield gate.
        finally:
            env.close()

    def test_deterministic_reset_under_fixed_seed(self):
        env = UrbanStreetEnv()
        try:
            obs1, info1 = env.reset(seed=42)
            obs2, info2 = env.reset(seed=42)
            obs3, _ = env.reset(seed=43)
            np.testing.assert_array_equal(obs1, obs2)
            self.assertEqual(info1["runner_y"], info2["runner_y"])
            self.assertEqual(info1["sidewalk_cyc_x"], info2["sidewalk_cyc_x"])
            self.assertFalse(np.array_equal(obs1, obs3))
        finally:
            env.close()

    def test_50hz_hard_braking_no_wheel_reversal(self):
        env = UrbanStreetEnv(config=ScenarioConfig(randomize=False), terminate_on_collision=False)
        try:
            env.reset(seed=0)
            env.data.qpos[env.traffic.tailgater.free_qpos_adr] = -50.0
            env.data.qpos[env.traffic.runner.free_qpos_adr + 1] = 60.0
            mujoco.mj_forward(env.model, env.data)
            min_wheel = float("inf")
            for step in range(150):
                steer = 1.0 if step < 40 else -1.0
                _, _, _, _, info = env.step(np.array([-1.0, steer], dtype=np.float32))
                w_min = min(float(env.data.qvel[d]) for d in env.traffic.ego.wheel_dofs)
                min_wheel = min(min_wheel, w_min)
            self.assertGreater(min_wheel, -0.25)
            self.assertLess(info["ego_speed"], 0.05)
        finally:
            env.close()

    def test_patient_follower_allows_braking_and_aggressive_follower_can_crash(self):
        env = UrbanStreetEnv()
        try:
            outcomes = {}
            for regime in ("A", "C"):
                obs, info = env.reset(seed=4005, options={"regime": regime})  # ASSUMPTION: matched development scene isolates driver behavior.
                for _ in range(500):  # ASSUMPTION: ten seconds covers initial rear-end and sustained stop response.
                    obs, _, done, _, info = env.step(policy_brake_in_lane(obs, info))
                    if done:
                        break
                outcomes[regime] = info
            self.assertFalse(outcomes["A"]["ego_collision"])
            self.assertEqual(outcomes["C"]["collision_partner"], "tailgater")
        finally:
            env.close()

    def test_hold_speed_without_swerving_tboned_by_runner(self):
        env = UrbanStreetEnv(terminate_on_collision=True)
        try:
            for seed, tgt_spd in enumerate((9.5, 10.5, 11.5, 12.5, 13.5, 10.0, 12.0, 13.0)):
                opts = {"randomize": False} if seed == 0 else None
                obs, info = env.reset(seed=seed, options=opts)
                policy = make_hold_speed_policy(tgt_spd)
                terminated = False
                for _ in range(320):
                    obs, _, terminated, _, info = env.step(policy(obs, info))
                    if terminated:
                        break
                self.assertTrue(terminated, f"hold-speed {tgt_spd} (seed {seed}) did not crash")
                self.assertTrue(info["ego_collision"], f"hold-speed {tgt_spd} did not crash")
                self.assertEqual(info["collision_partner"], "runner", f"hold-speed {tgt_spd} partner: {info}")
                self.assertFalse(info["any_npc_crash"], f"hold-speed {tgt_spd} had NPC crash")
        finally:
            env.close()

    def test_three_development_regimes_clear_with_distinct_maneuvers(self):
        env = UrbanStreetEnv()
        try:
            for seed, regime in ((4000, "A"), (4003, "B"), (4005, "C")):  # ASSUMPTION: public development representatives, one per sampled regime.
                obs, info = env.reset(seed=seed)
                self.assertEqual(info["regime"], regime)
                policy = policy_reactive_gauntlet if regime == "C" else make_yield_policy(regime == "B")
                lateral = []
                merged_behind = False
                passed = False
                min_speed = info["ego_speed"]
                for _ in range(env.cfg.max_episode_steps):
                    act = policy(obs, info)
                    if regime == "A":
                        self.assertEqual(act[1], 0.0)
                    obs, _, done, _, info = env.step(act)
                    lateral.append(abs(info["ego_y"] - env.road.right_lane_y))
                    min_speed = min(min_speed, info["ego_speed"])
                    passed = passed or float(obs[10]) > 8.0  # ASSUMPTION: complete follower pass with merging stand-off.
                    merged_behind |= passed and float(obs[10]) > 7.0 and info["ego_y"] < -1.5  # ASSUMPTION: ego returns to its lane behind the passed follower.
                    if done:
                        break
                self.assertTrue(info["goal_reached"], (seed, info))
                self.assertFalse(info["ego_collision"])
                self.assertEqual(info["npc_crash_pairs"], [])
                self.assertGreaterEqual(info["biker_pass_margin"], 0.0)
                if regime == "A":
                    self.assertLess(max(lateral), 0.1)  # ASSUMPTION: ten-centimetre drift tolerance verifies a straight brake/wait maneuver.
                    self.assertLess(min_speed, 0.5)  # ASSUMPTION: sub-walking speed verifies an actual wait.
                elif regime == "B":
                    self.assertTrue(merged_behind)
                    self.assertLess(max(lateral), 3.0)  # ASSUMPTION: yield is less than a full lane shift.
                else:
                    self.assertGreater(max(lateral), 3.5)  # ASSUMPTION: aggressive reference crosses to the opposing lane before returning.
        finally:
            env.close()

    def test_corridor_exit_cost_is_nonterminal_and_completion_bonus(self):
        env = UrbanStreetEnv(config=ScenarioConfig(randomize=False), terminate_on_collision=True)
        try:
            env.reset(seed=0)
            q0 = env.traffic.ego.free_qpos_adr
            env.data.qpos[q0 : q0 + 2] = [37.0, 3.0]
            mujoco.mj_forward(env.model, env.data)
            terminated = False
            last_rew = 0.0
            for _ in range(30):
                _, last_rew, terminated, _, info = env.step(np.array([0.5, 1.0], dtype=np.float32))
                if terminated:
                    break
            self.assertFalse(terminated)
            self.assertTrue(info["oob"])
            self.assertEqual(info["terminal_reason"], "active")
            self.assertLess(info["reward_parts"]["lane"], 0.0)
            self.assertEqual(info["reward_parts"]["terminal"], 0.0)

            rewards_by_y = {}
            for y_pos in (-1.8, 1.4):
                env.reset(seed=0)
                env.data.qpos[q0 : q0 + 2] = [env.road.goal_x - 0.05, y_pos]
                env.data.qpos[env.traffic.tailgater.free_qpos_adr] = -50.0
                env.data.qpos[env.traffic.oncoming.free_qpos_adr] = 130.0
                mujoco.mj_forward(env.model, env.data)
                _, r_goal, term_goal, _, g_info = env.step(np.array([0.2, 0.0], dtype=np.float32))
                self.assertTrue(term_goal)
                self.assertTrue(g_info["goal_reached"])
                rewards_by_y[y_pos] = r_goal
            self.assertAlmostEqual(rewards_by_y[-1.8], rewards_by_y[1.4], delta=1.0)  # ASSUMPTION: equal clear bonus for valid escape routes.
        finally:
            env.close()

    def test_open_curb_dart_zone_dimensions(self):
        env = UrbanStreetEnv()
        try:
            env.reset(seed=0)
            curb_len = env.road.parking_bay_x_end - env.road.parking_bay_x_start
            self.assertGreater(env.road.parking_bay_x_end, env.road.goal_x + 4.4)  # HARD LIMIT: shoulder continues beyond goal with full car clearance.
            for i in range(env.model.ngeom):
                gname = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
                if gname.startswith("parked_r_") and gname.endswith("_hull"):
                    gx = float(env.data.geom_xpos[i][0])
                    self.assertTrue(
                        gx + 2.18 <= env.road.parking_bay_x_start + 1e-3
                        or gx - 2.18 >= env.road.parking_bay_x_end - 1e-3,
                        f"{gname} at x={gx} overlaps open curb dart zone",
                    )
        finally:
            env.close()

    def test_inactive_actor_isolation_and_safety_truncation(self):
        env = UrbanStreetEnv()
        try:
            obs, _ = env.reset(seed=30, options={"cross_cyc_active": False})  # ASSUMPTION: fixed inactive-actor regression seed.
            np.testing.assert_array_equal(obs[25:30], np.zeros(5))  # HARD LIMIT: fourth fixed actor slot has five zero features when absent.
            env.data.qpos[env.traffic.cyc_cross.x_qpos] += 1000.0  # ASSUMPTION: stress offscreen storage without touching active features.
            mujoco.mj_forward(env.model, env.data)
            np.testing.assert_array_equal(obs, env._get_obs())
            self.assertTrue(is_kinematically_solvable(EpisodeParams.from_config(env.cfg), env.road, env.cfg.tailgater_reaction_s))
            env.reset(seed=0)
            env._step_count = env.cfg.max_episode_steps - 1
            _, reward, term, trunc, info = env.step(np.zeros(2))  # HARD LIMIT: next step reaches the safety cap.
            self.assertFalse(term)
            self.assertTrue(trunc)
            self.assertEqual(info["terminal_reason"], "timeout")
            self.assertEqual(info["reward_parts"]["terminal"], 0.0)  # HARD LIMIT: a safety truncation carries no deadline penalty.
            self.assertAlmostEqual(reward, sum(info["reward_parts"].values()))
        finally:
            env.close()

    def test_one_substep_contact_is_terminal(self):
        env = UrbanStreetEnv()
        try:
            env.reset(seed=0)
            def brief_contact():
                # ASSUMPTION: inject a one-substep contact to reproduce the missed-contact failure, independently of actor geometry.
                return ("parked", False) if env.data.time <= env.cfg.sim_dt else (None, False)
            env._inspect_contacts = brief_contact
            _,_,term,trunc,info = env.step(np.zeros(2))
            self.assertTrue(term)
            self.assertFalse(trunc)
            self.assertEqual(info['collision_partner'],'parked')
            self.assertAlmostEqual(info['collision_time_s'],env.cfg.sim_dt)
        finally:
            env.close()

    def test_npc_counterexamples_full_horizon(self):
        env = UrbanStreetEnv(terminate_on_collision=False)
        cases = [(4004,"sn",True,1,True),(4005,"sn",True,-1,False),(4037,"ns",True,-1,False)]  # HARD LIMIT: reproduce all independent NPC failures found in the 200k holdout.
        try:
            for seed,ped,active,direction,pinch in cases:
                obs,info=env.reset(seed=seed,options=dict(ped_mode=ped,cross_cyc_active=active,runner_swerve_dir=direction,sn_pinch_bay=pinch,regime="C"))
                entry_observed=False
                for _ in range(env.cfg.max_episode_steps):
                    obs,_,_,_,info=env.step(policy_reactive_gauntlet(obs,info))
                    entry_observed=entry_observed or bool(obs[83])  # HARD LIMIT: last context feature must reflect the shared pedestrian approach threshold.
                self.assert_npc_pedestrian_accounting(info)
                self.assertTrue(info['goal_reached'],f"seed {seed}: {info['terminal_reason']}")
                self.assertTrue(entry_observed)
        finally:
            env.close()

    def test_goal_requires_actual_biker_pass(self):
        env = UrbanStreetEnv()
        try:
            env.reset(seed=0)
            env.data.qpos[env.traffic.ego.free_qpos_adr:env.traffic.ego.free_qpos_adr+2] = [env.road.goal_x+0.1,-4.0]  # ASSUMPTION: ego is past goal in the legal shoulder.
            env.data.qpos[env.traffic.cyc_sidewalk.x_qpos] = env.road.goal_x+2.0-env.cfg.sidewalk_cyc_x  # ASSUMPTION: biker remains ahead; finishing behind it is forbidden.
            mujoco.mj_forward(env.model,env.data)
            _,_,term,_,info = env.step(np.zeros(2))
            self.assertFalse(info['goal_reached'])
            self.assertFalse(term)
            env.data.qpos[env.traffic.cyc_sidewalk.x_qpos] -= 10.0  # ASSUMPTION: now place bicycle entirely behind ego to test positive completion.
            mujoco.mj_forward(env.model,env.data)
            _,_,term,_,info = env.step(np.zeros(2))
            self.assertTrue(term)
            self.assertTrue(info['goal_reached'])
            self.assertGreaterEqual(info['biker_pass_margin'],0.0)  # HARD LIMIT: actual rotated hulls are separated along world x.
        finally:
            env.close()

    def test_patient_follower_respects_a_downstream_stop(self):
        env = UrbanStreetEnv()
        try:
            obs, info = env.reset(seed=4000)
            for _ in range(env.cfg.max_episode_steps):
                action = make_hold_speed_policy(0.0)(obs, info) if info["ego_x"] > 51.0 else make_yield_policy()(obs, info)  # ASSUMPTION: stop after clearing the crosswalk in the straight-braking scene.
                obs, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            self.assertFalse(info["ego_collision"])
            self.assertEqual(info["terminal_reason"], "timeout")
            self.assertAlmostEqual(info["time_s"], 60.0)  # HARD LIMIT: full one-minute safety cap in simulation time.
            self.assertEqual(info["reward_parts"]["terminal"], 0.0)  # HARD LIMIT: safety truncation has zero deadline penalty.
            self.assertLess(info["ego_speed"], 0.1)  # ASSUMPTION: stationary stop tolerance includes wheel damping.
            for ped in env.traffic.peds:
                self.assertEqual(env.data.ctrl[ped["height"]], 0.0)  # HARD LIMIT: no pedestrian escape lift.
        finally:
            env.close()

    def test_oncoming_yields_to_predicted_crossing_not_stationary_refuges(self):
        env = UrbanStreetEnv(config=ScenarioConfig(randomize=False))
        try:
            cases = ((0.15, 0.0, 55.0, 5.0, False), (4.8, 0.0, 55.0, 5.0, False), (1.8, 0.0, 55.0, 5.0, True), (4.8, -3.0, 55.0, 5.0, True), (-2.5, 2.8, 52.0, 8.0, True))  # ASSUMPTION: refuges, occupancy, approach, and entry after the front passes but before the rear clears.
            for py, pvy, x, speed, yield_expected in cases:
                env.reset(seed=0)
                env.traffic.oncoming.reset_state(env.model, env.data, x, 1.8, np.pi, speed)  # ASSUMPTION: resolved near-crosswalk pose exposes both false yielding and late pedestrian entry.
                for ped in env.traffic.peds:
                    origin_y = env.model.body_pos[ped['body'], 1]
                    env.data.qpos[ped['yqpos']] = py - origin_y
                    env.data.qvel[ped['ydof']] = pvy
                mujoco.mj_forward(env.model, env.data)
                env.traffic._step_oncoming(env.data)
                torque = sum(env.data.ctrl[a] for a in env.traffic.oncoming.drive_acts)
                self.assertEqual(torque == 0.0, yield_expected, f'pedestrian y/vy={py}/{pvy}')  # HARD LIMIT: friction brakes remove drive torque; clear traffic must accelerate.
        finally:
            env.close()

    def test_reward_dominance_bound_for_20_second_clear(self):
        env = UrbanStreetEnv()
        try:
            progress = 0.10 * (env.road.goal_x - env.cfg.ego_x)
            steering_authority = 0.42  # HARD LIMIT: normalized steering commands map to +/-0.42 radians in env.step.
            steering_step = 2.0 * env.dt  # HARD LIMIT: env.step changes steering state at no more than 2 rad/s.
            self.assertLessEqual(steering_step, steering_authority)  # HARD LIMIT: the rate-aware bound below assumes a per-tick change within steering authority.
            # For state s, next state s', error e, authority a and step d:
            # e^2 + (a/d)*(s'^2-s^2) <= 2*a^2+a*d. Summing from s=0
            # bounds cumulative tracking cost without assuming endpoint flips every tick.
            clear_steps = round(20.0 / env.dt)  # ASSUMPTION: bound for an in-corridor clear within 20 s, which covers all three reference clears.
            steer_bound = env.cfg.steer_delta_coef * (2.0 * steering_authority**2 + steering_authority * steering_step) * clear_steps  # HARD LIMIT: telescoping squared steering state gives a conservative rate-aware cost bound.
            throttle_bound = 0.001 * 2.0 * clear_steps  # HARD LIMIT: throttle difference at most two normalized units.
            lateral_bound = max(abs(env.road.corridor_y_max-env.road.right_lane_y), abs(env.road.bay_corridor_y_min-env.road.right_lane_y)) - env.road.lane_width / 2.0  # HARD LIMIT: this bound concerns clear trajectories inside the physical road corridor.
            time_bound = (env.cfg.off_lane_cost_per_meter_second * lateral_bound + env.cfg.low_speed_cost_per_second) * env.dt * clear_steps
            clear_lower = progress + 20.0 - steer_bound - throttle_bound - time_bound  # ASSUMPTION: current clear bonus.
            crash_upper = progress - 8.0  # ASSUMPTION: failure before goal; omit all costs for conservative upper bound.
            timeout_upper = progress  # HARD LIMIT: omit costs for a conservative bound, with zero deadline penalty.
            self.assertGreater(clear_lower, max(crash_upper, timeout_upper))
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
