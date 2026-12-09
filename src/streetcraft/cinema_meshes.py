"""Cinema-only stylized low-poly MJCF assembler using verified OBJ asset packs.

Never imported or executed by RL physics environments (`UrbanStreetEnv`); keeps
physics_hash and OBS_SCHEMA_HASH untouched while elevating Cinema visuals.
"""

from __future__ import annotations

import math
from pathlib import Path

from streetcraft import v2_contract as v2
from streetcraft.config import (
    BIT_CYCLIST,
    BIT_EGO,
    BIT_PEDESTRIAN,
    BIT_ROAD,
    BIT_STATIC,
    BIT_TIRE,
    BIT_TRAFFIC,
)
from streetcraft.scene_builder import (
    BIT_PROP,
    CarAppearance,
    EGO_STYLE,
    ONCOMING_STYLE,
    RUNNER2_STYLE,
    RUNNER_STYLE,
    TAILGATER_STYLE,
    _BuildingSpec,
    _HumanSpec,
    _v2_buildings_xml,
    _v2_potholes_xml,
    _v2_signals_xml,
    _v2_terrain_and_markings_xml,
    _yaw_quat,
)

_MESH_ROOT = Path(__file__).resolve().with_name("assets") / "cinema_meshes"

# Single source of truth for Cinema OBJ mesh declarations: (alias, relative path under assets/cinema_meshes).
_CINEMA_OBJ_ASSETS: tuple[tuple[str, str], ...] = (
    # Vehicles + step van + pickup
    ("ego_body", "vehicles/ego_body.obj"),
    ("ego_glass", "vehicles/ego_glass.obj"),
    ("ego_trim", "vehicles/ego_trim.obj"),
    ("ego_headlamps", "vehicles/ego_headlamps.obj"),
    ("ego_taillamps", "vehicles/ego_taillamps.obj"),
    ("sedan_body", "vehicles/sedan_body.obj"),
    ("sedan_glass", "vehicles/sedan_glass.obj"),
    ("sedan_trim", "vehicles/sedan_trim.obj"),
    ("sedan_headlamps", "vehicles/sedan_headlamps.obj"),
    ("sedan_taillamps", "vehicles/sedan_taillamps.obj"),
    ("suv_body", "vehicles/suv_body.obj"),
    ("suv_glass", "vehicles/suv_glass.obj"),
    ("suv_trim", "vehicles/suv_trim.obj"),
    ("suv_headlamps", "vehicles/suv_headlamps.obj"),
    ("suv_taillamps", "vehicles/suv_taillamps.obj"),
    ("pickup_body", "furniture/pickup_body.obj"),
    ("pickup_glass", "furniture/pickup_glass.obj"),
    ("pickup_trim", "furniture/pickup_trim.obj"),
    ("pickup_bedliner", "furniture/pickup_bedliner.obj"),
    ("pickup_headlamps", "furniture/pickup_headlamps.obj"),
    ("pickup_taillamps", "furniture/pickup_taillamps.obj"),
    ("car_tire", "vehicles/car_tire.obj"),
    ("car_rim", "vehicles/car_rim.obj"),
    ("sport_rim", "action_poses/sport_rim_spoke.obj"),
    ("sport_hubcap", "action_poses/sport_hubcap.obj"),
    ("vintage_hubcap", "action_poses/vintage_hubcap.obj"),
    ("van_body", "vehicles/van_body.obj"),
    ("van_stripe", "vehicles/van_stripe.obj"),
    ("van_glass", "vehicles/van_glass.obj"),
    ("van_trim", "vehicles/van_trim.obj"),
    ("van_headlamps", "vehicles/van_headlamps.obj"),
    ("van_hazards", "vehicles/van_hazards.obj"),
    ("van_brakelamps", "vehicles/van_brakelamps.obj"),
    ("van_tire", "vehicles/van_tire.obj"),
    ("van_rim", "vehicles/van_rim.obj"),
    ("van_door_l", "story_props/van_door_l.obj"),
    ("van_door_r", "story_props/van_door_r.obj"),
    ("van_door_latch", "story_props/van_door_latch.obj"),
    ("cardboard_box_stack", "story_props/cardboard_box_stack.obj"),
    ("cardboard_tape", "story_props/cardboard_tape.obj"),
    ("hand_truck_frame", "story_props/hand_truck_frame.obj"),
    ("hand_truck_wheels", "story_props/hand_truck_wheels.obj"),
    # Characters & Action Poses
    ("dad_torso", "characters/dad_torso.obj"),
    ("dad_head", "characters/dad_head.obj"),
    ("dad_hair", "characters/dad_hair.obj"),
    ("dad_arms", "characters/dad_arms.obj"),
    ("dad_leg", "characters/dad_leg.obj"),
    ("dad_shoe", "characters/dad_shoe.obj"),
    ("dad_sprint_torso", "action_poses/dad_sprint_torso.obj"),
    ("dad_sprint_arms", "action_poses/dad_sprint_arms.obj"),
    ("dad_grab_arms", "action_poses/dad_grab_arms.obj"),
    ("dad_head_lookback", "action_poses/dad_head_lookback.obj"),
    ("dad_hair_lookback", "action_poses/dad_hair_lookback.obj"),
    ("ped_torso", "characters/ped_torso.obj"),
    ("ped_vest", "characters/ped_vest.obj"),
    ("ped_head", "characters/ped_head.obj"),
    ("ped_hair", "characters/ped_hair.obj"),
    ("ped_arms", "characters/ped_arms.obj"),
    ("ped_leg", "characters/ped_leg.obj"),
    ("ped_shoe", "characters/ped_shoe.obj"),
    ("ped_startled_torso", "action_poses/ped_startled_torso.obj"),
    ("ped_startled_arms", "action_poses/ped_startled_arms.obj"),
    ("ped_startled_head", "action_poses/ped_startled_head.obj"),
    ("ped_startled_hair", "action_poses/ped_startled_hair.obj"),
    ("kid_torso_pack", "characters/kid_torso_pack.obj"),
    ("kid_arms", "characters/kid_arms.obj"),
    ("kid_head", "characters/kid_head.obj"),
    ("kid_cap", "characters/kid_cap.obj"),
    ("kid_hair", "characters/kid_hair.obj"),
    ("kid_leg", "characters/kid_leg.obj"),
    ("kid_shoe", "characters/kid_shoe.obj"),
    ("kid_grabbed_torso", "action_poses/kid_grabbed_torso.obj"),
    ("kid_grabbed_arms", "action_poses/kid_grabbed_arms.obj"),
    ("worker_legs", "characters/worker_legs.obj"),
    ("worker_torso", "characters/worker_torso.obj"),
    ("worker_head", "characters/worker_head.obj"),
    ("worker_hardhat", "characters/worker_hardhat.obj"),
    ("manager_legs", "characters/manager_legs.obj"),
    ("manager_torso", "characters/manager_torso.obj"),
    ("manager_vest", "characters/manager_vest.obj"),
    ("manager_head", "characters/manager_head.obj"),
    ("manager_hardhat", "characters/manager_hardhat.obj"),
    ("manager_react_arms", "construction_dog/manager_react_arms.obj"),
    # Cyclists, Goose, Dog
    ("bike_frame", "cyclists_goose/bike_frame.obj"),
    ("bike_trim", "cyclists_goose/bike_trim.obj"),
    ("bike_tire", "cyclists_goose/bike_tire.obj"),
    ("bike_rim", "cyclists_goose/bike_rim.obj"),
    ("cyclist_torso", "cyclists_goose/cyclist_torso.obj"),
    ("cyclist_head", "cyclists_goose/cyclist_head.obj"),
    ("cyclist_helmet", "cyclists_goose/cyclist_helmet.obj"),
    ("cyclist_leg", "cyclists_goose/cyclist_leg.obj"),
    ("goose_body", "cyclists_goose/goose_body.obj"),
    ("goose_beak", "cyclists_goose/goose_beak.obj"),
    ("goose_wing_l", "cyclists_goose/goose_wing_l.obj"),
    ("goose_wing_r", "cyclists_goose/goose_wing_r.obj"),
    ("goose_eyes", "cyclists_goose/goose_eyes.obj"),
    ("goose_leg", "cyclists_goose/goose_leg.obj"),
    ("goose_foot", "cyclists_goose/goose_foot.obj"),
    ("dog_body", "construction_dog/dog_body.obj"),
    ("dog_head_ears", "construction_dog/dog_head_ears.obj"),
    ("dog_collar", "construction_dog/dog_collar.obj"),
    ("dog_tail", "construction_dog/dog_tail.obj"),
    ("dog_leg", "construction_dog/dog_leg.obj"),
    ("paw_print_decal", "construction_dog/paw_print_decal.obj"),
    # Construction & Street Dressing & Scenery
    ("cone_orange", "props/cone_orange.obj"),
    ("cone_stripe", "props/cone_stripe.obj"),
    ("barricade_orange", "props/barricade_orange.obj"),
    ("barricade_stripe", "props/barricade_stripe.obj"),
    ("caution_post", "props/caution_post.obj"),
    ("caution_ribbon_long", "props/caution_ribbon_long.obj"),
    ("caution_ribbon_short", "props/caution_ribbon_short.obj"),
    ("caution_ticks_long", "props/caution_ticks_long.obj"),
    ("caution_ticks_short", "props/caution_ticks_short.obj"),
    ("wet_concrete_slab", "props/wet_concrete_slab.obj"),
    ("jackhammer_body", "props/jackhammer_body.obj"),
    ("jackhammer_handle", "props/jackhammer_handle.obj"),
    ("jackhammer_bit", "props/jackhammer_bit.obj"),
    ("clipboard_board", "props/clipboard_board.obj"),
    ("clipboard_paper", "props/clipboard_paper.obj"),
    ("beacon_base", "story_props/beacon_base.obj"),
    ("beacon_lens", "story_props/beacon_lens.obj"),
    ("beacon_cage", "story_props/beacon_cage.obj"),
    ("dropped_phone", "story_props/dropped_phone.obj"),
    ("dropped_phone_screen", "story_props/dropped_phone_screen.obj"),
    ("coffee_cup", "story_props/coffee_cup.obj"),
    ("coffee_cup_lid", "story_props/coffee_cup_lid.obj"),
    ("tree_trunk", "props/tree_trunk.obj"),
    ("tree_canopy", "props/tree_canopy.obj"),
    ("signal_housing", "props/signal_housing.obj"),
    ("football", "props/football.obj"),
    ("football_laces", "props/football_laces.obj"),
    ("awning", "props/awning.obj"),
    ("window_frame", "props/window_frame.obj"),
    ("doorway", "props/doorway.obj"),
    ("rooftop_ac", "props/rooftop_ac.obj"),
    ("chainlink_frame", "street_dressing/chainlink_frame.obj"),
    ("chainlink_mesh", "street_dressing/chainlink_mesh.obj"),
    ("dressing_slide_frame", "street_dressing/dressing_slide_frame.obj"),
    ("dressing_slide_chute", "street_dressing/dressing_slide_chute.obj"),
    ("dressing_swing_frame", "street_dressing/dressing_swing_frame.obj"),
    ("dressing_swing_seats", "street_dressing/dressing_swing_seats.obj"),
    ("dressing_lamp_pole", "street_dressing/dressing_lamp_pole.obj"),
    ("dressing_lamp_head", "street_dressing/dressing_lamp_head.obj"),
    ("dressing_lamp_bulb", "street_dressing/dressing_lamp_bulb.obj"),
    ("dressing_hydrant", "street_dressing/dressing_hydrant.obj"),
    ("dressing_trash_bin", "street_dressing/dressing_trash_bin.obj"),
    ("dressing_trash_lid", "street_dressing/dressing_trash_lid.obj"),
    ("dressing_bench_wood", "street_dressing/dressing_bench_wood.obj"),
    ("dressing_bench_iron", "street_dressing/dressing_bench_iron.obj"),
    ("crosswalk_pole", "street_dressing/crosswalk_pole.obj"),
    ("crosswalk_ped_head", "street_dressing/crosswalk_ped_head.obj"),
    ("crosswalk_button", "street_dressing/crosswalk_button.obj"),
    ("gate_post", "furniture/gate_post.obj"),
    # Crash wreckage & smoke decals
    ("wreck_car_body", "crash_wreckage/wreck_car_body.obj"),
    ("wreck_car_glass", "crash_wreckage/wreck_car_glass.obj"),
    ("wreck_car_trim", "crash_wreckage/wreck_car_trim.obj"),
    ("wreck_bike_frame", "crash_wreckage/wreck_bike_frame.obj"),
    ("wreck_bike_wheels", "crash_wreckage/wreck_bike_wheels.obj"),
    ("debris_bumper_chunk", "crash_wreckage/debris_bumper_chunk.obj"),
    ("debris_wheel_loose", "crash_wreckage/debris_wheel_loose.obj"),
    ("debris_shards", "crash_wreckage/debris_shards.obj"),
    ("wall_impact_crack", "crash_wreckage/wall_impact_crack.obj"),
    ("masonry_rubble", "crash_wreckage/masonry_rubble.obj"),
    ("tire_smoke_puff", "construction_dog/tire_smoke_puff.obj"),
)


def _mesh_geom(
    mesh: str,
    rgba: str,
    *,
    name: str | None = None,
    pos: str = "0 0 0",
    euler: str | None = None,
    quat: str | None = None,
    material: str = "cinema_matte",
) -> str:
    n_attr = f'name="{name}" ' if name else ""
    e_attr = f' euler="{euler}"' if euler else ""
    q_attr = f' quat="{quat}"' if quat else ""
    return (
        f'<geom {n_attr}type="mesh" mesh="{mesh}" pos="{pos}"{e_attr}{q_attr} '
        f'mass="0" contype="0" conaffinity="0" material="{material}" rgba="{rgba}"/>'
    )


def _cinema_car_xml(
    name: str,
    x: float,
    y: float,
    yaw: float,
    style: CarAppearance,
    variant: str,
    chassis_contype: int,
    chassis_conaffinity: int,
    has_highbeams: bool = False,
    cameras_xml: str = "",
) -> tuple[str, str]:
    """Assemble 4-wheel Cinema car using crisp low-poly variant meshes & brake sync."""
    highbeam_xml = ""
    if has_highbeams:
        highbeam_xml = f"""
      <geom name="{name}_highbeam_l" type="box" pos="2.19 0.38 0.05" size="0.04 0.11 0.06"
            contype="0" conaffinity="0" rgba="0.88 0.90 0.96 1"/>
      <geom name="{name}_highbeam_r" type="box" pos="2.19 -0.38 0.05" size="0.04 0.11 0.06"
            contype="0" conaffinity="0" rgba="0.88 0.90 0.96 1"/>"""
    wreck_xml = "\n      ".join((
        _mesh_geom("wreck_car_body", style.body_rgba, name=f"{name}_wreck_body"),
        _mesh_geom("wreck_car_glass", "0.14 0.20 0.26 0.0", name=f"{name}_wreck_glass", material="cinema_glass"),
        _mesh_geom("wreck_car_trim", style.trim_rgba, name=f"{name}_wreck_trim"),
    ))
    # Hide wreck meshes by default via rgba alpha=0 on init? Replace rgba alpha to 0 explicitly!
    wreck_xml = "\n      ".join((
        _mesh_geom("wreck_car_body", "0 0 0 0", name=f"{name}_wreck_body"),
        _mesh_geom("wreck_car_glass", "0 0 0 0", name=f"{name}_wreck_glass", material="cinema_glass"),
        _mesh_geom("wreck_car_trim", "0 0 0 0", name=f"{name}_wreck_trim"),
    ))
    bedliner_xml = ""
    if variant == "pickup":
        bedliner_xml = _mesh_geom("pickup_bedliner", "0.11 0.12 0.14 1", name=f"{name}_bedliner_mesh")
    wheel_coords = ((0, 1.35, 0.82, True), (1, 1.35, -0.82, True), (2, -1.35, 0.82, False), (3, -1.35, -0.82, False))
    wheels: list[str] = []
    for idx, wx, wy, steer_flag in wheel_coords:
        steer_j = f'<joint name="{name}_steer{idx}" axis="0 0 1" range="-0.45 0.45"/>' if steer_flag else ""
        steer_damp = '0.15' if True else '0.15'
        rim_mesh = "sport_rim" if name == "ego" else "car_rim"
        cap_mesh = "sport_hubcap" if name == "ego" else "vintage_hubcap"
        wheels.append(
            f"""<body name="{name}_wheel{idx}_body" pos="{wx:.2f} {wy:.2f} -0.15">
        <inertial pos="0 0 0" mass="22" diaginertia="1.4 2.4 1.4"/>
        {steer_j}
        <joint name="{name}_wheel{idx}" axis="0 1 0" damping="{steer_damp}"/>
        <geom name="{name}_tire{idx}" type="cylinder" size="0.35 0.11" quat="0.70710678 0.70710678 0 0"
              contype="{BIT_TIRE}" conaffinity="{BIT_ROAD | BIT_STATIC | BIT_PROP}" friction="0.98 0.005 0.001"
              rgba="0 0 0 0"/>
        <geom name="{name}_rim{idx}" type="cylinder" size="0.21 0.112" quat="0.70710678 0.70710678 0 0"
              mass="0" contype="0" conaffinity="0" rgba="0 0 0 0"/>
        {_mesh_geom("car_tire", "0.09 0.09 0.10 1", name=f"{name}_tire{idx}_mesh")}
        {_mesh_geom(rim_mesh, "0.78 0.80 0.84 1", name=f"{name}_rim{idx}_mesh")}
        {_mesh_geom(cap_mesh, "0.62 0.65 0.70 1", name=f"{name}_cap{idx}_mesh")}
      </body>"""
        )
    # Invisible sculpt/brake placeholders preserve Trajectory geom_rgba sync & ReplayScene tests verbatim.
    body = f"""
    <body name="{name}" pos="{x:.3f} {y:.3f} 0.50" quat="{_yaw_quat(yaw)}">
      <freejoint name="{name}_free"/>
      <inertial pos="0 0 -0.05" mass="1380" diaginertia="460 2200 2400"/>
      <geom name="{name}_hull" type="box" pos="0 0 -0.05" size="2.20 0.90 0.28"
            contype="{chassis_contype}" conaffinity="{chassis_conaffinity}"
            solref="0.008 0.9" solimp="0.92 0.97 0.001"
            friction="0.45 0.01 0.001" rgba="0 0 0 0"/>
      <geom name="{name}_lower_sculpt" type="box" pos="0.0 0 0.01" size="2.18 0.89 0.22"
            contype="0" conaffinity="0" rgba="0 0 0 0"/>
      <geom name="{name}_brake_l" type="box" pos="-2.19 0.62 0.06" size="0.04 0.20 0.08"
            contype="0" conaffinity="0" rgba="0 0 0 0"/>
      <geom name="{name}_brake_r" type="box" pos="-2.19 -0.62 0.06" size="0.04 0.20 0.08"
            contype="0" conaffinity="0" rgba="0 0 0 0"/>
      {_mesh_geom(f"{variant}_body", style.body_rgba, name=f"{name}_mesh_body")}
      {_mesh_geom(f"{variant}_glass", "0.11 0.16 0.22 0.85", name=f"{name}_mesh_glass", material="cinema_glass")}
      {_mesh_geom(f"{variant}_trim", style.trim_rgba, name=f"{name}_mesh_trim")}
      {bedliner_xml}
      {_mesh_geom(f"{variant}_headlamps", "0.98 0.97 0.84 1", name=f"{name}_mesh_headlamps", material="cinema_emissive")}
      {_mesh_geom(f"{variant}_taillamps", "0.42 0.05 0.05 1", name=f"{name}_mesh_taillamps", material="cinema_emissive")}
      {wreck_xml}
      {highbeam_xml}
      {cameras_xml}
      {"".join(wheels)}
    </body>
    """
    actuators = f"""
    <position name="{name}_steer0_act" joint="{name}_steer0" kp="5000" kv="180" ctrlrange="-0.45 0.45"/>
    <position name="{name}_steer1_act" joint="{name}_steer1" kp="5000" kv="180" ctrlrange="-0.45 0.45"/>
    <motor name="{name}_drive0" joint="{name}_wheel0" ctrlrange="-1800 1800"/>
    <motor name="{name}_drive1" joint="{name}_wheel1" ctrlrange="-1800 1800"/>
    <motor name="{name}_drive2" joint="{name}_wheel2" ctrlrange="-1800 1800"/>
    <motor name="{name}_drive3" joint="{name}_wheel3" ctrlrange="-1800 1800"/>
    """
    return body, actuators


def _cinema_van_xml() -> str:
    vx, vy = v2.WORLD.van_center
    hx = 0.5 * (v2.VAN_OCCLUDER.x_max - v2.VAN_OCCLUDER.x_min)
    hy = 0.5 * (v2.VAN_OCCLUDER.y_max - v2.VAN_OCCLUDER.y_min)
    conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_PROP
    wheel_coords = ((0, 1.62, 0.88), (1, 1.62, -0.88), (2, -1.62, 0.88), (3, -1.62, -0.88))
    wheels = "\n      ".join(
        _mesh_geom("van_tire", "0.09 0.09 0.10 1", pos=f"{wx:.2f} {wy:.2f} 0.35") + "\n      " +
        _mesh_geom("van_rim", "0.74 0.77 0.80 1", name=f"van_rim{idx}", pos=f"{wx:.2f} {wy:.2f} 0.35")
        for idx, wx, wy in wheel_coords
    )
    # Keep invisible named hazard placeholders for exact sim geom lookup + glow overlays.
    hazards = "\n      ".join(
        f'<geom name="{hn}" type="box" pos="{hx0} {hy0} 0.88" size="0.04 0.12 0.09" contype="0" conaffinity="0" rgba="0 0 0 0"/>'
        for hn, hx0, hy0 in (
            ("van_hazard_fl", "2.58", "0.80"), ("van_hazard_fr", "2.58", "-0.80"),
            ("van_hazard_rl", "-2.58", "0.80"), ("van_hazard_rr", "-2.58", "-0.80"),
        )
    )
    # Active delivery unloading cue: open rear cargo doors + stacked boxes & hand-truck neatly tucked curb-side behind van!
    return f"""
    <body name="van" pos="{vx:.2f} {vy:.2f} 0.0">
      <geom name="van_hull" type="box" pos="0 0 1.35" size="{hx:.2f} {hy:.2f} 1.10"
            contype="{BIT_STATIC}" conaffinity="{conaff}" rgba="0 0 0 0"/>
      {_mesh_geom("van_body", "0.97 0.97 0.98 1")}
      {_mesh_geom("van_stripe", "0.12 0.42 0.88 1")}
      {_mesh_geom("van_glass", "0.11 0.16 0.22 0.85", material="cinema_glass")}
      {_mesh_geom("van_trim", "0.16 0.18 0.20 1")}
      {_mesh_geom("van_headlamps", "0.98 0.97 0.84 1", name="van_headlamps_mesh", material="cinema_emissive")}
      {_mesh_geom("van_hazards", "0.30 0.16 0.02 1", name="van_hazards_mesh", material="cinema_emissive")}
      {_mesh_geom("van_brakelamps", "0.42 0.05 0.05 1", material="cinema_emissive")}
      {_mesh_geom("van_door_l", "0.94 0.95 0.96 1", pos="-2.56 0.92 0.45")}
      {_mesh_geom("van_door_r", "0.94 0.95 0.96 1", pos="-2.56 -0.92 0.45")}
      {_mesh_geom("van_door_latch", "0.24 0.26 0.28 1", pos="-2.56 0.0 0.45")}
      {_mesh_geom("cardboard_box_stack", "0.72 0.54 0.34 1", pos="-3.25 -0.82 0.00")}
      {_mesh_geom("cardboard_tape", "0.86 0.78 0.62 1", pos="-3.25 -0.82 0.00")}
      {_mesh_geom("hand_truck_frame", "0.14 0.50 0.48 1", pos="-3.85 -1.18 0.00", euler="0 0 0.35")}
      {_mesh_geom("hand_truck_wheels", "0.10 0.10 0.11 1", pos="-3.85 -1.18 0.00", euler="0 0 0.35")}
      {hazards}
      {wheels}
    </body>
    """


def _cinema_parked_cars_xml() -> str:
    colors = (
        "0.52 0.56 0.62 1",
        "0.34 0.39 0.46 1",
        "0.68 0.66 0.60 1",
        "0.28 0.34 0.42 1",
        "0.58 0.48 0.40 1",
        "0.42 0.46 0.50 1",
    )
    conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_PROP
    parts: list[str] = []
    idx = 0
    for spot_list, y, yaw in (((-8.5, 11.5, 19.5), -4.50, 0.0), ((-7.0, 12.0, 19.5, 53.0), 4.50, math.pi)):
        prefix = "r" if y < 0 else "l"
        for spot_i, x in enumerate(spot_list):
            rgba = colors[(idx + (2 if y > 0 else 0)) % len(colors)]
            variant = "pickup" if idx % 3 == 1 else "sedan"
            wheel_coords = ((0, 1.35, 0.78), (1, 1.35, -0.78), (2, -1.35, 0.78), (3, -1.35, -0.78))
            wheels = "\n      ".join(
                _mesh_geom("car_tire", "0.09 0.09 0.10 1", pos=f"{wx:.2f} {wy:.2f} 0.33") + "\n      " +
                _mesh_geom("vintage_hubcap", "0.72 0.75 0.78 1", name=f"parked_{prefix}_{spot_i}_rim{wi}", pos=f"{wx:.2f} {wy:.2f} 0.33")
                for wi, wx, wy in wheel_coords
            )
            bed_xml = _mesh_geom("pickup_bedliner", "0.12 0.13 0.15 1", pos="0 0 0.50") if variant == "pickup" else ""
            parts.append(
                f"""
    <body name="parked_{prefix}_{spot_i}" pos="{x:.2f} {y:.2f} 0.0" quat="{_yaw_quat(yaw)}">
      <geom name="parked_{prefix}_{spot_i}_hull" type="box" pos="0 0 0.45" size="2.18 0.84 0.28"
            contype="{BIT_STATIC}" conaffinity="{conaff}" rgba="0 0 0 0"/>
      {_mesh_geom(f"{variant}_body", rgba, pos="0 0 0.50")}
      {_mesh_geom(f"{variant}_glass", "0.11 0.15 0.20 0.85", pos="0 0 0.50", material="cinema_glass")}
      {_mesh_geom(f"{variant}_trim", "0.14 0.15 0.17 1", pos="0 0 0.50")}
      {bed_xml}
      {_mesh_geom(f"{variant}_headlamps", "0.88 0.86 0.74 1", pos="0 0 0.50")}
      {_mesh_geom(f"{variant}_taillamps", "0.34 0.06 0.06 1", pos="0 0 0.50")}
      {wheels}
    </body>"""
            )
            idx += 1
    return "\n".join(parts)


def _cinema_cyclist_xml(
    name: str,
    x: float,
    y: float,
    yaw: float,
    jersey_rgba: str,
    frame_rgba: str,
    helmet_rgba: str,
) -> tuple[str, str]:
    conaff = BIT_EGO | BIT_TRAFFIC | BIT_PEDESTRIAN | BIT_STATIC | BIT_PROP
    wheels_xml = "\n      ".join(
        f"""<body pos="{wx:.2f} 0 0.34" gravcomp="1">
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.06 0.06 0.06"/>
        <joint name="{name}_{wjoint}" axis="0 1 0"/>
        {_mesh_geom("bike_tire", "0.10 0.10 0.11 1")}
        {_mesh_geom("bike_rim", "0.78 0.80 0.82 1", name=f"{name}_rim{ridx}")}
      </body>"""
        for wjoint, wx, ridx in (("wf", 0.56, 0), ("wr", -0.56, 1))
    )
    body = f"""
    <body name="{name}" pos="{x:.3f} {y:.3f} 0.0" quat="{_yaw_quat(yaw)}" gravcomp="1">
      <freejoint name="{name}_free"/>
      <inertial pos="0 0 0.85" mass="82" diaginertia="18 20 10"/>
      <geom name="{name}_hull" type="box" pos="0 0 0.78" size="0.90 0.34 0.62"
            contype="{BIT_CYCLIST}" conaffinity="{conaff}" rgba="0 0 0 0"/>
      {_mesh_geom("bike_frame", frame_rgba, name=f"{name}_mesh_frame")}
      {_mesh_geom("bike_trim", "0.14 0.15 0.17 1", name=f"{name}_mesh_trim")}
      {_mesh_geom("cyclist_torso", jersey_rgba, name=f"{name}_mesh_torso")}
      {_mesh_geom("cyclist_head", "0.88 0.73 0.62 1", name=f"{name}_mesh_head")}
      {_mesh_geom("cyclist_helmet", helmet_rgba, name=f"{name}_mesh_helmet")}
      {_mesh_geom("wreck_bike_frame", "0 0 0 0", name=f"{name}_wreck_frame")}
      {_mesh_geom("wreck_bike_wheels", "0 0 0 0", name=f"{name}_wreck_wheels")}
      {wheels_xml}
      <body pos="-0.10 0.11 0.88" gravcomp="1">
        <inertial pos="0 0 -0.23" mass="2.0" diaginertia="0.05 0.05 0.02"/>
        <joint name="{name}_leg_l" axis="0 1 0" range="-0.9 0.9"/>
        {_mesh_geom("cyclist_leg", "0.16 0.18 0.24 1", pos="0.04 0 -0.23")}
      </body>
      <body pos="-0.10 -0.11 0.88" gravcomp="1">
        <inertial pos="0 0 -0.23" mass="2.0" diaginertia="0.05 0.05 0.02"/>
        <joint name="{name}_leg_r" axis="0 1 0" range="-0.9 0.9"/>
        {_mesh_geom("cyclist_leg", "0.16 0.18 0.24 1", pos="0.04 0 -0.23")}
      </body>
    </body>
    """
    actuators = f"""
    <velocity name="{name}_wf_v" joint="{name}_wf" kv="0.5"/>
    <velocity name="{name}_wr_v" joint="{name}_wr" kv="0.5"/>
    <position name="{name}_leg_l_act" joint="{name}_leg_l" kp="25" kv="1.8" ctrlrange="-0.9 0.9"/>
    <position name="{name}_leg_r_act" joint="{name}_leg_r" kp="25" kv="1.8" ctrlrange="-0.9 0.9"/>
    """
    return body, actuators


def _cinema_human_xml(spec: _HumanSpec) -> str:
    conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_STATIC | BIT_ROAD | BIT_PROP
    kind = "kid" if spec.name.startswith("kid_") else "dad" if spec.name in ("dad", "mom") else "ped"
    if kind == "kid":
        s = spec.height / 1.22
        hip_z = 0.56 * s
        hip_y = 0.08 * s
        leg_center_z = 0.30 * s
        shoe_z = 0.03 * s
        extra = (
            _mesh_geom("kid_torso_pack", spec.torso_rgba, name=f"{spec.name}_torso_base") + "\n      " +
            _mesh_geom("kid_arms", spec.torso_rgba, name=f"{spec.name}_arms_base") + "\n      " +
            _mesh_geom("kid_head", spec.skin_rgba, name=f"{spec.name}_head_base") + "\n      " +
            (_mesh_geom("kid_cap", spec.cap_rgba, name=f"{spec.name}_cap_base") if spec.cap_rgba else _mesh_geom("kid_hair", spec.hair_rgba, name=f"{spec.name}_hair_base")) + "\n      " +
            (_mesh_geom("kid_grabbed_torso", "0 0 0 0", name=f"{spec.name}_grab_torso") + "\n      " +
             _mesh_geom("kid_grabbed_arms", "0 0 0 0", name=f"{spec.name}_grab_arms") if spec.name == "kid_0" else "")
        )
    else:
        s = spec.height / 1.75
        hip_z = 0.86 * s
        hip_y = 0.095 * s
        leg_center_z = 0.47 * s
        shoe_z = 0.04 * s
        vest_part = _mesh_geom("ped_vest", spec.vest_rgba, name=f"{spec.name}_vest_base") if (kind == "ped" and spec.vest_rgba) else ""
        action_poses = ""
        if spec.name == "dad":
            action_poses = "\n      ".join((
                _mesh_geom("dad_sprint_torso", "0 0 0 0", name="dad_sprint_torso"),
                _mesh_geom("dad_sprint_arms", "0 0 0 0", name="dad_sprint_arms"),
                _mesh_geom("dad_grab_arms", "0 0 0 0", name="dad_grab_arms"),
                _mesh_geom("dad_head_lookback", "0 0 0 0", name="dad_head_lookback"),
                _mesh_geom("dad_hair_lookback", "0 0 0 0", name="dad_hair_lookback"),
            ))
        elif kind == "ped":
            action_poses = "\n      ".join((
                _mesh_geom("ped_startled_torso", "0 0 0 0", name=f"{spec.name}_startled_torso"),
                _mesh_geom("ped_startled_arms", "0 0 0 0", name=f"{spec.name}_startled_arms"),
                _mesh_geom("ped_startled_head", "0 0 0 0", name=f"{spec.name}_startled_head"),
                _mesh_geom("ped_startled_hair", "0 0 0 0", name=f"{spec.name}_startled_hair"),
            ))
        extra = (
            f'<geom type="cylinder" pos="0 0 {1.44 * s:.3f}" size="0.062 0.045" contype="0" conaffinity="0" rgba="{spec.skin_rgba}"/>\n      ' +
            _mesh_geom(f"{kind}_torso", spec.torso_rgba, name=f"{spec.name}_torso_base") + "\n      " +
            _mesh_geom(f"{kind}_arms", spec.torso_rgba, name=f"{spec.name}_arms_base") + "\n      " +
            _mesh_geom(f"{kind}_head", spec.skin_rgba, name=f"{spec.name}_head_base") + "\n      " +
            _mesh_geom(f"{kind}_hair", spec.hair_rgba, name=f"{spec.name}_hair_base") + "\n      " +
            vest_part + "\n      " + action_poses
        )
    return f"""
    <body name="{spec.name}" pos="{spec.x:.3f} {spec.y:.3f} {spec.z:.3f}" quat="{_yaw_quat(spec.yaw)}" gravcomp="1">
      <freejoint name="{spec.name}_free"/>
      <inertial pos="0 0 {0.5 * spec.height:.3f}" mass="{spec.mass:.1f}" diaginertia="10 10 4"/>
      <geom name="{spec.name}_hull" type="cylinder" pos="0 0 {0.5 * spec.height:.3f}"
            size="{spec.hull_radius:.3f} {0.48 * spec.height:.3f}"
            contype="{BIT_PEDESTRIAN}" conaffinity="{conaff}" rgba="0 0 0 0"/>
      {_mesh_geom(f"{kind}_leg", spec.pants_rgba, name=f"{spec.name}_leg_l_visual", pos=f"0 {hip_y:.3f} {leg_center_z:.3f}")}
      {_mesh_geom(f"{kind}_leg", spec.pants_rgba, name=f"{spec.name}_leg_r_visual", pos=f"0 {-hip_y:.3f} {leg_center_z:.3f}")}
      {_mesh_geom(f"{kind}_shoe", spec.shoe_rgba, name=f"{spec.name}_shoe_l_visual", pos=f"0.02 {hip_y:.3f} {shoe_z:.3f}")}
      {_mesh_geom(f"{kind}_shoe", spec.shoe_rgba, name=f"{spec.name}_shoe_r_visual", pos=f"0.02 {-hip_y:.3f} {shoe_z:.3f}")}
      {extra}
      {spec.camera_xml}
    </body>
    """


def _cinema_goose_xml() -> str:
    conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_STATIC | BIT_ROAD | BIT_PROP
    return f"""
    <body name="goose" pos="78.000 5.050 0.000" quat="{_yaw_quat(-0.5 * math.pi)}" gravcomp="1">
      <freejoint name="goose_free"/>
      <inertial pos="0 0 0.28" mass="4.5" diaginertia="0.6 0.6 0.4"/>
      <geom name="goose_hull" type="cylinder" pos="0 0 0.30" size="0.22 0.28"
            contype="{BIT_PEDESTRIAN}" conaffinity="{conaff}" rgba="0 0 0 0"/>
      {_mesh_geom("goose_leg", "0.98 0.46 0.04 1", name="goose_leg_l_visual", pos="-0.02 0.075 0.11")}
      {_mesh_geom("goose_leg", "0.98 0.46 0.04 1", name="goose_leg_r_visual", pos="-0.02 -0.075 0.11")}
      {_mesh_geom("goose_foot", "0.98 0.46 0.04 1", name="goose_shoe_l_visual", pos="0.02 0.075 0.014")}
      {_mesh_geom("goose_foot", "0.98 0.46 0.04 1", name="goose_shoe_r_visual", pos="0.02 -0.075 0.014")}
      {_mesh_geom("goose_body", "0.99 0.99 1.00 1", name="goose_mesh_body")}
      {_mesh_geom("goose_wing_l", "0.94 0.94 0.96 1", name="goose_wing_l_mesh")}
      {_mesh_geom("goose_wing_r", "0.94 0.94 0.96 1", name="goose_wing_r_mesh")}
      {_mesh_geom("goose_beak", "0.98 0.46 0.04 1", name="goose_mesh_beak")}
      {_mesh_geom("goose_eyes", "0.06 0.06 0.08 1", name="goose_mesh_eyes")}
    </body>
    """


def _cinema_dog_xml() -> str:
    conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_ROAD | BIT_PROP
    return f"""
    <body name="dog" pos="75.000 -4.680 0.000" quat="{_yaw_quat(0.0)}" gravcomp="1">
      <freejoint name="dog_free"/>
      <inertial pos="0.04 0 0.26" mass="18.0" diaginertia="1.4 1.8 1.2"/>
      <geom name="dog_hull" type="box" pos="0.06 0 0.28" size="0.38 0.16 0.28"
            contype="{BIT_PEDESTRIAN}" conaffinity="{conaff}" rgba="0 0 0 0"/>
      {_mesh_geom("dog_leg", "0.52 0.34 0.18 1", name="dog_leg_l_visual", pos="0.16 0.073 0.10")}
      {_mesh_geom("dog_leg", "0.52 0.34 0.18 1", name="dog_leg_r_visual", pos="0.16 -0.073 0.10")}
      {_mesh_geom("dog_leg", "0.48 0.30 0.16 1", name="dog_shoe_l_visual", pos="-0.21 0.073 0.10")}
      {_mesh_geom("dog_leg", "0.48 0.30 0.16 1", name="dog_shoe_r_visual", pos="-0.21 -0.073 0.10")}
      {_mesh_geom("dog_body", "0.58 0.38 0.21 1")}
      {_mesh_geom("dog_head_ears", "0.54 0.35 0.19 1")}
      {_mesh_geom("dog_collar", "0.88 0.18 0.16 1")}
      {_mesh_geom("dog_tail", "0.50 0.32 0.17 1", name="dog_tail_mesh", pos="-0.28 0.0 0.35")}
    </body>
    """


def _cinema_construction_xml() -> str:
    conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_PROP
    corner_props: list[str] = []
    for ci, (cx, cy) in enumerate(((-2.75, -0.82), (-2.75, 0.82), (2.75, -0.82), (2.75, 0.82))):
        corner_props.extend((
            _mesh_geom("cone_orange", "0.98 0.42 0.04 1", pos=f"{cx:.2f} {cy:.2f} 0.0"),
            _mesh_geom("cone_stripe", "0.96 0.96 0.97 1", pos=f"{cx:.2f} {cy:.2f} 0.0"),
            _mesh_geom("caution_post", "0.98 0.48 0.05 1", pos=f"{cx:.2f} {cy:.2f} 0.0"),
            _mesh_geom("beacon_base", "0.14 0.15 0.17 1", pos=f"{cx:.2f} {cy:.2f} 0.95"),
            _mesh_geom("beacon_lens", "0.98 0.56 0.04 1", name=f"const_beacon_{ci}", pos=f"{cx:.2f} {cy:.2f} 0.95", material="cinema_emissive"),
            _mesh_geom("beacon_cage", "0.10 0.11 0.13 1", pos=f"{cx:.2f} {cy:.2f} 0.95"),
        ))
    ribbons = "\n      ".join((
        _mesh_geom("caution_ribbon_long", "0.98 0.84 0.06 1", pos="0 0.82 0.78"),
        _mesh_geom("caution_ticks_long", "0.10 0.10 0.12 1", pos="0 0.82 0.78"),
        _mesh_geom("caution_ribbon_long", "0.98 0.84 0.06 1", pos="0 -0.82 0.78"),
        _mesh_geom("caution_ticks_long", "0.10 0.10 0.12 1", pos="0 -0.82 0.78"),
        _mesh_geom("caution_ribbon_short", "0.98 0.84 0.06 1", pos="-2.75 0 0.78"),
        _mesh_geom("caution_ticks_short", "0.10 0.10 0.12 1", pos="-2.75 0 0.78"),
        _mesh_geom("caution_ribbon_short", "0.98 0.84 0.06 1", pos="2.75 0 0.78"),
        _mesh_geom("caution_ticks_short", "0.10 0.10 0.12 1", pos="2.75 0 0.78"),
    ))
    paws = "\n      ".join(
        _mesh_geom("paw_print_decal", "0.18 0.20 0.23 1", name=f"const_paw_{idx}", pos=f"{px:.2f} {py:.2f} 0.052", euler=f"0 0 {0.25 if idx % 2 else -0.15}")
        for idx, (px, py) in enumerate(((-0.48, -0.28), (-0.18, -0.18), (0.12, -0.30), (0.42, -0.17), (0.72, -0.27)))
    )
    return f"""
    <body name="construction" pos="0.000 -40.000 -5.000" mocap="true">
      <geom name="construction_hull" type="box" pos="0 0 0.55" size="2.95 0.90 0.55"
            contype="{BIT_STATIC}" conaffinity="{conaff}" rgba="0 0 0 0"/>
      {_mesh_geom("wet_concrete_slab", "0.34 0.36 0.40 1", pos="0 -0.22 0.00", material="cinema_wet")}
      {paws}
      {_mesh_geom("barricade_orange", "0.96 0.44 0.05 1", pos="-2.65 0 0")}
      {_mesh_geom("barricade_stripe", "0.96 0.96 0.97 1", pos="-2.65 0 0")}
      {_mesh_geom("barricade_orange", "0.96 0.44 0.05 1", pos="2.65 0 0")}
      {_mesh_geom("barricade_stripe", "0.96 0.96 0.97 1", pos="2.65 0 0")}
      {chr(10).join("      " + p for p in corner_props)}
      {ribbons}
      <!-- Worker riding vibrating jackhammer -->
      {_mesh_geom("worker_legs", "0.18 0.24 0.36 1", pos="-1.02 -0.30 0.0")}
      {_mesh_geom("worker_torso", "0.98 0.50 0.05 1", name="const_worker_torso", pos="-1.02 -0.30 0.0")}
      {_mesh_geom("worker_head", "0.88 0.73 0.60 1", name="const_worker_head", pos="-1.02 -0.30 0.0")}
      {_mesh_geom("worker_hardhat", "0.98 0.84 0.08 1", name="const_worker_hat", pos="-1.02 -0.30 0.0")}
      {_mesh_geom("jackhammer_bit", "0.74 0.76 0.80 1", name="const_jackhammer_bit", pos="-0.82 -0.30 0.0")}
      {_mesh_geom("jackhammer_body", "0.14 0.15 0.17 1", name="const_jackhammer_body", pos="-0.82 -0.30 0.0")}
      {_mesh_geom("jackhammer_handle", "0.95 0.76 0.08 1", name="const_jackhammer_bar", pos="-0.82 -0.30 0.0")}
      <!-- Manager holding clipboard reacting to dog paw prints in fresh wet concrete -->
      {_mesh_geom("manager_legs", "0.22 0.24 0.28 1", pos="1.10 -0.25 0.0", euler="0 0 3.14159")}
      {_mesh_geom("manager_vest", "0.94 0.88 0.10 1", pos="1.10 -0.25 0.0", euler="0 0 3.14159")}
      {_mesh_geom("manager_head", "0.86 0.70 0.58 1", pos="1.10 -0.25 0.0", euler="0 0 3.14159")}
      {_mesh_geom("manager_hardhat", "0.96 0.96 0.98 1", pos="1.10 -0.25 0.0", euler="0 0 3.14159")}
      {_mesh_geom("manager_react_arms", "0.90 0.91 0.93 1", name="const_manager_arms", pos="1.10 -0.25 0.0", euler="0 0 3.14159")}
      {_mesh_geom("clipboard_board", "0.62 0.44 0.24 1", pos="0.82 -0.32 1.06", euler="0 0.45 3.14159")}
      {_mesh_geom("clipboard_paper", "0.98 0.98 0.99 1", pos="0.82 -0.32 1.06", euler="0 0.45 3.14159")}
    </body>
    """


def _cinema_scenery_dressing_xml() -> str:
    """Rich street dressing: chain-link park, slide, swing, benches, hydrants, bins, lamps, trees, storefronts."""
    parts: list[str] = []
    pg = v2.WORLD.playground
    gx, _ = v2.WORLD.playground_gate
    fence_conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_PROP

    # Playground chain-link fence panels around grass + physical invisible colliders preserved
    parts.append(f"""
    <body name="playground" pos="0 0 0">
      <geom name="playground_grass" type="box" pos="59.00 -10.00 0.05" size="5.00 4.00 0.05"
            contype="{BIT_PROP}" conaffinity="{BIT_PROP}" material="cinema_matte" rgba="0.28 0.54 0.28 1"/>
      <geom type="box" pos="{gx:.2f} -6.00 0.055" size="0.85 0.45 0.055" contype="0" conaffinity="0" rgba="0.64 0.60 0.54 1"/>
      <geom name="playground_fence_s" type="box" pos="59.00 -13.95 0.65" size="5.00 0.05 0.55" contype="{BIT_STATIC}" conaffinity="{fence_conaff}" rgba="0 0 0 0"/>
      <geom name="playground_fence_w" type="box" pos="54.05 -10.00 0.65" size="0.05 3.90 0.55" contype="{BIT_STATIC}" conaffinity="{fence_conaff}" rgba="0 0 0 0"/>
      <geom name="playground_fence_e" type="box" pos="63.95 -10.00 0.65" size="0.05 3.90 0.55" contype="{BIT_STATIC}" conaffinity="{fence_conaff}" rgba="0 0 0 0"/>
      <geom name="playground_fence_n_left" type="box" pos="55.30 -6.05 0.65" size="1.30 0.05 0.55" contype="{BIT_STATIC}" conaffinity="{fence_conaff}" rgba="0 0 0 0"/>
      <geom name="playground_fence_n_right" type="box" pos="61.20 -6.05 0.65" size="2.80 0.05 0.55" contype="{BIT_STATIC}" conaffinity="{fence_conaff}" rgba="0 0 0 0"/>
      <geom name="playground_gate_post_l" type="box" pos="{gx - 0.90:.2f} -6.05 0.72" size="0.10 0.10 0.62" contype="{BIT_STATIC}" conaffinity="{fence_conaff}" rgba="0 0 0 0"/>
      <geom name="playground_gate_post_r" type="box" pos="{gx + 0.90:.2f} -6.05 0.72" size="0.10 0.10 0.62" contype="{BIT_STATIC}" conaffinity="{fence_conaff}" rgba="0 0 0 0"/>
      {_mesh_geom("gate_post", "0.52 0.34 0.20 1", pos=f"{gx - 0.90:.2f} -6.05 0.08")}
      {_mesh_geom("gate_post", "0.52 0.34 0.20 1", pos=f"{gx + 0.90:.2f} -6.05 0.08")}
    </body>""")
    # Chain-link panels around perimeter
    for fx in range(54, 64):
        if not (56.6 < fx + 0.5 < 58.4):
            parts.append(_mesh_geom("chainlink_frame", "0.56 0.60 0.64 1", pos=f"{fx + 0.5:.2f} -6.05 0.08"))
            parts.append(_mesh_geom("chainlink_mesh", "0.70 0.74 0.78 1", pos=f"{fx + 0.5:.2f} -6.05 0.08"))
        parts.append(_mesh_geom("chainlink_frame", "0.56 0.60 0.64 1", pos=f"{fx + 0.5:.2f} -13.95 0.08"))
        parts.append(_mesh_geom("chainlink_mesh", "0.70 0.74 0.78 1", pos=f"{fx + 0.5:.2f} -13.95 0.08"))
    for fy in range(-14, -6):
        parts.append(_mesh_geom("chainlink_frame", "0.56 0.60 0.64 1", pos=f"54.05 {fy + 0.5:.2f} 0.08", euler="0 0 1.5708"))
        parts.append(_mesh_geom("chainlink_mesh", "0.70 0.74 0.78 1", pos=f"54.05 {fy + 0.5:.2f} 0.08", euler="0 0 1.5708"))
        parts.append(_mesh_geom("chainlink_frame", "0.56 0.60 0.64 1", pos=f"63.95 {fy + 0.5:.2f} 0.08", euler="0 0 1.5708"))
        parts.append(_mesh_geom("chainlink_mesh", "0.70 0.74 0.78 1", pos=f"63.95 {fy + 0.5:.2f} 0.08", euler="0 0 1.5708"))

    # Playground swing + slide
    parts.append(f"""
    <body name="playground_swing" pos="61.60 -11.90 0.10">
      <geom name="playground_swing_frame" type="box" pos="0 0 2.22" size="1.32 0.07 0.07" contype="{BIT_STATIC}" conaffinity="{fence_conaff}" rgba="0 0 0 0"/>
      {_mesh_geom("dressing_swing_frame", "0.88 0.28 0.18 1")}
      {_mesh_geom("dressing_swing_seats", "0.14 0.44 0.86 1")}
    </body>
    <body name="playground_slide" pos="55.60 -11.70 0.10">
      {_mesh_geom("dressing_slide_frame", "0.58 0.38 0.22 1")}
      {_mesh_geom("dressing_slide_chute", "0.18 0.58 0.84 1")}
    </body>
    <body name="football" pos="58.10 -9.60 0.19" euler="0.20 0.25 0.70">
      <freejoint name="football_free"/>
      <inertial pos="0 0 0" mass="0.42" diaginertia="0.002 0.004 0.004"/>
      <geom name="football_hull" type="ellipsoid" size="0.145 0.088 0.088" solref="0.008 0.55"
            contype="{BIT_PROP}" conaffinity="{BIT_ROAD | BIT_STATIC | BIT_EGO | BIT_TRAFFIC | BIT_PEDESTRIAN | BIT_PROP}" rgba="0 0 0 0"/>
      {_mesh_geom("football", "0.54 0.26 0.10 1")}
      {_mesh_geom("football_laces", "0.96 0.96 0.96 1")}
    </body>""")

    # Crosswalk pedestrian poles & signals
    parts.append(_mesh_geom("crosswalk_pole", "0.28 0.30 0.34 1", pos="26.1 -5.85 0.12"))
    parts.append(_mesh_geom("crosswalk_ped_head", "0.16 0.17 0.20 1", pos="26.1 -5.85 0.12", euler="0 0 1.5708"))
    parts.append(_mesh_geom("crosswalk_button", "0.94 0.78 0.14 1", pos="26.1 -5.85 0.12", euler="0 0 1.5708"))
    parts.append(_mesh_geom("crosswalk_pole", "0.28 0.30 0.34 1", pos="44.0 5.85 0.12"))
    parts.append(_mesh_geom("crosswalk_ped_head", "0.16 0.17 0.20 1", pos="44.0 5.85 0.12", euler="0 0 -1.5708"))

    # Streetlamps, hydrants, benches, trash bins
    for lx in (-4.0, 22.0, 48.0, 74.0, 100.0):
        for ly, lyaw in ((-5.75, 0.0), (5.75, math.pi)):
            parts.append(_mesh_geom("dressing_lamp_pole", "0.26 0.28 0.32 1", pos=f"{lx:.1f} {ly:.2f} 0.12", euler=f"0 0 {lyaw:.4f}"))
            parts.append(_mesh_geom("dressing_lamp_head", "0.20 0.22 0.26 1", pos=f"{lx:.1f} {ly:.2f} 0.12", euler=f"0 0 {lyaw:.4f}"))
            parts.append(_mesh_geom("dressing_lamp_bulb", "0.98 0.94 0.78 1", name=f"lamp_bulb_{int(lx)}_{'s' if ly < 0 else 'n'}",
                                    pos=f"{lx:.1f} {ly:.2f} 0.12", euler=f"0 0 {lyaw:.4f}", material="cinema_emissive"))
    for hx, hy in ((18.0, -5.85), (71.5, -5.85), (46.0, 5.85)):
        parts.append(_mesh_geom("dressing_hydrant", "0.86 0.18 0.14 1", pos=f"{hx:.1f} {hy:.2f} 0.12"))
    for bx, by, byaw in ((21.5, -6.4, 1.5708), (47.5, -6.4, 1.5708), (68.0, -6.4, 1.5708), (62.0, 6.4, -1.5708)):
        parts.append(_mesh_geom("dressing_bench_wood", "0.58 0.38 0.22 1", pos=f"{bx:.1f} {by:.2f} 0.12", euler=f"0 0 {byaw:.4f}"))
        parts.append(_mesh_geom("dressing_bench_iron", "0.18 0.20 0.23 1", pos=f"{bx:.1f} {by:.2f} 0.12", euler=f"0 0 {byaw:.4f}"))
    for rx, ry in ((23.8, -6.1), (45.2, -6.1), (65.5, -6.1), (41.0, 6.1)):
        parts.append(_mesh_geom("dressing_trash_bin", "0.20 0.36 0.30 1", pos=f"{rx:.1f} {ry:.2f} 0.12"))
        parts.append(_mesh_geom("dressing_trash_lid", "0.14 0.16 0.18 1", pos=f"{rx:.1f} {ry:.2f} 0.12"))

    # Stylized low-poly boulevard trees (muted sage leaves so hazards pop!)
    sage_tones = ("0.26 0.50 0.30 1", "0.32 0.56 0.34 1", "0.24 0.46 0.29 1")
    for idx, (tx, ty) in enumerate(((-10.0, -10.5), (12.0, -10.5), (49.5, -10.5), (71.5, -10.5), (94.0, -10.5),
                                     (-8.0, 10.5), (14.0, 10.5), (50.0, 10.5), (72.0, 10.5), (95.0, 10.5))):
        parts.append(_mesh_geom("tree_trunk", "0.40 0.27 0.17 1", pos=f"{tx:.1f} {ty:.1f} 0.10"))
        parts.append(_mesh_geom("tree_canopy", sage_tones[idx % len(sage_tones)], pos=f"{tx:.1f} {ty:.1f} 0.10", euler=f"0 0 {0.7 * idx:.2f}"))

    # Enrich existing storefronts with crisp low-poly awnings, recessed window frames, doors, rooftop AC
    b_specs = (
        _BuildingSpec(-6.0, -19.50, 10.0, 4.50, 16.0, "0.66 0.45 0.38 1", "0.42 0.28 0.24 1"),
        _BuildingSpec(14.5, -19.25, 8.5, 4.25, 13.5, "0.75 0.69 0.58 1", "0.52 0.46 0.38 1"),
        _BuildingSpec(57.0, -20.00, 10.5, 4.50, 17.5, "0.50 0.56 0.64 1", "0.32 0.37 0.43 1"),
        _BuildingSpec(86.0, -19.50, 16.0, 4.50, 20.0, "0.64 0.67 0.71 1", "0.36 0.40 0.45 1"),
        _BuildingSpec(-5.5, 19.00, 10.5, 4.50, 17.0, "0.52 0.57 0.64 1", "0.34 0.38 0.44 1"),
        _BuildingSpec(15.0, 18.75, 8.0, 4.25, 14.5, "0.64 0.44 0.36 1", "0.42 0.27 0.23 1"),
        _BuildingSpec(58.5, 19.00, 12.0, 4.50, 16.0, "0.73 0.67 0.56 1", "0.48 0.43 0.36 1"),
        _BuildingSpec(88.5, 19.25, 15.5, 4.75, 18.5, "0.46 0.51 0.57 1", "0.28 0.32 0.38 1"),
    )
    awning_cols = ("0.76 0.28 0.24 1", "0.22 0.48 0.56 1", "0.78 0.56 0.20 1", "0.24 0.46 0.34 1")
    for b_idx, b in enumerate(b_specs):
        road_wall_y = b.cy + (b.hy if b.cy < 0 else -b.hy)
        wall_yaw = math.pi if b.cy < 0 else 0.0
        parts.append(_mesh_geom("rooftop_ac", "0.60 0.64 0.68 1", pos=f"{b.cx + 2.5:.2f} {b.cy:.2f} {b.height:.2f}"))
        parts.append(_mesh_geom("doorway", b.trim_rgba, pos=f"{b.cx:.2f} {road_wall_y:.2f} 0.10"))
        for ax in (b.cx - 3.0, b.cx + 3.0):
            parts.append(_mesh_geom("awning", awning_cols[b_idx % len(awning_cols)], pos=f"{ax:.2f} {road_wall_y:.2f} 2.65", euler=f"0 0 {wall_yaw:.4f}"))
        for wx in range(int(b.cx - b.hx + 3), int(b.cx + b.hx - 2), 4):
            parts.append(_mesh_geom("window_frame", b.trim_rgba, pos=f"{wx:.1f} {road_wall_y:.2f} 4.2"))
            if b.height > 14.0:
                parts.append(_mesh_geom("window_frame", b.trim_rgba, pos=f"{wx:.1f} {road_wall_y:.2f} 7.4"))

    # Hidden crash-site scattered debris container + wall crack (positioned by ReplayScene on collision!)
    parts.append(f"""
    <body name="cinema_debris" pos="0.0 -80.0 -5.0">
      {_mesh_geom("debris_bumper_chunk", "0.14 0.15 0.17 1", name="debris_chunk_0", pos="-0.45 0.35 0.0")}
      {_mesh_geom("debris_wheel_loose", "0.10 0.10 0.11 1", name="debris_chunk_1", pos="0.55 -0.45 0.0")}
      {_mesh_geom("debris_shards", "0.42 0.72 0.88 0.85", name="debris_chunk_2", pos="0.10 0.12 0.0", material="cinema_glass")}
      {_mesh_geom("masonry_rubble", "0.52 0.44 0.38 1", name="debris_rubble_0", pos="0.0 -0.20 0.0")}
      {_mesh_geom("wall_impact_crack", "0.12 0.12 0.14 1", name="debris_wall_crack", pos="0.0 0.0 0.40")}
    </body>
    <body name="cinema_uturn_props" pos="0.0 -80.0 -5.0">
      {_mesh_geom("dropped_phone", "0.14 0.15 0.18 1", name="uturn_phone_body", pos="0 0 0.0")}
      {_mesh_geom("dropped_phone_screen", "0.35 0.88 0.98 1", name="uturn_phone_screen", pos="0 0 0.0", material="cinema_emissive")}
      {_mesh_geom("coffee_cup", "0.82 0.70 0.52 1", name="uturn_coffee_body", pos="0.28 -0.10 0.0")}
      {_mesh_geom("coffee_cup_lid", "0.20 0.14 0.10 1", name="uturn_coffee_lid", pos="0.28 -0.10 0.0")}
    </body>""")
    return "\n    ".join(parts)


def build_cinema_scene_xml(
    enable_potholes: bool = False,
    *,
    shadowsize: int = 4096,
    offsamples: int = 4,
) -> str:
    """Assemble full low-poly Art-of-Rally / Untitled-Goose-Game Cinema MJCF preserving physics alignment."""
    ego_cameras = (
        '<camera name="driver_pov" pos="0.95 0.25 0.95" xyaxes="0 -1 0 0 0 1"/>\n      '
        '<camera name="chase" pos="-7.50 0.0 3.00" xyaxes="0 -1 0 0.22 0 0.975"/>\n      '
        '<camera name="rearview" pos="0.45 0.0 1.12" xyaxes="0 1 0 0 0 1"/>'
    )
    ego_x, ego_y = v2.WORLD.ego_spawn
    car_conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_STATIC | BIT_PROP

    ego_body, ego_act = _cinema_car_xml(
        v2.EGO_BODY, ego_x, ego_y, 0.0, CarAppearance("0.08 0.42 0.94 1", "0.06 0.30 0.72 1"),
        "ego", BIT_EGO, BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_STATIC | BIT_PROP, cameras_xml=ego_cameras,
    )
    tail_body, tail_act = _cinema_car_xml("tailgater", -4.5, v2.WORLD.right_lane_y, 0.0, TAILGATER_STYLE, "sedan", BIT_TRAFFIC, car_conaff)
    runner_body, runner_act = _cinema_car_xml("runner", 32.5, 13.0, -0.5 * math.pi, CarAppearance("0.92 0.20 0.14 1", "0.70 0.12 0.08 1"), "suv", BIT_TRAFFIC, car_conaff)
    runner2_body, runner2_act = _cinema_car_xml("runner2", 37.5, -12.5, 0.5 * math.pi, RUNNER2_STYLE, "suv", BIT_TRAFFIC, car_conaff)
    oncoming_body, oncoming_act = _cinema_car_xml("oncoming", 88.0, v2.WORLD.left_lane_y, math.pi, ONCOMING_STYLE, "sedan", BIT_TRAFFIC, car_conaff, has_highbeams=True)
    oncoming2_body, oncoming2_act = _cinema_car_xml("oncoming2", 112.0, v2.WORLD.left_lane_y, math.pi, CarAppearance("0.74 0.62 0.22 1", "0.52 0.42 0.14 1"), "sedan", BIT_TRAFFIC, car_conaff)

    puller_specs = (
        ("puller_0", 66.5, 4.50, math.pi, "sedan", CarAppearance("0.32 0.56 0.78 1", "0.22 0.42 0.62 1")),
        ("puller_1", 75.5, -4.55, 0.0, "pickup", CarAppearance("0.68 0.28 0.36 1", "0.52 0.18 0.26 1")),
        ("puller_2", 84.0, 4.50, math.pi, "suv", CarAppearance("0.28 0.64 0.54 1", "0.18 0.48 0.40 1")),
        ("puller_3", 93.0, -4.55, 0.0, "sedan", CarAppearance("0.74 0.66 0.48 1", "0.56 0.50 0.34 1")),
        ("puller_4", 102.0, 4.50, math.pi, "pickup", CarAppearance("0.52 0.44 0.74 1", "0.38 0.30 0.56 1")),
    )
    puller_bodies, puller_acts = [], []
    for pname, px, py, pyaw, pvar, pstyle in puller_specs:
        pb, pa = _cinema_car_xml(pname, px, py, pyaw, pstyle, pvar, BIT_TRAFFIC, car_conaff)
        puller_bodies.append(pb)
        puller_acts.append(pa)

    cyc_specs = (
        ("cross_cyc", 30.8, 7.6, -0.5 * math.pi, "0.96 0.88 0.14 1", "0.18 0.72 0.88 1", "0.95 0.95 0.97 1"),
        ("cyc_0", 67.5, -2.5, 0.0, "0.88 0.24 0.64 1", "0.20 0.80 0.54 1", "0.95 0.95 0.97 1"),
        ("cyc_1", 77.5, -2.2, 0.0, "0.94 0.36 0.14 1", "0.18 0.48 0.90 1", "0.22 0.24 0.28 1"),
        ("cyc_2", 85.0, 3.15, math.pi, "0.14 0.78 0.62 1", "0.90 0.82 0.18 1", "0.95 0.95 0.97 1"),
        ("cyc_3", 95.0, -2.4, 0.0, "0.78 0.20 0.24 1", "0.24 0.62 0.90 1", "0.95 0.95 0.97 1"),
    )
    cyc_bodies, cyc_acts = [], []
    for cname, cx, cy, cyaw, jersey, frame, helmet in cyc_specs:
        cb, ca = _cinema_cyclist_xml(cname, cx, cy, cyaw, jersey, frame, helmet)
        cyc_bodies.append(cb)
        cyc_acts.append(ca)

    dad_cam = '<camera name="dad_pov" pos="0.16 0.0 1.66" xyaxes="0 -1 0 0 0 1"/>'
    human_specs = (
        _HumanSpec("kid_0", 56.2, -8.5, 0.10, -0.60, 1.22, 34.0, 0.20,
                   "0.96 0.78 0.12 1", "0.18 0.30 0.54 1", "0.88 0.72 0.60 1", "0.24 0.16 0.10 1",
                   arm_lift=0.28, cap_rgba="0.16 0.34 0.74 1"),
        _HumanSpec("kid_1", 59.8, -10.8, 0.10, 2.50, 1.18, 32.0, 0.20,
                   "0.20 0.76 0.34 1", "0.20 0.22 0.26 1", "0.86 0.70 0.58 1", "0.52 0.36 0.20 1",
                   arm_lift=0.32),
        _HumanSpec("dad", 56.9, -7.8, 0.10, -0.85, 1.80, 78.0, 0.25,
                   "0.17 0.34 0.58 1", "0.62 0.54 0.40 1", "0.87 0.71 0.59 1", "0.20 0.15 0.11 1",
                   arm_lift=0.12, camera_xml=dad_cam),
        _HumanSpec("mom", 55.5, -11.5, 0.10, 0.45, 1.66, 64.0, 0.23,
                   "0.84 0.30 0.38 1", "0.18 0.26 0.42 1", "0.89 0.74 0.62 1", "0.46 0.28 0.16 1",
                   arm_lift=0.14),
        _HumanSpec("ped_0", 43.2, 6.6, 0.12, -0.5 * math.pi, 1.72, 72.0, 0.24,
                   "0.14 0.58 0.68 1", "0.18 0.20 0.25 1", "0.88 0.73 0.62 1", "0.18 0.14 0.11 1",
                   arm_lift=0.14),
        _HumanSpec("ped_1", 26.8, -6.3, 0.12, math.pi / 2, 1.75, 74.0, 0.25,
                   "0.94 0.86 0.18 1", "0.18 0.30 0.54 1", "0.88 0.72 0.60 1", "0.22 0.16 0.12 1",
                   arm_lift=0.20, vest_rgba="0.98 0.44 0.08 1"),
    )
    human_bodies = "".join(_cinema_human_xml(spec) for spec in human_specs)
    mesh_assets = "\n    ".join(
        f'<mesh name="{alias}" file="{_MESH_ROOT / rel}" inertia="shell"/>'
        for alias, rel in _CINEMA_OBJ_ASSETS
    )

    return f"""<mujoco model="streetcraft_v2_cinema">
  <compiler angle="radian"/>
  <option timestep="{v2.PHYSICS_DT:.6f}" integrator="implicitfast"/>
  <visual>
    <global offwidth="1920" offheight="1080" fovy="48"/>
    <quality shadowsize="{int(shadowsize)}" offsamples="{int(offsamples)}"/>
    <headlight ambient="0.40 0.42 0.45" diffuse="0.46 0.46 0.44" specular="0.04 0.04 0.04"/>
    <map znear="0.002" zfar="18.0" fogstart="3.5" fogend="12.0"/>
    <rgba fog="0.78 0.86 0.94 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.38 0.64 0.88" rgb2="0.88 0.91 0.95" width="256" height="256"/>
    <texture name="asphalt_tex" type="2d" builtin="flat" rgb1="0.19 0.20 0.22" width="64" height="64"/>
    <material name="asphalt_mat" texture="asphalt_tex" reflectance="0.0" shininess="0.04" specular="0.02"/>
    <material name="cinema_matte" reflectance="0.0" shininess="0.02" specular="0.02"/>
    <material name="cinema_glass" reflectance="0.10" shininess="0.30" specular="0.28"/>
    <material name="cinema_emissive" emission="0.55" shininess="0.0" specular="0.0"/>
    <material name="cinema_wet" reflectance="0.24" shininess="0.55" specular="0.45"/>
    {mesh_assets}
  </asset>
  <worldbody>
    <light name="sun" pos="30 22 58" dir="0.18 -0.26 -0.95" directional="true"
           diffuse="0.96 0.92 0.84" specular="0.06 0.06 0.06" castshadow="true"/>
    <camera name="birdseye" pos="55.0 -14.0 65.0" xyaxes="1 0 0 0 0.9817 0.1904"/>
    <geom name="road_ground" type="plane" size="250 150 0.1"
          contype="{BIT_ROAD}" conaffinity="{BIT_TIRE | BIT_PEDESTRIAN | BIT_PROP}"
          material="asphalt_mat" friction="0.95 0.003 0.0005"/>
    {_v2_terrain_and_markings_xml()}
    {_v2_buildings_xml()}
    {_v2_signals_xml()}
    {_cinema_scenery_dressing_xml()}
    {_cinema_van_xml()}
    {_cinema_parked_cars_xml()}
    {_v2_potholes_xml(enable_potholes)}
    {ego_body}
    {tail_body}
    {runner_body}
    {runner2_body}
    {oncoming_body}
    {oncoming2_body}
    {"".join(puller_bodies)}
    {"".join(cyc_bodies)}
    {human_bodies}
    {_cinema_goose_xml()}
    {_cinema_dog_xml()}
    {_cinema_construction_xml()}
  </worldbody>
  <actuator>
    {ego_act}
    {tail_act}
    {runner_act}
    {runner2_act}
    {oncoming_act}
    {oncoming2_act}
    {"".join(puller_acts)}
    {"".join(cyc_acts)}
  </actuator>
</mujoco>
"""
