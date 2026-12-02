"""Programmatic MuJoCo MJCF builder for the 2-lane city street and actors."""

from __future__ import annotations

from dataclasses import dataclass

from streetcraft.config import (
    BIT_CYCLIST,
    BIT_EGO,
    BIT_PEDESTRIAN,
    BIT_ROAD,
    BIT_STATIC,
    BIT_TIRE,
    BIT_TRAFFIC,
    RoadSpec,
    ScenarioConfig,
)


@dataclass(frozen=True)
class CarAppearance:
    """Visual styling parameters for a 4-wheel MuJoCo passenger car."""

    body_rgba: str
    accent_rgba: str
    glass_rgba: str = "0.10 0.14 0.18 1"
    trim_rgba: str = "0.12 0.13 0.15 1"


EGO_STYLE = CarAppearance(
    body_rgba="0.11 0.44 0.88 1",
    accent_rgba="0.08 0.34 0.72 1",
)
TAILGATER_STYLE = CarAppearance(
    body_rgba="0.93 0.56 0.08 1",
    accent_rgba="0.78 0.42 0.05 1",
)
ONCOMING_STYLE = CarAppearance(
    body_rgba="0.16 0.62 0.46 1",
    accent_rgba="0.11 0.48 0.35 1",
)
RUNNER_STYLE = CarAppearance(
    body_rgba="0.82 0.14 0.18 1",
    accent_rgba="0.64 0.09 0.13 1",
)


def _car_xml(
    name: str,
    x: float,
    y: float,
    yaw_quat: str,
    style: CarAppearance,
    chassis_contype: int,
    chassis_conaffinity: int,
    is_suv: bool = False,
) -> tuple[str, str]:
    """Return (body_xml, actuator_xml) for a realistic 4-wheel freejoint car."""
    cabin_h = 0.28 if is_suv else 0.23
    cabin_len = 1.42 if is_suv else 1.12
    cabin_x = -0.28 if is_suv else -0.18
    body = f"""
    <body name="{name}" pos="{x:.3f} {y:.3f} 0.50" quat="{yaw_quat}">
      <freejoint name="{name}_free"/>
      <inertial pos="0 0 -0.05" mass="1380" diaginertia="460 2200 2400"/>
      <geom name="{name}_hull" type="box" pos="0 0 -0.05" size="2.20 0.90 0.28"
            contype="{chassis_contype}" conaffinity="{chassis_conaffinity}"
            solref="0.008 0.9" solimp="0.92 0.97 0.001"
            friction="0.45 0.01 0.001" rgba="0 0 0 0"/>
      <geom name="{name}_lower_sculpt" type="box" pos="0.0 0 0.01" size="2.18 0.89 0.22"
            contype="0" conaffinity="0" rgba="{style.body_rgba}"/>
      <geom name="{name}_bumper_f" type="box" pos="2.16 0 -0.09" size="0.09 0.86 0.13"
            contype="0" conaffinity="0" rgba="{style.trim_rgba}"/>
      <geom name="{name}_bumper_r" type="box" pos="-2.16 0 -0.09" size="0.09 0.86 0.13"
            contype="0" conaffinity="0" rgba="{style.trim_rgba}"/>
      <geom name="{name}_cabin" type="box" pos="{cabin_x:.2f} 0 {0.22 + cabin_h:.2f}"
            size="{cabin_len:.2f} 0.74 {cabin_h:.2f}"
            contype="0" conaffinity="0" rgba="{style.accent_rgba}"/>
      <geom name="{name}_windshield" type="box" pos="{cabin_x + cabin_len + 0.01:.2f} 0 {0.22 + cabin_h - 0.02:.2f}"
            size="0.05 0.69 {cabin_h - 0.04:.2f}" euler="0 -0.45 0"
            contype="0" conaffinity="0" rgba="{style.glass_rgba}"/>
      <geom name="{name}_rear_glass" type="box" pos="{cabin_x - cabin_len - 0.01:.2f} 0 {0.22 + cabin_h - 0.02:.2f}"
            size="0.05 0.68 {cabin_h - 0.04:.2f}" euler="0 0.42 0"
            contype="0" conaffinity="0" rgba="{style.glass_rgba}"/>
      <geom name="{name}_side_glass" type="box" pos="{cabin_x:.2f} 0 {0.22 + cabin_h + 0.01:.2f}"
            size="{cabin_len - 0.14:.2f} 0.755 {cabin_h - 0.06:.2f}"
            contype="0" conaffinity="0" rgba="{style.glass_rgba}"/>
      <geom name="{name}_headlight_l" type="box" pos="2.19 0.62 0.05" size="0.04 0.18 0.07"
            contype="0" conaffinity="0" rgba="0.98 0.98 0.85 1"/>
      <geom name="{name}_headlight_r" type="box" pos="2.19 -0.62 0.05" size="0.04 0.18 0.07"
            contype="0" conaffinity="0" rgba="0.98 0.98 0.85 1"/>
      <geom name="{name}_brake_l" type="box" pos="-2.19 0.62 0.06" size="0.04 0.20 0.08"
            contype="0" conaffinity="0" rgba="0.38 0.04 0.04 1"/>
      <geom name="{name}_brake_r" type="box" pos="-2.19 -0.62 0.06" size="0.04 0.20 0.08"
            contype="0" conaffinity="0" rgba="0.38 0.04 0.04 1"/>
      <geom name="{name}_mirror_l" type="box" pos="0.58 0.95 0.24" size="0.08 0.11 0.06"
            contype="0" conaffinity="0" rgba="{style.body_rgba}"/>
      <geom name="{name}_mirror_r" type="box" pos="0.58 -0.95 0.24" size="0.08 0.11 0.06"
            contype="0" conaffinity="0" rgba="{style.body_rgba}"/>
      {_wheel_xml(name, 0, 1.35, 0.82, steerable=True)}
      {_wheel_xml(name, 1, 1.35, -0.82, steerable=True)}
      {_wheel_xml(name, 2, -1.35, 0.82, steerable=False)}
      {_wheel_xml(name, 3, -1.35, -0.82, steerable=False)}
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


def _wheel_xml(car_name: str, idx: int, wx: float, wy: float, steerable: bool) -> str:
    steer_joint = (
        f'<joint name="{car_name}_steer{idx}" axis="0 0 1" range="-0.45 0.45" damping="12"/>'
        if steerable
        else ""
    )
    return f"""
      <body pos="{wx:.2f} {wy:.2f} -0.17">
        {steer_joint}
        <inertial pos="0 0 0" mass="4" diaginertia="0.05 0.05 0.05"/>
        <body>
          <joint name="{car_name}_wheel{idx}" axis="0 1 0" damping="0.15"/>
          <geom name="{car_name}_tire{idx}" type="cylinder" size="0.33 0.11"
                quat="0.70710678 0.70710678 0 0" mass="18"
                contype="{BIT_TIRE}" conaffinity="{BIT_ROAD}"
                friction="0.95 0.003 0.0005" condim="3"
                solref="0.015 1.0" solimp="0.9 0.95 0.001"
                rgba="0.11 0.11 0.12 1"/>
          <geom name="{car_name}_rim{idx}" type="cylinder" size="0.20 0.116"
                quat="0.70710678 0.70710678 0 0"
                contype="0" conaffinity="0" rgba="0.72 0.75 0.78 1"/>
        </body>
      </body>
    """


def _cyclist_xml(
    name: str,
    x: float,
    y: float,
    jersey_rgba: str,
    frame_rgba: str,
    with_z_slide: bool = False,
) -> tuple[str, str]:
    """Return (body_xml, actuator_xml) for a moving cyclist with pedaling animation."""
    conaff = BIT_EGO | BIT_TRAFFIC
    z_joint = f'<joint name="{name}_z" type="slide" axis="0 0 1" damping="20"/>' if with_z_slide else ""
    z_act = f'<position name="{name}_z_act" joint="{name}_z" kp="20000" kv="800"/>' if with_z_slide else ""
    body = f"""
    <body name="{name}" pos="{x:.3f} {y:.3f} 0.0" gravcomp="1">
      <joint name="{name}_x" type="slide" axis="1 0 0" damping="15"/>
      <joint name="{name}_y" type="slide" axis="0 1 0" damping="15"/>
      {z_joint}
      <joint name="{name}_yaw" type="hinge" axis="0 0 1" damping="10"/>
      <inertial pos="0 0 0.85" mass="82" diaginertia="18 20 10"/>
      <geom name="{name}_hull" type="box" pos="0 0 0.78" size="0.90 0.34 0.62"
            contype="{BIT_CYCLIST}" conaffinity="{conaff}"
            rgba="0 0 0 0"/>
      <geom type="capsule" fromto="-0.56 0 0.35 0.0 0 0.35" size="0.025" contype="0" conaffinity="0" rgba="0.18 0.20 0.24 1"/>
      <geom type="capsule" fromto="0.0 0 0.35 0.44 0 0.76" size="0.028" contype="0" conaffinity="0" rgba="{frame_rgba}"/>
      <geom type="capsule" fromto="-0.14 0 0.76 0.44 0 0.76" size="0.026" contype="0" conaffinity="0" rgba="{frame_rgba}"/>
      <geom type="capsule" fromto="0.0 0 0.35 -0.16 0 0.84" size="0.026" contype="0" conaffinity="0" rgba="{frame_rgba}"/>
      <geom type="capsule" fromto="0.44 0 0.84 0.56 0 0.35" size="0.024" contype="0" conaffinity="0" rgba="0.18 0.20 0.24 1"/>
      <geom type="capsule" fromto="0.42 -0.25 0.87 0.42 0.25 0.87" size="0.02" contype="0" conaffinity="0" rgba="0.15 0.15 0.16 1"/>
      <geom type="box" pos="-0.17 0 0.88" size="0.12 0.07 0.03" contype="0" conaffinity="0" rgba="0.12 0.12 0.13 1"/>
      <body pos="0.56 0 0.34" gravcomp="1">
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.06 0.06 0.06"/>
        <joint name="{name}_wf" axis="0 1 0"/>
        <geom type="cylinder" size="0.34 0.03" quat="0.70710678 0.70710678 0 0"
              contype="0" conaffinity="0" rgba="0.10 0.10 0.11 1"/>
        <geom type="cylinder" size="0.28 0.032" quat="0.70710678 0.70710678 0 0"
              contype="0" conaffinity="0" rgba="0.76 0.78 0.80 1"/>
      </body>
      <body pos="-0.56 0 0.34" gravcomp="1">
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.06 0.06 0.06"/>
        <joint name="{name}_wr" axis="0 1 0"/>
        <geom type="cylinder" size="0.34 0.03" quat="0.70710678 0.70710678 0 0"
              contype="0" conaffinity="0" rgba="0.10 0.10 0.11 1"/>
        <geom type="cylinder" size="0.28 0.032" quat="0.70710678 0.70710678 0 0"
              contype="0" conaffinity="0" rgba="0.76 0.78 0.80 1"/>
      </body>
      <geom type="capsule" fromto="-0.14 0 0.92 0.14 0 1.38" size="0.16"
            contype="0" conaffinity="0" rgba="{jersey_rgba}"/>
      <geom type="sphere" pos="0.20 0 1.56" size="0.13"
            contype="0" conaffinity="0" rgba="0.96 0.96 0.98 1"/>
      <geom type="capsule" fromto="0.10 0.17 1.33 0.42 0.23 0.89" size="0.045"
            contype="0" conaffinity="0" rgba="{jersey_rgba}"/>
      <geom type="capsule" fromto="0.10 -0.17 1.33 0.42 -0.23 0.89" size="0.045"
            contype="0" conaffinity="0" rgba="{jersey_rgba}"/>
      <body pos="-0.10 0.11 0.88" gravcomp="1">
        <inertial pos="0 0 -0.23" mass="2.0" diaginertia="0.05 0.05 0.02"/>
        <joint name="{name}_leg_l" axis="0 1 0" range="-0.9 0.9"/>
        <geom type="capsule" fromto="0 0 0 0.12 0 -0.46" size="0.065"
              contype="0" conaffinity="0" rgba="0.16 0.18 0.24 1"/>
      </body>
      <body pos="-0.10 -0.11 0.88" gravcomp="1">
        <inertial pos="0 0 -0.23" mass="2.0" diaginertia="0.05 0.05 0.02"/>
        <joint name="{name}_leg_r" axis="0 1 0" range="-0.9 0.9"/>
        <geom type="capsule" fromto="0 0 0 0.12 0 -0.46" size="0.065"
              contype="0" conaffinity="0" rgba="0.16 0.18 0.24 1"/>
      </body>
    </body>
    """
    actuators = f"""
    <velocity name="{name}_vx" joint="{name}_x" kv="1200" ctrlrange="-10 10"/>
    <velocity name="{name}_vy" joint="{name}_y" kv="1200" ctrlrange="-8 8"/>
    {z_act}
    <position name="{name}_yaw_act" joint="{name}_yaw" kp="500" kv="95"/>
    <velocity name="{name}_wf_v" joint="{name}_wf" kv="20"/>
    <velocity name="{name}_wr_v" joint="{name}_wr" kv="20"/>
    <position name="{name}_leg_l_act" joint="{name}_leg_l" kp="80" kv="8"/>
    <position name="{name}_leg_r_act" joint="{name}_leg_r" kp="80" kv="8"/>
    """
    return body, actuators


def _pedestrian_xml(
    name: str,
    x: float,
    y: float,
    yaw: float,
    jacket_rgba: str,
) -> tuple[str, str]:
    """Return (body_xml, actuator_xml) for a walking crosswalk pedestrian."""
    conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_ROAD | BIT_STATIC
    body = f"""
    <body name="{name}" pos="{x:.3f} {y:.3f} 0.0">
      <joint name="{name}_x" type="slide" axis="1 0 0" damping="12"/>
      <joint name="{name}_y" type="slide" axis="0 1 0" damping="12"/>
      <!-- ASSUMPTION: walking support holds the upright body; all support is disabled on vehicle impact. -->
      <joint name="{name}_z" type="slide" axis="0 0 1" damping="30"/>
      <joint name="{name}_yaw" type="hinge" axis="0 0 1" damping="6"/>
      <!-- ASSUMPTION: two passive fall axes permit physical knockdown after balance control is disabled. -->
      <joint name="{name}_roll" type="hinge" axis="1 0 0" damping="2"/>
      <joint name="{name}_pitch" type="hinge" axis="0 1 0" damping="2"/>
      <inertial pos="0 0 0.85" mass="72" diaginertia="10 10 4"/>
      <geom name="{name}_hull" type="cylinder" pos="0 0 0.85" size="0.25 0.72"
            contype="{BIT_PEDESTRIAN}" conaffinity="{conaff}" rgba="0 0 0 0"/>
      <body name="{name}_vis" euler="0 0 {yaw:.3f}">
        <geom type="capsule" fromto="0 0 0.86 0 0 1.40" size="0.16"
              contype="0" conaffinity="0" rgba="{jacket_rgba}"/>
        <geom type="sphere" pos="0 0 1.62" size="0.12"
              contype="0" conaffinity="0" rgba="0.88 0.73 0.62 1"/>
        <geom type="sphere" pos="0 0 1.66" size="0.124"
              contype="0" conaffinity="0" rgba="0.18 0.14 0.11 1"/>
        <body pos="0 0.10 0.86">
          <joint name="{name}_leg_l" axis="0 1 0" range="-0.7 0.7"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.78" size="0.06"
                contype="0" conaffinity="0" rgba="0.16 0.18 0.24 1"/>
        </body>
        <body pos="0 -0.10 0.86">
          <joint name="{name}_leg_r" axis="0 1 0" range="-0.7 0.7"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.78" size="0.06"
                contype="0" conaffinity="0" rgba="0.16 0.18 0.24 1"/>
        </body>
      </body>
    </body>
    """
    actuators = f"""
    <velocity name="{name}_vx" joint="{name}_x" kv="600" ctrlrange="-5 5"/>
    <velocity name="{name}_vy" joint="{name}_y" kv="600" ctrlrange="-5 5"/>
    <!-- ASSUMPTION: height support holds the walking origin at ground level; no escape lift is commanded. -->
    <position name="{name}_z_act" joint="{name}_z" kp="18000" kv="900"/>
    <!-- ASSUMPTION: balance servos hold ordinary walking upright; impact disables their gains and biases. -->
    <position name="{name}_roll_act" joint="{name}_roll" kp="5000" kv="300"/>
    <position name="{name}_pitch_act" joint="{name}_pitch" kp="5000" kv="300"/>
    <position name="{name}_yaw_act" joint="{name}_yaw" kp="200" kv="20"/>
    <position name="{name}_leg_l_act" joint="{name}_leg_l" kp="60" kv="6"/>
    <position name="{name}_leg_r_act" joint="{name}_leg_r" kp="60" kv="6"/>
    """
    return body, actuators


def _parked_car_xml(name: str, x: float, y: float, yaw_deg: float, rgba: str) -> str:
    """Static parked car placed cleanly inside the continuous left/right parking lanes."""
    euler_z = 3.14159 if yaw_deg > 90 else 0.0
    return f"""
    <body name="{name}" pos="{x:.2f} {y:.2f} 0.0" euler="0 0 {euler_z:.5f}">
      <geom name="{name}_hull" type="box" pos="0 0 0.45" size="2.18 0.90 0.28"
            contype="{BIT_STATIC}" conaffinity="{BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST}"
            rgba="{rgba}"/>
      <geom type="box" pos="2.14 0 0.36" size="0.08 0.86 0.13"
            contype="0" conaffinity="0" rgba="0.12 0.13 0.15 1"/>
      <geom type="box" pos="-2.14 0 0.36" size="0.08 0.86 0.13"
            contype="0" conaffinity="0" rgba="0.12 0.13 0.15 1"/>
      <geom type="box" pos="-0.15 0 0.92" size="1.10 0.74 0.22"
            contype="0" conaffinity="0" rgba="{rgba}"/>
      <geom type="box" pos="-0.15 0 0.93" size="0.96 0.755 0.16"
            contype="0" conaffinity="0" rgba="0.12 0.15 0.19 1"/>
      <geom type="cylinder" pos="1.35 0.82 0.33" size="0.33 0.11" quat="0.70710678 0.70710678 0 0"
            contype="0" conaffinity="0" rgba="0.10 0.10 0.11 1"/>
      <geom type="cylinder" pos="1.35 -0.82 0.33" size="0.33 0.11" quat="0.70710678 0.70710678 0 0"
            contype="0" conaffinity="0" rgba="0.10 0.10 0.11 1"/>
      <geom type="cylinder" pos="-1.35 0.82 0.33" size="0.33 0.11" quat="0.70710678 0.70710678 0 0"
            contype="0" conaffinity="0" rgba="0.10 0.10 0.11 1"/>
      <geom type="cylinder" pos="-1.35 -0.82 0.33" size="0.33 0.11" quat="0.70710678 0.70710678 0 0"
            contype="0" conaffinity="0" rgba="0.10 0.10 0.11 1"/>
    </body>
    """


def _street_markings_xml(road: RoadSpec) -> str:
    """Generate consistent 2-lane + bilateral parking lines, intersection, and crosswalks."""
    parts: list[str] = []

    seg1_end = road.near_crosswalk_x_start - 0.8
    seg1_cx = 0.5 * (road.x_min + seg1_end)
    seg1_hx = 0.5 * (seg1_end - road.x_min)

    seg2_start = road.far_crosswalk_x_end + 0.8
    seg2_cx = 0.5 * (seg2_start + road.x_max)
    seg2_hx = 0.5 * (road.x_max - seg2_start)

    for cx, hx in ((seg1_cx, seg1_hx), (seg2_cx, seg2_hx)):
        for dy in (-0.09, 0.09):
            parts.append(
                f'<geom type="box" pos="{cx:.2f} {dy:.2f} 0.004" size="{hx:.2f} 0.05 0.004" '
                'contype="0" conaffinity="0" rgba="0.95 0.76 0.14 1"/>'
            )

    for cx, hx in ((seg1_cx, seg1_hx), (seg2_cx, seg2_hx)):
        for y_edge in (-3.62, 3.62):
            parts.append(
                f'<geom type="box" pos="{cx:.2f} {y_edge:.2f} 0.004" size="{hx:.2f} 0.06 0.004" '
                'contype="0" conaffinity="0" rgba="0.92 0.93 0.95 1"/>'
            )

    for x_tick in list(range(-32, 20, 7)) + [53.5, 81.2, 89.8, 98.5, 107.0, 115.0]:
        for y_tick, y_dir in ((-4.80, -1.0), (4.80, 1.0)):
            parts.append(
                f'<geom type="box" pos="{x_tick:.2f} {y_tick + y_dir * 0.6:.2f} 0.003" size="0.05 0.60 0.003" '
                'contype="0" conaffinity="0" rgba="0.70 0.72 0.75 1"/>'
            )

    # Downstream ~14.1 m open curb zone brackets between parked cars for sidewalk-biker dart & curb margin.
    for bay_edge_x in (road.parking_bay_x_start, road.parking_bay_x_end):
        parts.append(
            f'<geom type="box" pos="{bay_edge_x:.2f} -4.80 0.004" size="0.06 1.20 0.004" '
            'contype="0" conaffinity="0" rgba="0.22 0.86 0.76 1"/>'
        )
    parts.append(
        f'<geom type="box" pos="{road.parking_bay_x:.2f} -3.62 0.005" size="{0.5 * (road.parking_bay_x_end - road.parking_bay_x_start):.2f} 0.07 0.004" '
        'contype="0" conaffinity="0" rgba="0.22 0.86 0.76 1"/>'
    )

    parts.append(
        f'<geom type="box" pos="{road.stop_bar_x:.2f} -1.80 0.005" size="0.22 1.72 0.005" '
        'contype="0" conaffinity="0" rgba="0.95 0.95 0.96 1"/>'
    )
    parts.append(
        f'<geom type="box" pos="{road.far_crosswalk_x_end + 1.1:.2f} 1.80 0.005" size="0.22 1.72 0.005" '
        'contype="0" conaffinity="0" rgba="0.95 0.95 0.96 1"/>'
    )

    for cw_start, cw_end in (
        (road.near_crosswalk_x_start, road.near_crosswalk_x_end),
        (road.far_crosswalk_x_start, road.far_crosswalk_x_end),
    ):
        cw_cx = 0.5 * (cw_start + cw_end)
        cw_hx = 0.5 * (cw_end - cw_start)
        for idx in range(12):
            sy = -5.20 + idx * 0.95
            parts.append(
                f'<geom type="box" pos="{cw_cx:.2f} {sy:.2f} 0.005" size="{cw_hx:.2f} 0.24 0.005" '
                'contype="0" conaffinity="0" rgba="0.95 0.96 0.97 1"/>'
            )

    cross_cx = 0.5 * (road.cross_street_x_start + road.cross_street_x_end)
    cross_hx = 0.5 * (road.cross_street_x_end - road.cross_street_x_start)
    parts.append(
        f'<geom type="box" pos="{cross_cx:.2f} 0 0.001" size="{cross_hx:.2f} 55.0 0.001" '
        'contype="0" conaffinity="0" rgba="0.16 0.17 0.19 1"/>'
    )
    for dx in (-0.09, 0.09):
        for cy_c, cy_h in ((-32.5, 22.5), (32.5, 22.5)):
            parts.append(
                f'<geom type="box" pos="{cross_cx + dx:.2f} {cy_c:.2f} 0.004" size="0.05 {cy_h:.2f} 0.004" '
                'contype="0" conaffinity="0" rgba="0.95 0.76 0.14 1"/>'
            )

    for cw_y in (-7.6, 7.6):
        for idx in range(13):
            sx = 31.0 + idx * 1.0
            parts.append(
                f'<geom type="box" pos="{sx:.2f} {cw_y:.2f} 0.005" size="0.24 1.35 0.005" '
                'contype="0" conaffinity="0" rgba="0.95 0.96 0.97 1"/>'
            )
    parts.append(
        '<geom type="box" pos="32.5 9.8 0.005" size="2.4 0.22 0.005" '
        'contype="0" conaffinity="0" rgba="0.95 0.95 0.96 1"/>'
    )
    parts.append(
        '<geom type="box" pos="41.5 -9.8 0.005" size="2.4 0.22 0.005" '
        'contype="0" conaffinity="0" rgba="0.95 0.95 0.96 1"/>'
    )

    return "\n      ".join(parts)


def _curbs_and_sidewalks_xml(road: RoadSpec) -> str:
    """Create consistent curbs, sidewalks, buildings, trees, and traffic lights."""
    parts: list[str] = []
    x_up_end = road.cross_street_x_start - 1.5  # ASSUMPTION: intersection corner setback clears runner hull during cyclist dodge.
    x_up_c = 0.5 * (road.x_min + x_up_end)
    x_up_h = 0.5 * (x_up_end - road.x_min)

    x_dn_start = road.cross_street_x_end + 0.5
    x_dn_c = 0.5 * (x_dn_start + road.x_max)
    x_dn_h = 0.5 * (road.x_max - x_dn_start)

    curb_y = road.road_half_width + 0.12
    sw_y = road.road_half_width + 0.24 + 0.5 * road.sidewalk_width
    sw_hy = 0.5 * road.sidewalk_width
    curb_z = 0.5 * road.curb_height
    curb_hz = 0.5 * road.curb_height

    for cx, hx in ((x_up_c, x_up_h), (x_dn_c, x_dn_h)):
        for side in (-1.0, 1.0):
            parts.append(
                f'<geom type="box" pos="{cx:.2f} {side * curb_y:.2f} {curb_z:.3f}" size="{hx:.2f} 0.12 {curb_hz:.3f}" '
                f'contype="{BIT_STATIC}" conaffinity="{BIT_EGO | BIT_TRAFFIC}" rgba="0.50 0.52 0.54 1"/>'
            )
            parts.append(
                f'<geom type="box" pos="{cx:.2f} {side * sw_y:.2f} 0.08" size="{hx:.2f} {sw_hy:.2f} 0.08" '
                'contype="0" conaffinity="0" rgba="0.58 0.59 0.60 1"/>'
            )
        for gy in (-34.0, 34.0):
            parts.append(
                f'<geom type="box" pos="{cx:.2f} {gy:.1f} 0.02" size="{hx:.2f} 22.8 0.02" '
                'contype="0" conaffinity="0" rgba="0.34 0.37 0.34 1"/>'
            )

    buildings = [
        (-28, -17.5, 10.0, 4.5, 15.0, "0.66 0.44 0.36 1"),
        (-4, -18.0, 11.0, 4.5, 18.5, "0.52 0.56 0.62 1"),
        (17, -17.5, 7.5, 4.2, 13.0, "0.74 0.68 0.58 1"),
        (60, -18.0, 10.5, 4.5, 16.5, "0.48 0.54 0.60 1"),
        (88, -17.5, 12.0, 4.5, 20.0, "0.68 0.46 0.38 1"),
        (-25, 18.0, 11.0, 4.5, 16.5, "0.54 0.58 0.64 1"),
        (2, 17.5, 10.5, 4.2, 13.5, "0.72 0.66 0.56 1"),
        (18, 18.0, 6.5, 4.2, 19.0, "0.62 0.42 0.35 1"),
        (60, 18.0, 10.5, 4.5, 15.0, "0.56 0.60 0.65 1"),
        (88, 18.0, 12.0, 4.5, 17.5, "0.70 0.64 0.55 1"),
    ]
    for idx, (bx, by, bhx, bhy, bh, rgba) in enumerate(buildings):
        parts.append(
            f'<geom name="building_{idx}" type="box" pos="{bx:.1f} {by:.1f} {bh/2:.1f}" size="{bhx:.1f} {bhy:.1f} {bh/2:.1f}" '
            f'contype="{BIT_STATIC}" conaffinity="{BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN}" rgba="{rgba}"/>'
        )
        for wz in range(3, int(bh), 3):
            parts.append(
                f'<geom type="box" pos="{bx:.1f} {by:.1f} {wz:.1f}" size="{bhx + 0.04:.2f} {bhy + 0.04:.2f} 0.44" '
                'contype="0" conaffinity="0" rgba="0.24 0.30 0.36 1"/>'
            )

    for lx in (-18, 8, 56, 84):
        for ly, arm_dir in ((-6.8, 1.0), (6.8, -1.0)):
            parts.append(
                f'<geom type="cylinder" pos="{lx} {ly} 2.8" size="0.08 2.8" '
                'contype="0" conaffinity="0" rgba="0.28 0.30 0.34 1"/>'
            )
            parts.append(
                f'<geom type="box" pos="{lx} {ly + arm_dir * 0.8:.2f} 5.55" size="0.07 0.85 0.06" '
                'contype="0" conaffinity="0" rgba="0.28 0.30 0.34 1"/>'
            )
            parts.append(
                f'<geom type="box" pos="{lx} {ly + arm_dir * 1.55:.2f} 5.45" size="0.16 0.22 0.05" '
                'contype="0" conaffinity="0" rgba="0.98 0.94 0.80 1"/>'
            )

    for tx, ty in ((-12, -9.2), (12, -9.2), (55, -9.2), (78, -9.2), (-8, 9.2), (14, 9.2), (55, 9.2), (78, 9.2)):
        parts.append(
            f'<geom type="cylinder" pos="{tx} {ty} 1.4" size="0.14 1.4" '
            'contype="0" conaffinity="0" rgba="0.40 0.28 0.18 1"/>'
        )
        parts.append(
            f'<geom type="sphere" pos="{tx} {ty} 3.3" size="1.20" '
            'contype="0" conaffinity="0" rgba="0.20 0.48 0.24 1"/>'
        )

    parts.append(
        '<geom type="cylinder" pos="45.8 -6.8 3.0" size="0.12 3.0" '
        'contype="0" conaffinity="0" rgba="0.20 0.22 0.24 1"/>'
    )
    parts.append(
        '<geom type="box" pos="45.8 -3.8 5.7" size="0.10 3.1 0.10" '
        'contype="0" conaffinity="0" rgba="0.20 0.22 0.24 1"/>'
    )
    parts.append(
        '<geom type="box" pos="45.6 -1.8 5.4" size="0.18 0.22 0.55" '
        'contype="0" conaffinity="0" rgba="0.14 0.15 0.16 1"/>'
    )
    parts.append(
        '<geom name="signal_red" type="sphere" pos="45.4 -1.8 5.72" size="0.12" '
        'contype="0" conaffinity="0" rgba="0.30 0.05 0.05 1"/>'
    )
    parts.append(
        '<geom name="signal_amber" type="sphere" pos="45.4 -1.8 5.40" size="0.12" '
        'contype="0" conaffinity="0" rgba="0.28 0.20 0.04 1"/>'
    )
    parts.append(
        '<geom name="signal_green" type="sphere" pos="45.4 -1.8 5.08" size="0.12" '
        'contype="0" conaffinity="0" rgba="0.12 0.94 0.34 1"/>'
    )

    parts.append(
        '<geom type="cylinder" pos="29.0 -6.8 2.8" size="0.10 2.8" '
        'contype="0" conaffinity="0" rgba="0.20 0.22 0.24 1"/>'
    )
    parts.append(
        '<geom type="box" pos="31.5 -6.8 5.3" size="2.6 0.10 0.10" '
        'contype="0" conaffinity="0" rgba="0.20 0.22 0.24 1"/>'
    )
    parts.append(
        '<geom type="box" pos="32.5 -6.6 5.0" size="0.22 0.18 0.52" '
        'contype="0" conaffinity="0" rgba="0.14 0.15 0.16 1"/>'
    )
    parts.append(
        '<geom type="sphere" pos="32.5 -6.4 5.30" size="0.11" '
        'contype="0" conaffinity="0" rgba="0.98 0.14 0.12 1"/>'
    )

    return "\n      ".join(parts)


def _all_parked_cars_xml(road: RoadSpec) -> str:
    """Line both left and right continuous parking lanes cleanly along the whole street."""
    colors = [
        "0.52 0.55 0.60 1",
        "0.30 0.35 0.42 1",
        "0.68 0.66 0.62 1",
        "0.24 0.32 0.40 1",
        "0.56 0.48 0.42 1",
        "0.40 0.44 0.48 1",
    ]
    parts: list[str] = []
    right_spots = [-29.0, -21.0, -13.0, -4.5, 4.0, 12.5]  # ASSUMPTION: upstream parking preserves intersection visibility.
    right_spots.extend([road.parking_bay_x_start - 7.48, road.parking_bay_x_start - 2.18])  # ASSUMPTION: seal downstream shoulder to entry; hull half-length 2.18 m.
    right_spots = [x for x in right_spots if x + 2.18 <= road.parking_bay_x_start]  # HARD LIMIT: no parked hull intrudes into shared opening.
    left_spots = [-30.0, -22.5, -14.0, -5.0, 3.5, 11.5, 57.0, 66.0, 75.5, 85.0, 94.0]
    idx = 0
    for rx in right_spots:
        parts.append(_parked_car_xml(f"parked_r_{idx}", rx, road.right_park_y, 0.0, colors[idx % len(colors)]))
        idx += 1
    for lx in left_spots:
        parts.append(_parked_car_xml(f"parked_l_{idx}", lx, road.left_park_y, 180.0, colors[(idx + 2) % len(colors)]))
        idx += 1
    return "\n    ".join(parts)


def build_street_xml(road: RoadSpec, cfg: ScenarioConfig) -> str:
    """Assemble the complete pure-MuJoCo MJCF model XML string."""
    ego_body, ego_act = _car_xml(
        "ego",
        cfg.ego_x,
        cfg.ego_y,
        "1 0 0 0",
        EGO_STYLE,
        BIT_EGO,
        BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_STATIC,
    )
    tail_body, tail_act = _car_xml(
        "tailgater",
        cfg.tailgater_x,
        cfg.tailgater_y,
        "1 0 0 0",
        TAILGATER_STYLE,
        BIT_TRAFFIC,
        BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_STATIC,
    )
    oncoming_body, oncoming_act = _car_xml(
        "oncoming",
        cfg.oncoming_x,
        cfg.oncoming_y,
        "0 0 0 1",
        ONCOMING_STYLE,
        BIT_TRAFFIC,
        BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_STATIC,
    )
    runner_body, runner_act = _car_xml(
        "runner",
        cfg.runner_x,
        cfg.runner_y,
        "0.70710678 0 0 -0.70710678",
        RUNNER_STYLE,
        BIT_TRAFFIC,
        BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_STATIC,
        is_suv=True,
    )
    blocker_body, blocker_act = _car_xml(
        "blocker", road.goal_x + 6.0, road.left_lane_y, "0 0 0 1", ONCOMING_STYLE,  # ASSUMPTION: slow oncoming queue remains near finale.
        BIT_TRAFFIC, BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_STATIC,
    )
    sidewalk_body, sidewalk_act = _pedestrian_xml(
        "sidewalk_ped", 65.0, -8.0, 1.5708, "0.95 0.55 0.15 1",  # ASSUMPTION: pedestrian starts on sidewalk facing biker path.
    )
    cc_body, cc_act = _cyclist_xml(
        "cyc_cross",
        cfg.cross_cyc_x,
        cfg.cross_cyc_y,
        jersey_rgba="0.96 0.88 0.14 1",
        frame_rgba="0.18 0.72 0.88 1",
        with_z_slide=False,
    )
    sc_body, sc_act = _cyclist_xml(
        "cyc_sidewalk",
        cfg.sidewalk_cyc_x,
        cfg.sidewalk_cyc_y,
        jersey_rgba="0.88 0.24 0.68 1",
        frame_rgba="0.22 0.82 0.56 1",
        with_z_slide=True,
    )

    ped_specs = (
        ("ped_0", cfg.ped0_x, cfg.ped0_y, -1.5708, "0.92 0.34 0.22 1"),
        ("ped_1", cfg.ped1_x, cfg.ped1_y, -1.5708, "0.18 0.56 0.76 1"),
        ("ped_2", cfg.ped2_x, cfg.ped2_y, 1.5708, "0.86 0.68 0.16 1"),
        ("ped_3", cfg.ped3_x, cfg.ped3_y, 1.5708, "0.62 0.34 0.82 1"),
        ("ped_4", cfg.ped4_x, cfg.ped4_y, 1.5708, "0.24 0.74 0.58 1"),
    )
    ped_bodies, ped_acts = [], []
    for pname, px, py, pyaw, pcol in ped_specs:
        pb, pa = _pedestrian_xml(pname, px, py, pyaw, pcol)
        ped_bodies.append(pb)
        ped_acts.append(pa)

    return f"""<mujoco model="streetcraft">
  <compiler angle="radian"/>
  <option timestep="{cfg.sim_dt:.6f}" integrator="implicitfast"/>
  <visual>
    <global offwidth="1280" offheight="720" fovy="46"/>
    <quality shadowsize="4096" offsamples="4"/>
    <headlight ambient="0.34 0.36 0.40" diffuse="0.52 0.52 0.52" specular="0.12 0.12 0.12"/>
    <map znear="0.002" zfar="12.0" fogstart="1.4" fogend="4.5"/>
    <rgba fog="0.75 0.83 0.90 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.46 0.66 0.88" rgb2="0.82 0.88 0.94" width="256" height="256"/>
    <texture name="asphalt_tex" type="2d" builtin="flat" rgb1="0.16 0.17 0.19" width="64" height="64"/>
    <material name="asphalt_mat" texture="asphalt_tex" reflectance="0.0" shininess="0.05" specular="0.04"/>
  </asset>
  <worldbody>
    <light pos="20 -18 38" dir="-0.15 0.22 -0.95" directional="true"
           diffuse="0.85 0.83 0.78" specular="0.25 0.25 0.25" castshadow="true"/>
    <geom name="road_ground" type="plane" size="250 150 0.1"
          contype="{BIT_ROAD}" conaffinity="{BIT_TIRE}"
          material="asphalt_mat" friction="0.95 0.003 0.0005"/>
    {_street_markings_xml(road)}
    {_curbs_and_sidewalks_xml(road)}
    {_all_parked_cars_xml(road)}
    {ego_body}
    {tail_body}
    {oncoming_body}
    {runner_body}
    {blocker_body}
    {sidewalk_body}
    {cc_body}
    {sc_body}
    {"".join(ped_bodies)}
  </worldbody>
  <actuator>
    {ego_act}
    {tail_act}
    {oncoming_act}
    {runner_act}
    {blocker_act}
    {sidewalk_act}
    {cc_act}
    {sc_act}
    {"".join(ped_acts)}
  </actuator>
</mujoco>
"""
