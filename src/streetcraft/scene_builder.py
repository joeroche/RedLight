"""Programmatic MuJoCo MJCF builder for the 2-lane city street and actors."""

from __future__ import annotations

from dataclasses import dataclass
import math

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
from streetcraft import v2_contract as v2

# HARD LIMIT: distinct collision bit for playground grass & football prop so tires/chassis never snag on grass slabs; drop when: prop contact policy changes.
BIT_PROP = 128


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


def _wheel_xml(
    car_name: str,
    idx: int,
    wx: float,
    wy: float,
    steerable: bool,
    rim_mass_zero: bool = False,
) -> str:
    steer_joint = (
        f'<joint name="{car_name}_steer{idx}" axis="0 0 1" range="-0.45 0.45" damping="12"/>'
        if steerable
        else ""
    )
    rim_mass_attr = 'mass="0" ' if rim_mass_zero else ""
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
                quat="0.70710678 0.70710678 0 0" {rim_mass_attr}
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


RUNNER2_STYLE = CarAppearance(
    body_rgba="0.54 0.14 0.44 1",
    accent_rgba="0.40 0.09 0.32 1",
)


@dataclass(frozen=True)
class _BuildingSpec:
    cx: float
    cy: float
    hx: float
    hy: float
    height: float
    facade_rgba: str
    trim_rgba: str
    glass_rgba: str = "0.20 0.28 0.36 1"


@dataclass(frozen=True)
class _HumanSpec:
    name: str
    x: float
    y: float
    z: float
    yaw: float
    height: float
    mass: float
    hull_radius: float
    torso_rgba: str
    pants_rgba: str
    skin_rgba: str
    hair_rgba: str
    shoe_rgba: str = "0.14 0.14 0.16 1"
    arm_lift: float = 0.18
    vest_rgba: str | None = None
    cap_rgba: str | None = None
    camera_xml: str = ""


def _yaw_quat(yaw: float) -> str:
    """Return MuJoCo 'w x y z' quaternion for planar yaw rotation about +z."""
    half = 0.5 * yaw
    return f"{math.cos(half):.8f} 0 0 {math.sin(half):.8f}"


def _v2_car_xml(
    name: str,
    x: float,
    y: float,
    yaw: float,
    style: CarAppearance,
    chassis_contype: int,
    chassis_conaffinity: int,
    is_suv: bool = False,
    has_highbeams: bool = False,
    cameras_xml: str = "",
) -> tuple[str, str]:
    """Return (body_xml, actuator_xml) for a v2 4-wheel car with massless rims."""
    cabin_h = 0.28 if is_suv else 0.23
    cabin_len = 1.42 if is_suv else 1.12
    cabin_x = -0.28 if is_suv else -0.18
    glass_rgba = "0.10 0.14 0.19 0.48"
    highbeam_xml = ""
    if has_highbeams:
        highbeam_xml = f"""
      <geom name="{name}_highbeam_l" type="box" pos="2.19 0.38 0.05" size="0.04 0.11 0.06"
            contype="0" conaffinity="0" rgba="0.88 0.90 0.96 1"/>
      <geom name="{name}_highbeam_r" type="box" pos="2.19 -0.38 0.05" size="0.04 0.11 0.06"
            contype="0" conaffinity="0" rgba="0.88 0.90 0.96 1"/>"""
    body = f"""
    <body name="{name}" pos="{x:.3f} {y:.3f} 0.50" quat="{_yaw_quat(yaw)}">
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
      <geom name="{name}_grille" type="box" pos="2.19 0 -0.02" size="0.03 0.34 0.09"
            contype="0" conaffinity="0" rgba="0.10 0.11 0.13 1"/>
      <geom name="{name}_cabin" type="box" pos="{cabin_x:.2f} 0 {0.22 + cabin_h:.2f}"
            size="{cabin_len:.2f} 0.74 {cabin_h:.2f}"
            contype="0" conaffinity="0" rgba="{style.accent_rgba}"/>
      <geom name="{name}_windshield" type="box" pos="{cabin_x + cabin_len + 0.01:.2f} 0 {0.22 + cabin_h - 0.02:.2f}"
            size="0.05 0.69 {cabin_h - 0.04:.2f}" euler="0 -0.45 0"
            contype="0" conaffinity="0" rgba="{glass_rgba}"/>
      <geom name="{name}_rear_glass" type="box" pos="{cabin_x - cabin_len - 0.01:.2f} 0 {0.22 + cabin_h - 0.02:.2f}"
            size="0.05 0.68 {cabin_h - 0.04:.2f}" euler="0 0.42 0"
            contype="0" conaffinity="0" rgba="{glass_rgba}"/>
      <geom name="{name}_side_glass" type="box" pos="{cabin_x:.2f} 0 {0.22 + cabin_h + 0.01:.2f}"
            size="{cabin_len - 0.14:.2f} 0.755 {cabin_h - 0.06:.2f}"
            contype="0" conaffinity="0" rgba="{glass_rgba}"/>
      <geom name="{name}_headlight_l" type="box" pos="2.19 0.65 0.05" size="0.04 0.15 0.07"
            contype="0" conaffinity="0" rgba="0.98 0.98 0.86 1"/>
      <geom name="{name}_headlight_r" type="box" pos="2.19 -0.65 0.05" size="0.04 0.15 0.07"
            contype="0" conaffinity="0" rgba="0.98 0.98 0.86 1"/>{highbeam_xml}
      <geom name="{name}_brake_l" type="box" pos="-2.19 0.62 0.06" size="0.04 0.20 0.08"
            contype="0" conaffinity="0" rgba="0.42 0.04 0.04 1"/>
      <geom name="{name}_brake_r" type="box" pos="-2.19 -0.62 0.06" size="0.04 0.20 0.08"
            contype="0" conaffinity="0" rgba="0.42 0.04 0.04 1"/>
      <geom name="{name}_mirror_l" type="box" pos="0.58 0.95 0.24" size="0.08 0.11 0.06"
            contype="0" conaffinity="0" rgba="{style.body_rgba}"/>
      <geom name="{name}_mirror_r" type="box" pos="0.58 -0.95 0.24" size="0.08 0.11 0.06"
            contype="0" conaffinity="0" rgba="{style.body_rgba}"/>
      {cameras_xml}
      {_wheel_xml(name, 0, 1.35, 0.82, steerable=True, rim_mass_zero=True)}
      {_wheel_xml(name, 1, 1.35, -0.82, steerable=True, rim_mass_zero=True)}
      {_wheel_xml(name, 2, -1.35, 0.82, steerable=False, rim_mass_zero=True)}
      {_wheel_xml(name, 3, -1.35, -0.82, steerable=False, rim_mass_zero=True)}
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


def _v2_van_xml() -> str:
    """Build static curbside delivery van matching VAN_OCCLUDER with hazard & brake lenses."""
    vx, vy = v2.WORLD.van_center
    # HARD LIMIT: half-dimensions (2.60, 1.00) must match frozen v2.VAN_OCCLUDER; drop when: contract changes.
    hx = 0.5 * (v2.VAN_OCCLUDER.x_max - v2.VAN_OCCLUDER.x_min)
    hy = 0.5 * (v2.VAN_OCCLUDER.y_max - v2.VAN_OCCLUDER.y_min)
    conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_PROP
    wheel_coords = ((0, 1.62, 0.88), (1, 1.62, -0.88), (2, -1.62, 0.88), (3, -1.62, -0.88))
    wheels = "\n      ".join(
        f'<geom type="cylinder" pos="{wx:.2f} {wy:.2f} 0.35" size="0.35 0.11" '
        f'quat="0.70710678 0.70710678 0 0" contype="0" conaffinity="0" rgba="0.10 0.10 0.11 1"/>\n      '
        f'<geom name="van_rim{idx}" type="cylinder" pos="{wx:.2f} {wy:.2f} 0.35" size="0.21 0.115" '
        f'quat="0.70710678 0.70710678 0 0" mass="0" contype="0" conaffinity="0" rgba="0.74 0.77 0.80 1"/>'
        for idx, wx, wy in wheel_coords
    )
    return f"""
    <body name="van" pos="{vx:.2f} {vy:.2f} 0.0">
      <geom name="van_hull" type="box" pos="0 0 1.35" size="{hx:.2f} {hy:.2f} 1.10"
            contype="{BIT_STATIC}" conaffinity="{conaff}" rgba="0 0 0 0"/>
      <geom type="box" pos="-0.58 0 1.48" size="1.98 0.98 1.08"
            contype="0" conaffinity="0" rgba="0.94 0.95 0.96 1"/>
      <geom type="box" pos="-0.56 0 1.38" size="1.94 0.99 0.14"
            contype="0" conaffinity="0" rgba="0.14 0.38 0.76 1"/>
      <geom type="box" pos="-2.575 0 1.44" size="0.014 0.78 0.90"
            contype="0" conaffinity="0" rgba="0.82 0.84 0.87 1"/>
      <geom type="box" pos="-2.592 0 1.04" size="0.012 0.24 0.025"
            contype="0" conaffinity="0" rgba="0.22 0.24 0.27 1"/>
      <geom type="box" pos="1.56 0 1.24" size="0.34 0.95 0.84"
            contype="0" conaffinity="0" rgba="0.94 0.95 0.96 1"/>
      <geom type="box" pos="1.96 0 1.56" size="0.06 0.86 0.38" euler="0 -0.32 0"
            contype="0" conaffinity="0" rgba="0.10 0.14 0.19 1"/>
      <geom type="box" pos="2.26 0 0.82" size="0.32 0.92 0.44"
            contype="0" conaffinity="0" rgba="0.92 0.93 0.95 1"/>
      <geom type="box" pos="2.57 0 0.44" size="0.06 0.94 0.12"
            contype="0" conaffinity="0" rgba="0.14 0.15 0.17 1"/>
      <geom type="box" pos="-2.56 0 0.44" size="0.06 0.94 0.12"
            contype="0" conaffinity="0" rgba="0.14 0.15 0.17 1"/>
      <geom type="box" pos="2.58 0 0.76" size="0.03 0.44 0.14"
            contype="0" conaffinity="0" rgba="0.12 0.13 0.15 1"/>
      <geom type="box" pos="1.92 1.02 1.36" size="0.08 0.08 0.14"
            contype="0" conaffinity="0" rgba="0.15 0.16 0.18 1"/>
      <geom type="box" pos="1.92 -1.02 1.36" size="0.08 0.08 0.14"
            contype="0" conaffinity="0" rgba="0.15 0.16 0.18 1"/>
      <geom name="van_headlight_l" type="box" pos="2.58 0.62 0.76" size="0.03 0.14 0.09"
            contype="0" conaffinity="0" rgba="0.96 0.95 0.84 1"/>
      <geom name="van_headlight_r" type="box" pos="2.58 -0.62 0.76" size="0.03 0.14 0.09"
            contype="0" conaffinity="0" rgba="0.96 0.95 0.84 1"/>
      <geom name="van_hazard_fl" type="box" pos="2.58 0.80 0.88" size="0.04 0.12 0.09"
            contype="0" conaffinity="0" rgba="1.00 0.64 0.04 1"/>
      <geom name="van_hazard_fr" type="box" pos="2.58 -0.80 0.88" size="0.04 0.12 0.09"
            contype="0" conaffinity="0" rgba="1.00 0.64 0.04 1"/>
      <geom name="van_hazard_rl" type="box" pos="-2.58 0.80 0.88" size="0.04 0.12 0.09"
            contype="0" conaffinity="0" rgba="1.00 0.64 0.04 1"/>
      <geom name="van_hazard_rr" type="box" pos="-2.58 -0.80 0.88" size="0.04 0.12 0.09"
            contype="0" conaffinity="0" rgba="1.00 0.64 0.04 1"/>
      <geom name="van_brake_l" type="box" pos="-2.58 0.60 0.64" size="0.04 0.15 0.10"
            contype="0" conaffinity="0" rgba="0.42 0.05 0.05 1"/>
      <geom name="van_brake_r" type="box" pos="-2.58 -0.60 0.64" size="0.04 0.15 0.10"
            contype="0" conaffinity="0" rgba="0.42 0.05 0.05 1"/>
      {wheels}
    </body>
    """


def _v2_parked_car_xml(name: str, x: float, y: float, yaw: float, rgba: str) -> str:
    """Static parked car with massless rims kept outside clean_shoulder."""
    conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_PROP
    wheel_coords = ((0, 1.35, 0.78), (1, 1.35, -0.78), (2, -1.35, 0.78), (3, -1.35, -0.78))
    wheels = "\n      ".join(
        f'<geom type="cylinder" pos="{wx:.2f} {wy:.2f} 0.33" size="0.33 0.11" '
        f'quat="0.70710678 0.70710678 0 0" contype="0" conaffinity="0" rgba="0.10 0.10 0.11 1"/>\n      '
        f'<geom name="{name}_rim{idx}" type="cylinder" pos="{wx:.2f} {wy:.2f} 0.33" size="0.20 0.115" '
        f'quat="0.70710678 0.70710678 0 0" mass="0" contype="0" conaffinity="0" rgba="0.72 0.75 0.78 1"/>'
        for idx, wx, wy in wheel_coords
    )
    return f"""
    <body name="{name}" pos="{x:.2f} {y:.2f} 0.0" quat="{_yaw_quat(yaw)}">
      <geom name="{name}_hull" type="box" pos="0 0 0.45" size="2.18 0.84 0.28"
            contype="{BIT_STATIC}" conaffinity="{conaff}" rgba="{rgba}"/>
      <geom type="box" pos="2.14 0 0.36" size="0.08 0.80 0.13"
            contype="0" conaffinity="0" rgba="0.12 0.13 0.15 1"/>
      <geom type="box" pos="-2.14 0 0.36" size="0.08 0.80 0.13"
            contype="0" conaffinity="0" rgba="0.12 0.13 0.15 1"/>
      <geom type="box" pos="-0.15 0 0.92" size="1.10 0.70 0.22"
            contype="0" conaffinity="0" rgba="{rgba}"/>
      <geom type="box" pos="-0.15 0 0.93" size="0.96 0.715 0.16"
            contype="0" conaffinity="0" rgba="0.12 0.15 0.19 0.75"/>
      {wheels}
    </body>
    """


def _v2_all_parked_cars_xml() -> str:
    """Place parked cars upstream and on the north shoulder, leaving clean_shoulder open."""
    colors = (
        "0.52 0.56 0.62 1",
        "0.30 0.36 0.44 1",
        "0.68 0.66 0.60 1",
        "0.24 0.32 0.40 1",
        "0.58 0.48 0.40 1",
        "0.40 0.44 0.48 1",
    )
    parts: list[str] = []
    # HARD LIMIT: right-side static parked cars stay upstream of VAN_OCCLUDER; downstream shoulders hold dynamic pullers, construction, and goose; drop when: contract changes.
    right_spots = (-8.5, 11.5, 19.5)
    left_spots = (-7.0, 12.0, 19.5, 53.0)
    idx = 0
    for rx in right_spots:
        parts.append(_v2_parked_car_xml(f"parked_r_{idx}", rx, -4.50, 0.0, colors[idx % len(colors)]))
        idx += 1
    for lx in left_spots:
        parts.append(_v2_parked_car_xml(f"parked_l_{idx}", lx, 4.50, math.pi, colors[(idx + 2) % len(colors)]))
        idx += 1
    return "\n    ".join(parts)


def _v2_cyclist_xml(
    name: str,
    x: float,
    y: float,
    yaw: float,
    jersey_rgba: str,
    frame_rgba: str,
    helmet_rgba: str,
) -> tuple[str, str]:
    """Return (body_xml, actuator_xml) for a v2 freejoint cyclist with massless rims."""
    conaff = BIT_EGO | BIT_TRAFFIC | BIT_PEDESTRIAN | BIT_STATIC | BIT_PROP
    wheel_specs = (("wf", 0.56, 0), ("wr", -0.56, 1))
    wheels_xml = "\n      ".join(
        f"""<body pos="{wx:.2f} 0 0.34" gravcomp="1">
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.06 0.06 0.06"/>
        <joint name="{name}_{wjoint}" axis="0 1 0"/>
        <geom type="cylinder" size="0.34 0.03" quat="0.70710678 0.70710678 0 0"
              contype="0" conaffinity="0" rgba="0.10 0.10 0.11 1"/>
        <geom name="{name}_rim{ridx}" type="cylinder" size="0.28 0.032" quat="0.70710678 0.70710678 0 0"
              mass="0" contype="0" conaffinity="0" rgba="0.78 0.80 0.82 1"/>
      </body>"""
        for wjoint, wx, ridx in wheel_specs
    )
    body = f"""
    <body name="{name}" pos="{x:.3f} {y:.3f} 0.0" quat="{_yaw_quat(yaw)}" gravcomp="1">
      <freejoint name="{name}_free"/>
      <inertial pos="0 0 0.85" mass="82" diaginertia="18 20 10"/>
      <geom name="{name}_hull" type="box" pos="0 0 0.78" size="0.90 0.34 0.62"
            contype="{BIT_CYCLIST}" conaffinity="{conaff}" rgba="0 0 0 0"/>
      <geom type="capsule" fromto="-0.56 0 0.35 0.0 0 0.35" size="0.025" contype="0" conaffinity="0" rgba="0.18 0.20 0.24 1"/>
      <geom type="capsule" fromto="0.0 0 0.35 0.44 0 0.76" size="0.028" contype="0" conaffinity="0" rgba="{frame_rgba}"/>
      <geom type="capsule" fromto="-0.14 0 0.76 0.44 0 0.76" size="0.026" contype="0" conaffinity="0" rgba="{frame_rgba}"/>
      <geom type="capsule" fromto="0.0 0 0.35 -0.16 0 0.84" size="0.026" contype="0" conaffinity="0" rgba="{frame_rgba}"/>
      <geom type="capsule" fromto="0.44 0 0.84 0.56 0 0.35" size="0.024" contype="0" conaffinity="0" rgba="0.18 0.20 0.24 1"/>
      <geom type="capsule" fromto="0.42 -0.25 0.87 0.42 0.25 0.87" size="0.02" contype="0" conaffinity="0" rgba="0.15 0.15 0.16 1"/>
      <geom type="box" pos="-0.17 0 0.88" size="0.12 0.07 0.03" contype="0" conaffinity="0" rgba="0.12 0.12 0.13 1"/>
      {wheels_xml}
      <geom type="capsule" fromto="-0.14 0 0.92 0.14 0 1.38" size="0.15"
            contype="0" conaffinity="0" rgba="{jersey_rgba}"/>
      <geom type="sphere" pos="0.20 0 1.54" size="0.11"
            contype="0" conaffinity="0" rgba="0.88 0.73 0.62 1"/>
      <geom type="sphere" pos="0.20 0 1.58" size="0.125"
            contype="0" conaffinity="0" rgba="{helmet_rgba}"/>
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
    <velocity name="{name}_wf_v" joint="{name}_wf" kv="20"/>
    <velocity name="{name}_wr_v" joint="{name}_wr" kv="20"/>
    <position name="{name}_leg_l_act" joint="{name}_leg_l" kp="80" kv="8"/>
    <position name="{name}_leg_r_act" joint="{name}_leg_r" kp="80" kv="8"/>
    """
    return body, actuators


def _v2_human_xml(spec: _HumanSpec) -> str:
    """Build a distinct freejoint VRU human figure scaled to adult or child height."""
    s = spec.height / 1.75
    conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_STATIC | BIT_ROAD | BIT_PROP
    hip_z = 0.86 * s
    shoulder_z = 1.38 * s
    head_z = 1.59 * s
    torso_r = 0.145 * s
    leg_r = 0.058 * s
    arm_r = 0.044 * s
    hip_y = 0.095 * s
    sh_y = 0.19 * s
    hand_x = spec.arm_lift * s
    hand_z = (1.02 + 0.28 * spec.arm_lift) * s
    vest_xml = ""
    if spec.vest_rgba is not None:
        vest_xml = (
            f'<geom type="box" pos="0 0 {1.15 * s:.3f}" size="{torso_r * 0.92:.3f} {torso_r * 1.06:.3f} {0.18 * s:.3f}" '
            f'contype="0" conaffinity="0" rgba="{spec.vest_rgba}"/>'
        )
    cap_xml = ""
    if spec.cap_rgba is not None:
        cap_xml = (
            f'<geom type="sphere" pos="0 0 {head_z + 0.04 * s:.3f}" size="{0.118 * s:.3f}" '
            f'contype="0" conaffinity="0" rgba="{spec.cap_rgba}"/>\n      '
            f'<geom type="box" pos="{0.09 * s:.3f} 0 {head_z + 0.03 * s:.3f}" size="{0.07 * s:.3f} {0.09 * s:.3f} {0.015 * s:.3f}" '
            f'contype="0" conaffinity="0" rgba="{spec.cap_rgba}"/>'
        )
    return f"""
    <body name="{spec.name}" pos="{spec.x:.3f} {spec.y:.3f} {spec.z:.3f}" quat="{_yaw_quat(spec.yaw)}" gravcomp="1">
      <freejoint name="{spec.name}_free"/>
      <inertial pos="0 0 {0.5 * spec.height:.3f}" mass="{spec.mass:.1f}" diaginertia="10 10 4"/>
      <geom name="{spec.name}_hull" type="cylinder" pos="0 0 {0.5 * spec.height:.3f}"
            size="{spec.hull_radius:.3f} {0.48 * spec.height:.3f}"
            contype="{BIT_PEDESTRIAN}" conaffinity="{conaff}" rgba="0 0 0 0"/>
      <geom name="{spec.name}_leg_l_visual" type="capsule" fromto="0 {hip_y:.3f} {0.08 * s:.3f} 0 {hip_y:.3f} {hip_z:.3f}" size="{leg_r:.3f}"
            contype="0" conaffinity="0" rgba="{spec.pants_rgba}"/>
      <geom name="{spec.name}_leg_r_visual" type="capsule" fromto="0 {-hip_y:.3f} {0.08 * s:.3f} 0 {-hip_y:.3f} {hip_z:.3f}" size="{leg_r:.3f}"
            contype="0" conaffinity="0" rgba="{spec.pants_rgba}"/>
      <geom name="{spec.name}_shoe_l_visual" type="box" pos="{0.03 * s:.3f} {hip_y:.3f} {0.04 * s:.3f}" size="{0.09 * s:.3f} {0.05 * s:.3f} {0.04 * s:.3f}"
            contype="0" conaffinity="0" rgba="{spec.shoe_rgba}"/>
      <geom name="{spec.name}_shoe_r_visual" type="box" pos="{0.03 * s:.3f} {-hip_y:.3f} {0.04 * s:.3f}" size="{0.09 * s:.3f} {0.05 * s:.3f} {0.04 * s:.3f}"
            contype="0" conaffinity="0" rgba="{spec.shoe_rgba}"/>
      <geom type="capsule" fromto="0 0 {hip_z + 0.04 * s:.3f} 0 0 {shoulder_z:.3f}" size="{torso_r:.3f}"
            contype="0" conaffinity="0" rgba="{spec.torso_rgba}"/>
      {vest_xml}
      <geom type="capsule" fromto="0 {sh_y:.3f} {shoulder_z:.3f} {hand_x:.3f} {sh_y + 0.04 * s:.3f} {hand_z:.3f}" size="{arm_r:.3f}"
            contype="0" conaffinity="0" rgba="{spec.torso_rgba}"/>
      <geom type="capsule" fromto="0 {-sh_y:.3f} {shoulder_z:.3f} {hand_x:.3f} {-sh_y - 0.04 * s:.3f} {hand_z:.3f}" size="{arm_r:.3f}"
            contype="0" conaffinity="0" rgba="{spec.torso_rgba}"/>
      <geom type="sphere" pos="0 0 {head_z:.3f}" size="{0.112 * s:.3f}"
            contype="0" conaffinity="0" rgba="{spec.skin_rgba}"/>
      <geom type="sphere" pos="{-0.02 * s:.3f} 0 {head_z + 0.03 * s:.3f}" size="{0.114 * s:.3f}"
            contype="0" conaffinity="0" rgba="{spec.hair_rgba}"/>
      {cap_xml}
      {spec.camera_xml}
    </body>
    """


# ASSUMPTION: football damping ratio .55 permits visible physical bounces; why: thrown ball recovery; drop when: measured ball restitution replaces it.
def _v2_construction_xml() -> str:
    """Build mocap shoulder construction site: caution tape, wet concrete, worker on jackhammer, manager with clipboard, stuck waving kid."""
    conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_PROP
    cones = []
    posts = []
    for cx, cy in ((-2.75, -0.82), (-2.75, 0.82), (2.75, -0.82), (2.75, 0.82)):
        cones.append(
            f'<geom type="cylinder" pos="{cx:.2f} {cy:.2f} 0.22" size="0.13 0.22" contype="0" conaffinity="0" rgba="0.98 0.42 0.04 1"/>\n      '
            f'<geom type="cylinder" pos="{cx:.2f} {cy:.2f} 0.24" size="0.135 0.06" contype="0" conaffinity="0" rgba="0.96 0.96 0.97 1"/>'
        )
        posts.append(
            f'<geom type="cylinder" pos="{cx:.2f} {cy:.2f} 0.48" size="0.035 0.48" contype="0" conaffinity="0" rgba="0.96 0.48 0.06 1"/>'
        )
    # Bright yellow caution-tape ribbons with black hazard ticks framing the outer perimeter (outside inner concrete/workers).
    tape = [
        '<geom type="box" pos="0 0.82 0.78" size="2.75 0.018 0.045" contype="0" conaffinity="0" rgba="0.98 0.84 0.06 1"/>',
        '<geom type="box" pos="0 -0.82 0.78" size="2.75 0.018 0.045" contype="0" conaffinity="0" rgba="0.98 0.84 0.06 1"/>',
        '<geom type="box" pos="-2.75 0 0.78" size="0.018 0.82 0.045" contype="0" conaffinity="0" rgba="0.98 0.84 0.06 1"/>',
        '<geom type="box" pos="2.75 0 0.78" size="0.018 0.82 0.045" contype="0" conaffinity="0" rgba="0.98 0.84 0.06 1"/>',
    ]
    for tx in (-2.0, -1.0, 0.0, 1.0, 2.0):
        tape.append(
            f'<geom type="box" pos="{tx:.2f} 0.825 0.78" size="0.14 0.020 0.046" contype="0" conaffinity="0" rgba="0.10 0.10 0.12 1"/>'
        )
    cones_xml = "\n      ".join(cones + posts + tape)
    return f"""
    <body name="construction" pos="0.000 -40.000 -5.000" mocap="true">
      <geom name="construction_hull" type="box" pos="0 0 0.55" size="2.95 0.90 0.55"
            contype="{BIT_STATIC}" conaffinity="{conaff}" rgba="0 0 0 0"/>
      <geom type="box" pos="0 -0.22 0.025" size="2.10 0.56 0.025" contype="0" conaffinity="0" rgba="0.34 0.36 0.39 1"/>
      <geom type="box" pos="-2.65 0 0.42" size="0.10 0.80 0.36" contype="0" conaffinity="0" rgba="0.96 0.44 0.05 1"/>
      <geom type="box" pos="-2.65 0 0.42" size="0.105 0.62 0.12" contype="0" conaffinity="0" rgba="0.96 0.96 0.97 1"/>
      <geom type="box" pos="2.65 0 0.42" size="0.10 0.80 0.36" contype="0" conaffinity="0" rgba="0.96 0.44 0.05 1"/>
      {cones_xml}
      <!-- Worker riding/drilling jackhammer (tucked curb-side inside caution tape perimeter) -->
      <geom name="const_worker_leg_l" type="capsule" fromto="-1.10 -0.18 0.08 -1.05 -0.18 0.84" size="0.06" contype="0" conaffinity="0" rgba="0.16 0.22 0.34 1"/>
      <geom name="const_worker_leg_r" type="capsule" fromto="-1.10 -0.42 0.08 -1.05 -0.42 0.84" size="0.06" contype="0" conaffinity="0" rgba="0.16 0.22 0.34 1"/>
      <geom name="const_worker_torso" type="capsule" fromto="-1.04 -0.30 0.84 -0.98 -0.30 1.38" size="0.15" contype="0" conaffinity="0" rgba="0.96 0.52 0.06 1"/>
      <geom name="const_worker_head" type="sphere" pos="-0.96 -0.30 1.58" size="0.115" contype="0" conaffinity="0" rgba="0.88 0.73 0.60 1"/>
      <geom name="const_worker_hat" type="sphere" pos="-0.96 -0.30 1.63" size="0.132" contype="0" conaffinity="0" rgba="0.98 0.82 0.10 1"/>
      <geom name="const_jackhammer_body" type="cylinder" pos="-0.82 -0.30 0.62" size="0.055 0.34" contype="0" conaffinity="0" rgba="0.14 0.15 0.17 1"/>
      <geom name="const_jackhammer_bit" type="cylinder" pos="-0.82 -0.30 0.18" size="0.018 0.18" contype="0" conaffinity="0" rgba="0.72 0.74 0.78 1"/>
      <geom name="const_jackhammer_bar" type="box" pos="-0.82 -0.30 0.96" size="0.03 0.24 0.03" contype="0" conaffinity="0" rgba="0.95 0.76 0.08 1"/>
      <!-- Manager holding clipboard (reacting to dog paw prints in fresh concrete) -->
      <geom name="const_manager_leg_l" type="capsule" fromto="1.05 -0.14 0.08 1.05 -0.14 0.86" size="0.055" contype="0" conaffinity="0" rgba="0.22 0.24 0.28 1"/>
      <geom name="const_manager_leg_r" type="capsule" fromto="1.05 -0.36 0.08 1.05 -0.36 0.86" size="0.055" contype="0" conaffinity="0" rgba="0.22 0.24 0.28 1"/>
      <geom name="const_manager_torso" type="capsule" fromto="1.05 -0.25 0.88 1.04 -0.25 1.42" size="0.14" contype="0" conaffinity="0" rgba="0.94 0.94 0.96 1"/>
      <geom name="const_manager_vest" type="capsule" fromto="1.04 -0.25 0.88 1.04 -0.25 1.28" size="0.145" contype="0" conaffinity="0" rgba="0.92 0.86 0.12 1"/>
      <geom name="const_manager_head" type="sphere" pos="1.04 -0.25 1.60" size="0.11" contype="0" conaffinity="0" rgba="0.86 0.70 0.58 1"/>
      <geom name="const_manager_hat" type="sphere" pos="1.04 -0.25 1.65" size="0.128" contype="0" conaffinity="0" rgba="0.96 0.96 0.98 1"/>
      <geom name="const_manager_arm" type="capsule" fromto="1.02 -0.08 1.32 0.76 -0.16 1.06" size="0.042" contype="0" conaffinity="0" rgba="0.94 0.94 0.96 1"/>
      <geom name="const_clipboard_board" type="box" pos="0.72 -0.20 1.06" size="0.015 0.14 0.18" euler="0 0.45 0" contype="0" conaffinity="0" rgba="0.62 0.44 0.24 1"/>
      <geom name="const_clipboard_paper" type="box" pos="0.71 -0.20 1.06" size="0.017 0.11 0.14" euler="0 0.45 0" contype="0" conaffinity="0" rgba="0.98 0.98 0.99 1"/>
      <!-- Fresh concrete paw-print indentations tracked across slab -->
      <geom name="const_paw_0" type="cylinder" pos="-0.42 -0.28 0.052" size="0.065 0.004" contype="0" conaffinity="0" rgba="0.18 0.20 0.23 1"/>
      <geom name="const_paw_1" type="cylinder" pos="-0.12 -0.18 0.052" size="0.065 0.004" contype="0" conaffinity="0" rgba="0.18 0.20 0.23 1"/>
      <geom name="const_paw_2" type="cylinder" pos="0.18 -0.29 0.052" size="0.065 0.004" contype="0" conaffinity="0" rgba="0.18 0.20 0.23 1"/>
      <geom name="const_paw_3" type="cylinder" pos="0.48 -0.16 0.052" size="0.065 0.004" contype="0" conaffinity="0" rgba="0.18 0.20 0.23 1"/>
    </body>
    """


def _v2_dog_xml() -> str:
    """Build freejoint street dog that wanders construction concrete or bolts roadward on seeded runs."""
    # Omit BIT_STATIC so dog can wander across construction concrete without hull-box ejection while keeping vehicle/VRU/road collisions solid.
    conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_ROAD | BIT_PROP
    return f"""
    <body name="dog" pos="75.000 -4.680 0.000" quat="{_yaw_quat(0.0)}" gravcomp="1">
      <freejoint name="dog_free"/>
      <inertial pos="0.04 0 0.26" mass="18.0" diaginertia="1.4 1.8 1.2"/>
      <geom name="dog_hull" type="box" pos="0.06 0 0.28" size="0.38 0.16 0.28"
            contype="{BIT_PEDESTRIAN}" conaffinity="{conaff}" rgba="0 0 0 0"/>
      <geom name="dog_leg_fl_visual" type="capsule" fromto="0.16 0.075 0.02 0.16 0.075 0.20" size="0.030"
            contype="0" conaffinity="0" rgba="0.52 0.34 0.18 1"/>
      <geom name="dog_leg_fr_visual" type="capsule" fromto="0.16 -0.075 0.02 0.16 -0.075 0.20" size="0.030"
            contype="0" conaffinity="0" rgba="0.52 0.34 0.18 1"/>
      <geom name="dog_leg_rl_visual" type="capsule" fromto="-0.21 0.075 0.02 -0.21 0.075 0.20" size="0.030"
            contype="0" conaffinity="0" rgba="0.48 0.31 0.16 1"/>
      <geom name="dog_leg_rr_visual" type="capsule" fromto="-0.21 -0.075 0.02 -0.21 -0.075 0.20" size="0.030"
            contype="0" conaffinity="0" rgba="0.48 0.31 0.16 1"/>
      <geom type="box" pos="-0.03 0 0.30" size="0.27 0.11 0.12"
            contype="0" conaffinity="0" rgba="0.58 0.38 0.21 1"/>
      <geom type="box" pos="0.26 0 0.46" size="0.12 0.09 0.10"
            contype="0" conaffinity="0" rgba="0.58 0.38 0.21 1"/>
      <geom type="box" pos="0.38 0 0.43" size="0.07 0.055 0.05"
            contype="0" conaffinity="0" rgba="0.44 0.28 0.15 1"/>
      <geom type="cylinder" pos="0.19 0 0.40" size="0.082 0.03" euler="0 0.35 0"
            contype="0" conaffinity="0" rgba="0.88 0.20 0.18 1"/>
      <geom name="dog_tail_visual" type="capsule" fromto="-0.28 0 0.35 -0.44 0 0.48" size="0.022"
            contype="0" conaffinity="0" rgba="0.50 0.32 0.17 1"/>
    </body>
    """


def _v2_goose_xml() -> str:
    """Build the freejoint white annoying goose with orange beak, webbed feet, and waddle legs."""
    conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_STATIC | BIT_ROAD | BIT_PROP
    return f"""
    <body name="goose" pos="78.000 5.050 0.000" quat="{_yaw_quat(-0.5 * math.pi)}" gravcomp="1">
      <freejoint name="goose_free"/>
      <inertial pos="0 0 0.28" mass="4.5" diaginertia="0.6 0.6 0.4"/>
      <geom name="goose_hull" type="cylinder" pos="0 0 0.30" size="0.22 0.28"
            contype="{BIT_PEDESTRIAN}" conaffinity="{conaff}" rgba="0 0 0 0"/>
      <geom name="goose_leg_l_visual" type="capsule" fromto="-0.02 0.075 0.02 -0.02 0.075 0.20" size="0.022"
            contype="0" conaffinity="0" rgba="0.96 0.48 0.08 1"/>
      <geom name="goose_leg_r_visual" type="capsule" fromto="-0.02 -0.075 0.02 -0.02 -0.075 0.20" size="0.022"
            contype="0" conaffinity="0" rgba="0.96 0.48 0.08 1"/>
      <geom name="goose_shoe_l_visual" type="box" pos="0.02 0.075 0.014" size="0.065 0.045 0.014"
            contype="0" conaffinity="0" rgba="0.96 0.48 0.08 1"/>
      <geom name="goose_shoe_r_visual" type="box" pos="0.02 -0.075 0.014" size="0.065 0.045 0.014"
            contype="0" conaffinity="0" rgba="0.96 0.48 0.08 1"/>
      <geom type="ellipsoid" pos="-0.02 0 0.28" size="0.25 0.145 0.14"
            contype="0" conaffinity="0" rgba="0.98 0.98 0.99 1"/>
      <geom type="capsule" fromto="-0.22 0 0.30 -0.33 0 0.41" size="0.062"
            contype="0" conaffinity="0" rgba="0.98 0.98 0.99 1"/>
      <geom type="ellipsoid" pos="-0.03 0.135 0.31" size="0.16 0.032 0.085"
            contype="0" conaffinity="0" rgba="0.94 0.94 0.96 1"/>
      <geom type="ellipsoid" pos="-0.03 -0.135 0.31" size="0.16 0.032 0.085"
            contype="0" conaffinity="0" rgba="0.94 0.94 0.96 1"/>
      <geom type="capsule" fromto="0.13 0 0.33 0.21 0 0.67" size="0.052"
            contype="0" conaffinity="0" rgba="0.98 0.98 0.99 1"/>
      <geom type="sphere" pos="0.22 0 0.71" size="0.076"
            contype="0" conaffinity="0" rgba="0.98 0.98 0.99 1"/>
      <geom type="box" pos="0.33 0 0.695" size="0.088 0.044 0.024"
            contype="0" conaffinity="0" rgba="0.96 0.48 0.08 1"/>
      <geom type="sphere" pos="0.24 0.056 0.735" size="0.016"
            contype="0" conaffinity="0" rgba="0.06 0.06 0.08 1"/>
      <geom type="sphere" pos="0.24 -0.056 0.735" size="0.016"
            contype="0" conaffinity="0" rgba="0.06 0.06 0.08 1"/>
    </body>
    """


def _v2_playground_xml() -> str:
    """Build Zone 2 playground grass, perimeter fence with open gate, swing set, and football."""
    pg = v2.WORLD.playground
    gx, gy = v2.WORLD.playground_gate
    pg_cx = 0.5 * (pg.x_min + pg.x_max)
    pg_cy = 0.5 * (pg.y_min + pg.y_max)
    pg_hx = 0.5 * (pg.x_max - pg.x_min)
    pg_hy = 0.5 * (pg.y_max - pg.y_min)
    gate_half = 0.90  # ASSUMPTION: 1.8 m clear opening around playground_gate lets kids & parents pass freely without collider snag.
    gate_l = gx - gate_half
    gate_r = gx + gate_half
    n_left_cx = 0.5 * (pg.x_min + gate_l)
    n_left_hx = 0.5 * (gate_l - pg.x_min)
    n_right_cx = 0.5 * (gate_r + pg.x_max)
    n_right_hx = 0.5 * (pg.x_max - gate_r)
    fence_conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_PROP
    fence_rgba = "0.78 0.64 0.44 1"
    post_rgba = "0.52 0.34 0.20 1"

    return f"""
    <body name="playground" pos="0 0 0">
      <geom name="playground_grass" type="box" pos="{pg_cx:.2f} {pg_cy:.2f} 0.05"
            size="{pg_hx:.2f} {pg_hy:.2f} 0.05"
            contype="{BIT_PROP}" conaffinity="{BIT_PROP}" rgba="0.22 0.56 0.23 1"/>
      <geom type="box" pos="{gx:.2f} {gy:.2f} 0.055" size="0.85 0.45 0.055"
            contype="0" conaffinity="0" rgba="0.64 0.60 0.54 1"/>
      <geom name="playground_fence_s" type="box" pos="{pg_cx:.2f} {pg.y_min + 0.05:.2f} 0.65"
            size="{pg_hx:.2f} 0.05 0.55"
            contype="{BIT_STATIC}" conaffinity="{fence_conaff}" rgba="{fence_rgba}"/>
      <geom name="playground_fence_w" type="box" pos="{pg.x_min + 0.05:.2f} {pg_cy:.2f} 0.65"
            size="0.05 {pg_hy - 0.10:.2f} 0.55"
            contype="{BIT_STATIC}" conaffinity="{fence_conaff}" rgba="{fence_rgba}"/>
      <geom name="playground_fence_e" type="box" pos="{pg.x_max - 0.05:.2f} {pg_cy:.2f} 0.65"
            size="0.05 {pg_hy - 0.10:.2f} 0.55"
            contype="{BIT_STATIC}" conaffinity="{fence_conaff}" rgba="{fence_rgba}"/>
      <geom name="playground_fence_n_left" type="box" pos="{n_left_cx:.2f} {pg.y_max - 0.05:.2f} 0.65"
            size="{n_left_hx:.2f} 0.05 0.55"
            contype="{BIT_STATIC}" conaffinity="{fence_conaff}" rgba="{fence_rgba}"/>
      <geom name="playground_fence_n_right" type="box" pos="{n_right_cx:.2f} {pg.y_max - 0.05:.2f} 0.65"
            size="{n_right_hx:.2f} 0.05 0.55"
            contype="{BIT_STATIC}" conaffinity="{fence_conaff}" rgba="{fence_rgba}"/>
      <geom name="playground_gate_post_l" type="box" pos="{gate_l:.2f} {pg.y_max - 0.05:.2f} 0.72"
            size="0.10 0.10 0.62"
            contype="{BIT_STATIC}" conaffinity="{fence_conaff}" rgba="{post_rgba}"/>
      <geom name="playground_gate_post_r" type="box" pos="{gate_r:.2f} {pg.y_max - 0.05:.2f} 0.72"
            size="0.10 0.10 0.62"
            contype="{BIT_STATIC}" conaffinity="{fence_conaff}" rgba="{post_rgba}"/>
      <geom type="box" pos="{gate_l:.2f} {pg.y_max - 0.05:.2f} 1.38" size="0.13 0.13 0.04"
            contype="0" conaffinity="0" rgba="0.88 0.76 0.54 1"/>
      <geom type="box" pos="{gate_r:.2f} {pg.y_max - 0.05:.2f} 1.38" size="0.13 0.13 0.04"
            contype="0" conaffinity="0" rgba="0.88 0.76 0.54 1"/>
    </body>
    <body name="playground_swing" pos="61.60 -11.90 0.10">
      <geom name="playground_swing_frame" type="box" pos="0 0 2.22" size="1.32 0.07 0.07"
            contype="{BIT_STATIC}" conaffinity="{fence_conaff}" rgba="0.88 0.24 0.18 1"/>
      <geom type="capsule" fromto="-1.25 0 2.22 -1.45 -0.85 0.0" size="0.05"
            contype="0" conaffinity="0" rgba="0.94 0.74 0.16 1"/>
      <geom type="capsule" fromto="-1.25 0 2.22 -1.45 0.85 0.0" size="0.05"
            contype="0" conaffinity="0" rgba="0.94 0.74 0.16 1"/>
      <geom type="capsule" fromto="1.25 0 2.22 1.45 -0.85 0.0" size="0.05"
            contype="0" conaffinity="0" rgba="0.94 0.74 0.16 1"/>
      <geom type="capsule" fromto="1.25 0 2.22 1.45 0.85 0.0" size="0.05"
            contype="0" conaffinity="0" rgba="0.94 0.74 0.16 1"/>
      <geom type="capsule" fromto="-0.26 0 2.18 -0.26 0 0.55" size="0.015"
            contype="0" conaffinity="0" rgba="0.72 0.75 0.78 1"/>
      <geom type="capsule" fromto="0.26 0 2.18 0.26 0 0.55" size="0.015"
            contype="0" conaffinity="0" rgba="0.72 0.75 0.78 1"/>
      <geom name="playground_swing_seat" type="box" pos="0 0 0.55" size="0.32 0.14 0.035"
            contype="0" conaffinity="0" rgba="0.14 0.44 0.86 1"/>
    </body>
    <body name="football" pos="58.10 -9.60 0.19" euler="0.20 0.25 0.70">
      <freejoint name="football_free"/>
      <inertial pos="0 0 0" mass="0.42" diaginertia="0.002 0.004 0.004"/>
      <geom name="football_hull" type="ellipsoid" size="0.145 0.088 0.088" solref="0.008 0.55"
            contype="{BIT_PROP}" conaffinity="{BIT_ROAD | BIT_STATIC | BIT_EGO | BIT_TRAFFIC | BIT_PEDESTRIAN | BIT_PROP}"
            rgba="0.54 0.25 0.09 1"/>
      <geom type="box" pos="0 0 0.075" size="0.055 0.014 0.016"
            contype="0" conaffinity="0" rgba="0.96 0.96 0.96 1"/>
    </body>
    """


def _v2_signals_xml() -> str:
    """Build 4 traffic signal pole+mast assemblies with distinct red/amber/green lenses."""
    # (direction, base_x, base_y, arm_dx, arm_dy, face_x, face_y, is_ew_green)
    signal_specs = (
        ("E", 42.4, -6.3, 0.0, 4.5, -1.0, 0.0, True),
        ("W", 27.6, 6.3, 0.0, -4.5, 1.0, 0.0, True),
        ("N", 42.4, 6.3, -4.9, 0.0, 0.0, -1.0, False),
        ("S", 27.6, -6.3, 4.9, 0.0, 0.0, 1.0, False),
    )
    parts: list[str] = []
    for direction, bx, by, adx, ady, fx, fy, is_green in signal_specs:
        arm_cx = 0.5 * adx
        arm_cy = 0.5 * ady
        arm_hx = max(0.09, 0.5 * abs(adx))
        arm_hy = max(0.09, 0.5 * abs(ady))
        hx_box = 0.18 if fx != 0.0 else 0.26
        hy_box = 0.26 if fx != 0.0 else 0.18
        head_x = adx + fx * 0.18
        head_y = ady + fy * 0.18
        lens_x = head_x + fx * 0.16
        lens_y = head_y + fy * 0.16
        red_rgba = "0.28 0.04 0.04 1" if is_green else "0.98 0.14 0.12 1"
        amber_rgba = "0.28 0.20 0.04 1"
        green_rgba = "0.12 0.95 0.34 1" if is_green else "0.05 0.24 0.08 1"
        parts.append(
            f"""
    <body name="signal_{direction}" pos="{bx:.2f} {by:.2f} 0.12">
      <geom type="cylinder" pos="0 0 2.95" size="0.11 2.95"
            contype="0" conaffinity="0" rgba="0.22 0.24 0.27 1"/>
      <geom type="box" pos="{arm_cx:.2f} {arm_cy:.2f} 5.65" size="{arm_hx:.2f} {arm_hy:.2f} 0.09"
            contype="0" conaffinity="0" rgba="0.22 0.24 0.27 1"/>
      <geom type="box" pos="{head_x:.2f} {head_y:.2f} 5.35" size="{hx_box:.2f} {hy_box:.2f} 0.62"
            contype="0" conaffinity="0" rgba="0.10 0.11 0.12 1"/>
      <geom name="signal_{direction}_red" type="sphere" pos="{lens_x:.2f} {lens_y:.2f} 5.72" size="0.14"
            contype="0" conaffinity="0" rgba="{red_rgba}"/>
      <geom name="signal_{direction}_amber" type="sphere" pos="{lens_x:.2f} {lens_y:.2f} 5.35" size="0.14"
            contype="0" conaffinity="0" rgba="{amber_rgba}"/>
      <geom name="signal_{direction}_green" type="sphere" pos="{lens_x:.2f} {lens_y:.2f} 4.98" size="0.14"
            contype="0" conaffinity="0" rgba="{green_rgba}"/>
    </body>"""
        )
    return "\n".join(parts)


def _v2_terrain_and_markings_xml() -> str:
    """Build flush sidewalks, grass strips, intersection asphalt, markings, crosswalks, and trees."""
    parts: list[str] = []
    ix_min, ix_max = v2.WORLD.intersection_x
    ix_cx = v2.WORLD.intersection_center_x
    ix_hx = 0.5 * (ix_max - ix_min)
    cw_near, cw_far = v2.WORLD.crosswalk_x

    # Cross street asphalt slab across intersection_x = [28, 42]
    parts.append(
        f'<geom type="box" pos="{ix_cx:.2f} 0 0.001" size="{ix_hx:.2f} 120.0 0.001" '
        'contype="0" conaffinity="0" rgba="0.17 0.18 0.20 1"/>'
    )

    # Upstream [-120, 24.4] & downstream [45.6, 180] main road lines
    for seg_start, seg_end in ((-120.0, 24.4), (45.6, 180.0)):
        cx = 0.5 * (seg_start + seg_end)
        hx = 0.5 * (seg_end - seg_start)
        for dy in (-0.08, 0.08):
            parts.append(
                f'<geom type="box" pos="{cx:.2f} {dy:.2f} 0.004" size="{hx:.2f} 0.045 0.004" '
                'contype="0" conaffinity="0" rgba="0.96 0.78 0.14 1"/>'
            )
        for y_edge in (-3.60, 3.60):
            parts.append(
                f'<geom type="box" pos="{cx:.2f} {y_edge:.2f} 0.004" size="{hx:.2f} 0.055 0.004" '
                'contype="0" conaffinity="0" rgba="0.93 0.94 0.96 1"/>'
            )

    # Parking ticks upstream and along north shoulder (clean_shoulder [64, 115] stays unobstructed)
    for tx in (-12.0, -4.0, 4.0, 15.0, 23.0):
        parts.append(
            f'<geom type="box" pos="{tx:.2f} -4.50 0.003" size="0.05 0.80 0.003" '
            'contype="0" conaffinity="0" rgba="0.72 0.74 0.78 1"/>'
        )
    for tx in (-12.0, -3.0, 6.0, 15.0, 23.0, 49.0, 58.0, 72.0, 85.0, 93.0, 102.0):
        parts.append(
            f'<geom type="box" pos="{tx:.2f} 4.50 0.003" size="0.05 0.80 0.003" '
            'contype="0" conaffinity="0" rgba="0.72 0.74 0.78 1"/>'
        )

    # Cross-street lane markings (north & south approaches outside intersection box)
    for cy_c, cy_h in ((-64.7, 55.1), (64.7, 55.1)):
        for dx in (-0.08, 0.08):
            parts.append(
                f'<geom type="box" pos="{ix_cx + dx:.2f} {cy_c:.2f} 0.004" size="0.045 {cy_h:.2f} 0.004" '
                'contype="0" conaffinity="0" rgba="0.96 0.78 0.14 1"/>'
            )
        for x_edge in (30.0, 40.0):
            parts.append(
                f'<geom type="box" pos="{x_edge:.2f} {cy_c:.2f} 0.004" size="0.055 {cy_h:.2f} 0.004" '
                'contype="0" conaffinity="0" rgba="0.93 0.94 0.96 1"/>'
            )

    # Stop bars at all 4 intersection approaches
    parts.append(
        '<geom type="box" pos="24.40 -1.80 0.005" size="0.22 1.72 0.005" '
        'contype="0" conaffinity="0" rgba="0.96 0.96 0.97 1"/>'
    )
    parts.append(
        '<geom type="box" pos="45.60 1.80 0.005" size="0.22 1.72 0.005" '
        'contype="0" conaffinity="0" rgba="0.96 0.96 0.97 1"/>'
    )
    parts.append(
        '<geom type="box" pos="32.50 9.40 0.005" size="2.35 0.22 0.005" '
        'contype="0" conaffinity="0" rgba="0.96 0.96 0.97 1"/>'
    )
    parts.append(
        '<geom type="box" pos="37.50 -9.40 0.005" size="2.35 0.22 0.005" '
        'contype="0" conaffinity="0" rgba="0.96 0.96 0.97 1"/>'
    )

    # Zebra crosswalk stripes at near (26.5) and far (43.5) edges
    for cw_x in (cw_near, cw_far):
        for idx in range(12):
            sy = -5.00 + idx * 0.91
            parts.append(
                f'<geom type="box" pos="{cw_x:.2f} {sy:.2f} 0.005" size="1.10 0.24 0.005" '
                'contype="0" conaffinity="0" rgba="0.96 0.97 0.98 1"/>'
            )
    # Cross-street N/S crosswalk stripes spanning curb-to-curb [28, 42]
    for cw_y in (-7.40, 7.40):
        for idx in range(14):
            sx = 28.5 + idx * 1.0
            parts.append(
                f'<geom type="box" pos="{sx:.2f} {cw_y:.2f} 0.005" size="0.24 1.15 0.005" '
                'contype="0" conaffinity="0" rgba="0.96 0.97 0.98 1"/>'
            )

    # Flush sidewalks and grass strips (zero gap at y = -6.0 and y = +6.0; disjoint XY regions avoid z-fighting).
    # Downstream south sidewalk: x in [45, 180], y in [-6.0, -5.4]
    parts.append(
        '<geom name="sidewalk_south" type="box" pos="112.50 -5.70 0.06" size="67.50 0.30 0.06" '
        'contype="0" conaffinity="0" rgba="0.69 0.70 0.72 1"/>'
    )
    # Downstream north sidewalk: x in [45, 180], y in [5.4, 6.0]
    parts.append(
        '<geom name="sidewalk_north" type="box" pos="112.50 5.70 0.06" size="67.50 0.30 0.06" '
        'contype="0" conaffinity="0" rgba="0.69 0.70 0.72 1"/>'
    )
    # Downstream north grass: x in [45, 180], y in [6.0, 14.5]
    parts.append(
        '<geom name="grass_north" type="box" pos="112.50 10.25 0.05" size="67.50 4.25 0.05" '
        'contype="0" conaffinity="0" rgba="0.24 0.52 0.24 1"/>'
    )
    # Downstream south grass flanking playground_grass [54, 64] flush at y = -6.0
    south_grass_patches = (
        (49.50, -10.50, 4.50, 4.50),   # x in [45, 54], y in [-15, -6]
        (59.00, -14.50, 5.00, 0.50),   # x in [54, 64], y in [-15, -14] behind playground
        (122.00, -10.50, 58.00, 4.50),  # x in [64, 180], y in [-15, -6]
    )
    for cx, cy, hx, hy in south_grass_patches:
        parts.append(
            f'<geom type="box" pos="{cx:.2f} {cy:.2f} 0.05" size="{hx:.2f} {hy:.2f} 0.05" '
            'contype="0" conaffinity="0" rgba="0.24 0.52 0.24 1"/>'
        )

    # Upstream sidewalks & grass strips: x in [-120, 25]
    parts.append(
        '<geom type="box" pos="-47.50 -5.70 0.06" size="72.50 0.30 0.06" '
        'contype="0" conaffinity="0" rgba="0.69 0.70 0.72 1"/>'
    )
    parts.append(
        '<geom type="box" pos="-47.50 5.70 0.06" size="72.50 0.30 0.06" '
        'contype="0" conaffinity="0" rgba="0.69 0.70 0.72 1"/>'
    )
    parts.append(
        '<geom type="box" pos="-47.50 -10.50 0.05" size="72.50 4.50 0.05" '
        'contype="0" conaffinity="0" rgba="0.24 0.52 0.24 1"/>'
    )
    parts.append(
        '<geom type="box" pos="-47.50 10.25 0.05" size="72.50 4.25 0.05" '
        'contype="0" conaffinity="0" rgba="0.24 0.52 0.24 1"/>'
    )

    # Cross-street corner sidewalks & outer grass lawns (outside x in [28, 42] and |y| >= 6.0)
    for cx_sw, cx_out, hx_out in ((26.50, -47.50, 72.50), (43.50, 112.50, 67.50)):
        for sign in (-1.0, 1.0):
            parts.append(
                f'<geom type="box" pos="{cx_sw:.2f} {sign * 63.00:.2f} 0.06" size="1.50 57.00 0.06" '
                'contype="0" conaffinity="0" rgba="0.69 0.70 0.72 1"/>'
            )
            y_outer_c = sign * (67.50 if sign < 0 else 67.25)
            y_outer_h = 52.50 if sign < 0 else 52.75
            parts.append(
                f'<geom type="box" pos="{cx_out:.2f} {y_outer_c:.2f} 0.05" size="{hx_out:.2f} {y_outer_h:.2f} 0.05" '
                'contype="0" conaffinity="0" rgba="0.24 0.52 0.24 1"/>'
            )

    # HARD LIMIT: solid curb faces prevent cost-free sidewalk entry; drop when: terrain has equivalent contact geometry.
    # The playground gate and cross street remain physically open.
    for side in (-1, 1):
        spans = ((-120., 28.), (42., 56.6), (58.4, 180.)) if side < 0 else ((-120., 28.), (42., 180.))
        # ASSUMPTION: 2.2 m curb cuts match the painted crosswalk width;
        # why: freejoint pedestrians need a real accessible crossing, not a solid shin-high wall;
        # drop when: an articulated stepping rig or measured ramp geometry replaces these cuts.
        for crosswalk in v2.WORLD.crosswalk_x:
            cut_lo, cut_hi = crosswalk-1.1, crosswalk+1.1
            spans = tuple(piece for lo, hi in spans for piece in
                          ((lo, min(hi, cut_lo)), (max(lo, cut_hi), hi)) if piece[1] > piece[0])
        for index, (lo, hi) in enumerate(spans):
            parts.append(
                f'<geom name="curb_{"south" if side < 0 else "north"}_{index}" type="box" '
                f'pos="{(lo+hi)/2:.3f} {side*5.5:.3f} 0.11" size="{(hi-lo)/2:.3f} 0.10 0.11" '
                f'contype="{BIT_STATIC}" conaffinity="{BIT_EGO | BIT_TRAFFIC | BIT_PEDESTRIAN | BIT_CYCLIST | BIT_PROP}" rgba="0.65 0.65 0.64 1"/>'
            )

    # Crisp curb edge highlights along y = +/-5.44 (above asphalt, flush inside sidewalks)
    for seg_cx, seg_hx in ((-47.50, 72.50), (112.50, 67.50)):
        for sign in (-1.0, 1.0):
            parts.append(
                f'<geom type="box" pos="{seg_cx:.2f} {sign * 5.44:.2f} 0.062" size="{seg_hx:.2f} 0.04 0.062" '
                'contype="0" conaffinity="0" rgba="0.52 0.54 0.56 1"/>'
            )

    # Streetlights along sidewalks (clear of intersection, playground gate, and clean_shoulder)
    for lx in (-10.0, 14.0, 48.0, 74.0, 100.0):
        for ly, arm_dir in ((-5.75, 1.0), (5.75, -1.0)):
            parts.append(
                f'<geom type="cylinder" pos="{lx:.1f} {ly:.2f} 2.8" size="0.08 2.8" '
                'contype="0" conaffinity="0" rgba="0.26 0.28 0.32 1"/>'
            )
            parts.append(
                f'<geom type="box" pos="{lx:.1f} {ly + arm_dir * 0.75:.2f} 5.55" size="0.06 0.75 0.05" '
                'contype="0" conaffinity="0" rgba="0.26 0.28 0.32 1"/>'
            )
            parts.append(
                f'<geom type="box" pos="{lx:.1f} {ly + arm_dir * 1.42:.2f} 5.48" size="0.15 0.20 0.05" '
                'contype="0" conaffinity="0" rgba="0.98 0.94 0.80 1"/>'
            )

    # Boulevard trees on outer grass (strictly outside playground [54, 64])
    for tx, ty in ((-10.0, -10.5), (12.0, -10.5), (49.5, -10.5), (71.5, -10.5), (94.0, -10.5),
                   (-8.0, 10.5), (14.0, 10.5), (50.0, 10.5), (72.0, 10.5), (95.0, 10.5)):
        parts.append(
            f'<geom type="cylinder" pos="{tx:.1f} {ty:.1f} 1.45" size="0.14 1.35" '
            'contype="0" conaffinity="0" rgba="0.40 0.27 0.17 1"/>'
        )
        parts.append(
            f'<geom type="sphere" pos="{tx:.1f} {ty:.1f} 3.30" size="1.25" '
            'contype="0" conaffinity="0" rgba="0.19 0.46 0.22 1"/>'
        )

    return "\n    ".join(parts)


def _v2_buildings_xml() -> str:
    """Build 8 solid, strictly non-overlapping buildings with varied architectural facades."""
    conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_PROP
    # HARD LIMIT: pairwise disjoint XY footprints with >= 2 m gaps; drop when: layout changes.
    specs = (
        _BuildingSpec(-6.0, -19.50, 10.0, 4.50, 16.0, "0.68 0.43 0.34 1", "0.42 0.28 0.24 1"),
        _BuildingSpec(14.5, -19.25, 8.5, 4.25, 13.5, "0.75 0.68 0.56 1", "0.52 0.46 0.38 1"),
        _BuildingSpec(57.0, -20.00, 10.5, 4.50, 17.5, "0.48 0.55 0.63 1", "0.32 0.37 0.43 1"),
        _BuildingSpec(86.0, -19.50, 16.0, 4.50, 20.0, "0.62 0.65 0.69 1", "0.36 0.40 0.45 1"),
        _BuildingSpec(-5.5, 19.00, 10.5, 4.50, 17.0, "0.52 0.57 0.64 1", "0.34 0.38 0.44 1"),
        _BuildingSpec(15.0, 18.75, 8.0, 4.25, 14.5, "0.64 0.41 0.33 1", "0.42 0.27 0.23 1"),
        _BuildingSpec(58.5, 19.00, 12.0, 4.50, 16.0, "0.73 0.66 0.55 1", "0.48 0.43 0.36 1"),
        _BuildingSpec(88.5, 19.25, 15.5, 4.75, 18.5, "0.44 0.49 0.55 1", "0.28 0.32 0.38 1"),
    )
    parts: list[str] = []
    for idx, b in enumerate(specs):
        parts.append(
            f'<geom name="building_{idx}" type="box" pos="{b.cx:.2f} {b.cy:.2f} {0.5 * b.height:.2f}" '
            f'size="{b.hx:.2f} {b.hy:.2f} {0.5 * b.height:.2f}" '
            f'contype="{BIT_STATIC}" conaffinity="{conaff}" rgba="{b.facade_rgba}"/>'
        )
        # Ground-floor architectural plinth & rooftop cornice + penthouse accent (non-colliding).
        parts.append(
            f'<geom type="box" pos="{b.cx:.2f} {b.cy:.2f} 1.40" size="{b.hx + 0.06:.2f} {b.hy + 0.06:.2f} 1.40" '
            f'contype="0" conaffinity="0" rgba="{b.trim_rgba}"/>'
        )
        parts.append(
            f'<geom type="box" pos="{b.cx:.2f} {b.cy:.2f} {b.height - 0.35:.2f}" '
            f'size="{b.hx + 0.14:.2f} {b.hy + 0.14:.2f} 0.35" '
            f'contype="0" conaffinity="0" rgba="{b.trim_rgba}"/>'
        )
        parts.append(
            f'<geom type="box" pos="{b.cx:.2f} {b.cy:.2f} {b.height + 0.70:.2f}" '
            f'size="{0.38 * b.hx:.2f} {0.42 * b.hy:.2f} 0.70" '
            f'contype="0" conaffinity="0" rgba="{b.trim_rgba}"/>'
        )
        for wz in range(4, int(b.height) - 1, 3):
            parts.append(
                f'<geom type="box" pos="{b.cx:.2f} {b.cy:.2f} {wz:.1f}" '
                f'size="{b.hx + 0.04:.2f} {b.hy + 0.04:.2f} 0.52" '
                f'contype="0" conaffinity="0" rgba="{b.glass_rgba}"/>'
            )
    return "\n    ".join(parts)


def _v2_potholes_xml(enable_potholes: bool) -> str:
    """Emit Zone 3 pothole geoms only when enabled."""
    if not enable_potholes:
        return ""
    poses = ((69.5, -1.6), (74.8, -2.5), (81.0, 1.4), (86.5, -1.3))
    parts: list[str] = []
    for idx, (px, py) in enumerate(poses):
        parts.append(
            f'<geom name="pothole_{idx}" type="cylinder" pos="{px:.2f} {py:.2f} 0.002" '
            'size="0.58 0.002" contype="0" conaffinity="0" rgba="0.06 0.06 0.07 1"/>'
        )
        parts.append(
            f'<geom type="cylinder" pos="{px:.2f} {py:.2f} 0.0025" '
            'size="0.40 0.002" contype="0" conaffinity="0" rgba="0.26 0.22 0.19 1"/>'
        )
    return "\n    ".join(parts)


def build_v2_scene_xml(enable_potholes: bool = False) -> str:
    """Assemble the complete Sim v2 MuJoCo MJCF XML matching streetcraft.v2_contract."""
    ego_cameras = (
        '<camera name="driver_pov" pos="0.95 0.25 0.95" xyaxes="0 -1 0 0 0 1"/>\n      '
        '<camera name="chase" pos="-7.50 0.0 3.00" xyaxes="0 -1 0 0.22 0 0.975"/>'
    )
    ego_x, ego_y = v2.WORLD.ego_spawn
    car_conaff = BIT_EGO | BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_STATIC | BIT_PROP

    ego_body, ego_act = _v2_car_xml(
        v2.EGO_BODY, ego_x, ego_y, 0.0, EGO_STYLE,
        BIT_EGO, BIT_TRAFFIC | BIT_CYCLIST | BIT_PEDESTRIAN | BIT_STATIC | BIT_PROP,
        cameras_xml=ego_cameras,
    )
    tail_body, tail_act = _v2_car_xml(
        "tailgater", -4.5, v2.WORLD.right_lane_y, 0.0, TAILGATER_STYLE,
        BIT_TRAFFIC, car_conaff,
    )
    runner_body, runner_act = _v2_car_xml(
        "runner", 32.5, 13.0, -0.5 * math.pi, RUNNER_STYLE,
        BIT_TRAFFIC, car_conaff, is_suv=True,
    )
    runner2_body, runner2_act = _v2_car_xml(
        "runner2", 37.5, -12.5, 0.5 * math.pi, RUNNER2_STYLE,
        BIT_TRAFFIC, car_conaff,
    )
    oncoming_body, oncoming_act = _v2_car_xml(
        "oncoming", 88.0, v2.WORLD.left_lane_y, math.pi, ONCOMING_STYLE,
        BIT_TRAFFIC, car_conaff, has_highbeams=True,
    )

    oncoming2_body, oncoming2_act = _v2_car_xml(
        "oncoming2", 112.0, v2.WORLD.left_lane_y, math.pi, RUNNER2_STYLE,
        BIT_TRAFFIC, car_conaff,
    )
    puller_styles = (
        CarAppearance("0.32 0.56 0.78 1", "0.22 0.42 0.62 1"),
        CarAppearance("0.68 0.28 0.36 1", "0.52 0.18 0.26 1"),
        CarAppearance("0.28 0.64 0.54 1", "0.18 0.48 0.40 1"),
        CarAppearance("0.74 0.66 0.48 1", "0.56 0.50 0.34 1"),
        CarAppearance("0.52 0.44 0.74 1", "0.38 0.30 0.56 1"),
    )
    puller_bodies: list[str] = []
    puller_acts: list[str] = []
    for pidx, (px, py, pyaw) in enumerate(
        ((66.5, 4.50, math.pi), (75.5, -4.55, 0.0), (84.0, 4.50, math.pi), (93.0, -4.55, 0.0), (102.0, 4.50, math.pi))
    ):
        pb, pa = _v2_car_xml(f"puller_{pidx}", px, py, pyaw, puller_styles[pidx], BIT_TRAFFIC, car_conaff)
        puller_bodies.append(pb)
        puller_acts.append(pa)

    cyc_specs = (
        ("cross_cyc", 30.8, 7.6, -0.5 * math.pi, "0.96 0.88 0.14 1", "0.18 0.72 0.88 1", "0.95 0.95 0.97 1"),
        ("cyc_0", 67.5, -2.5, 0.0, "0.88 0.24 0.64 1", "0.20 0.80 0.54 1", "0.95 0.95 0.97 1"),
        ("cyc_1", 77.5, -2.2, 0.0, "0.94 0.36 0.14 1", "0.18 0.48 0.90 1", "0.22 0.24 0.28 1"),
        ("cyc_2", 85.0, 3.15, math.pi, "0.14 0.78 0.62 1", "0.90 0.82 0.18 1", "0.95 0.95 0.97 1"),
        ("cyc_3", 95.0, -2.4, 0.0, "0.78 0.20 0.24 1", "0.24 0.62 0.90 1", "0.95 0.95 0.97 1"),
    )
    cyc_bodies: list[str] = []
    cyc_acts: list[str] = []
    for cname, cx, cy, cyaw, jersey, frame, helmet in cyc_specs:
        cb, ca = _v2_cyclist_xml(cname, cx, cy, cyaw, jersey, frame, helmet)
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
        _HumanSpec("ped_1", 26.8, -6.3, 0.12, math.pi/2, 1.75, 74.0, 0.25,
                   "0.94 0.86 0.18 1", "0.18 0.30 0.54 1", "0.88 0.72 0.60 1", "0.22 0.16 0.12 1",
                   arm_lift=0.20, vest_rgba="0.98 0.44 0.08 1"),
    )
    human_bodies = "".join(_v2_human_xml(spec) for spec in human_specs)

    return f"""<mujoco model="streetcraft_v2">
  <compiler angle="radian"/>
  <option timestep="{v2.PHYSICS_DT:.6f}" integrator="implicitfast"/>
  <visual>
    <global offwidth="1920" offheight="1080" fovy="48"/>
    <quality shadowsize="4096" offsamples="4"/>
    <headlight ambient="0.38 0.40 0.44" diffuse="0.46 0.46 0.46" specular="0.10 0.10 0.10"/>
    <map znear="0.002" zfar="12.0" fogstart="2.5" fogend="6.0"/>
    <rgba fog="0.78 0.86 0.94 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.42 0.66 0.90" rgb2="0.84 0.90 0.96" width="256" height="256"/>
    <texture name="asphalt_tex" type="2d" builtin="flat" rgb1="0.17 0.18 0.20" width="64" height="64"/>
    <material name="asphalt_mat" texture="asphalt_tex" reflectance="0.0" shininess="0.06" specular="0.05"/>
  </asset>
  <worldbody>
    <light pos="30 22 58" dir="0.12 -0.22 -0.97" directional="true"
           diffuse="0.90 0.88 0.84" specular="0.24 0.24 0.24" castshadow="true"/>
    <camera name="birdseye" pos="55.0 -14.0 65.0" xyaxes="1 0 0 0 0.9817 0.1904"/>
    <geom name="road_ground" type="plane" size="250 150 0.1"
          contype="{BIT_ROAD}" conaffinity="{BIT_TIRE | BIT_PEDESTRIAN | BIT_PROP}"
          material="asphalt_mat" friction="0.95 0.003 0.0005"/>
    {_v2_terrain_and_markings_xml()}
    {_v2_buildings_xml()}
    {_v2_signals_xml()}
    {_v2_playground_xml()}
    {_v2_van_xml()}
    {_v2_all_parked_cars_xml()}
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
    {_v2_goose_xml()}
    {_v2_dog_xml()}
    {_v2_construction_xml()}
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
