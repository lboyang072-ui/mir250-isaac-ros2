"""MiR250 speed-planning comparison v3 for NVIDIA Isaac Sim 6.2.

Both planners anticipate the same braking-dependent protective envelope.
Only their obstacle occupancy models differ. Improvement is measured, never
guaranteed. A shared stop-line supervisor checks whether waiting one navigation
cycle before emergency braking would leave the robot in the obstacle's path.
It uses the current obstacle state and a constant-velocity extrapolation;
neither planner receives the obstacle's future ground-truth trajectory.
Use --planner-constraints distance-only for the old planner constraint ablation
applied to BOTH methods. Windows/Isaac runtime validation is pending.

This is a simplified kinematic research model, not an official MiR250 digital
twin or a certified safety system. Both planners run online from measurements
created at simulation time. The scene actors are visual USD geometry updated
from a fixed-step Isaac physics callback; contact dynamics are not modelled.

Run from a Windows Isaac Sim installation, for example:
    python.bat C:\\MiR250_Isaac\\mir250_predictive_v3.py

Output: paired_metrics.csv, reference_trace.csv, predictive_trace.csv,
summary.json, and mir250_intersection_scene.usd in --output-dir.

The standalone launch order and current physics callback API follow the Isaac
Sim 6.2 documentation:
https://docs.isaacsim.omniverse.nvidia.com/6.2.0/python_scripting/manual_standalone_python.html
https://docs.isaacsim.omniverse.nvidia.com/6.2.0/py/source/extensions/isaacsim.core.simulation_manager/docs/index.html
"""

from __future__ import annotations

import argparse
import csv
import json
import hashlib
from importlib import metadata
import math
import platform
import random
import shutil
import statistics
import sys
import traceback
from datetime import datetime
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCRIPT_VERSION = "3.2-ros2-integration"


@dataclass(frozen=True)
class Config:
    robot_length_m: float = 0.80
    robot_width_m: float = 0.58
    robot_height_m: float = 0.28
    obstacle_radius_m: float = 0.25
    obstacle_height_m: float = 0.65
    robot_radius_m: float = field(init=False)

    route_start_x_m: float = -4.0
    route_goal_x_m: float = 4.0
    speed_cap_mps: float = 0.60
    acceleration_mps2: float = 0.50
    braking_mps2: float = 0.80
    physics_dt_s: float = 0.05
    navigation_dt_s: float = 0.10
    prediction_horizon_s: float = 3.0
    observation_history: int = 6
    candidate_count: int = 13
    minimum_clearance_m: float = 0.15
    field_extra_margin_m: float = 0.065
    protective_release_s: float = 2.0
    max_run_time_s: float = 45.0
    lane_separation_m: float = 1.2
    safety_preview_s: float = 8.0
    planner_constraints: str = "guard-aware"
    speed_change_weight: float = 0.1

    def __post_init__(self) -> None:
        object.__setattr__(self, "robot_radius_m", 0.5 * math.hypot(self.robot_length_m, self.robot_width_m))

    @property
    def safe_center_distance_m(self) -> float:
        return self.robot_radius_m + self.obstacle_radius_m + self.minimum_clearance_m

    @property
    def protective_center_distance_m(self) -> float:
        return self.safe_center_distance_m + self.field_extra_margin_m

    @property
    def candidate_speeds(self) -> tuple[float, ...]:
        if self.candidate_count < 2:
            return (0.0,)
        return tuple(self.speed_cap_mps * i / (self.candidate_count - 1) for i in range(self.candidate_count))


@dataclass(frozen=True)
class Scenario:
    scenario_id: str = "CROSSING_01"
    obstacle_speed_mps: float = 0.60
    obstacle_crossing_time_s: float = 5.50
    obstacle_direction: int = 1
    noise_sigma_m: float = 0.0
    seed: int = 20261020

    def obstacle_xy(self, t_s: float, lane_y_m: float, cfg: Config) -> tuple[float, float]:
        start_y = lane_y_m - self.obstacle_direction * self.obstacle_speed_mps * self.obstacle_crossing_time_s
        return 0.0, start_y + self.obstacle_direction * self.obstacle_speed_mps * t_s

    @property
    def obstacle_velocity_xy(self) -> tuple[float, float]:
        return 0.0, self.obstacle_direction * self.obstacle_speed_mps


def validate_paired_scenario(scenario: Scenario, cfg: Config) -> dict[str, Any]:
    """Verify the two displayed copies have identical lane-relative conditions."""
    lane_positions = (-cfg.lane_separation_m / 2, cfg.lane_separation_m / 2)
    check_times = (0.0, scenario.obstacle_crossing_time_s, scenario.obstacle_crossing_time_s + 1.0, cfg.max_run_time_s)
    max_relative_position_error = 0.0
    for t_s in check_times:
        relative_y = [scenario.obstacle_xy(t_s, lane_y, cfg)[1] - lane_y for lane_y in lane_positions]
        max_relative_position_error = max(max_relative_position_error, abs(relative_y[0] - relative_y[1]))
    velocity = scenario.obstacle_velocity_xy
    if max_relative_position_error > 1e-9 or velocity != (0.0, scenario.obstacle_direction * scenario.obstacle_speed_mps):
        raise RuntimeError("Paired scenario mismatch: lane-relative obstacle conditions are not identical")
    return {
        "passed": True,
        "design": "two independently animated obstacle copies, translated with their paired lanes",
        "lane_y_positions_m": list(lane_positions),
        "obstacle_speed_mps": scenario.obstacle_speed_mps,
        "crossing_time_relative_to_each_lane_s": scenario.obstacle_crossing_time_s,
        "noise_sigma_m": scenario.noise_sigma_m,
        "seed": scenario.seed,
        "max_lane_relative_position_difference_m": round(max_relative_position_error, 12),
        "interpretation": "Both obstacle copies have identical position relative to their own lane at every checked time and identical velocity.",
    }


@dataclass
class Sample:
    t_s: float
    x_m: float
    y_m: float


@dataclass
class Agent:
    method: str
    lane_y_m: float
    x_m: float
    speed_mps: float = 0.0
    target_speed_mps: float = 0.0
    status: str = "RUNNING"
    protective_stop: bool = False
    protective_stop_count: int = 0
    preemptive_yield_count: int = 0
    protective_reason: str = ""
    clear_timer_s: float = 0.0
    min_clearance_m: float = math.inf
    safety_violation: bool = False
    collision: bool = False
    finish_time_s: float | None = None
    wait_time_s: float = 0.0
    history: deque[Sample] = field(default_factory=deque)
    rng: random.Random = field(default_factory=random.Random)
    last_measured_xy: tuple[float, float] | None = None
    estimated_velocity_xy: tuple[float, float] = (0.0, 0.0)
    predicted_xy: tuple[float, float] | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)


def approach(current: float, target: float, delta: float) -> float:
    if target >= current:
        return min(target, current + delta)
    return max(target, current - delta)


def estimate_velocity(history: deque[Sample]) -> tuple[float, float]:
    samples = list(history)
    if len(samples) < 2:
        return 0.0, 0.0
    mean_t = sum(s.t_s for s in samples) / len(samples)
    mean_x = sum(s.x_m for s in samples) / len(samples)
    mean_y = sum(s.y_m for s in samples) / len(samples)
    denom = sum((s.t_s - mean_t) ** 2 for s in samples)
    if denom < 1e-12:
        return 0.0, 0.0
    vx = sum((s.t_s - mean_t) * (s.x_m - mean_x) for s in samples) / denom
    vy = sum((s.t_s - mean_t) * (s.y_m - mean_y) for s in samples) / denom
    return vx, vy


def candidate_is_safe(
    agent: Agent,
    measured_xy: tuple[float, float],
    estimated_velocity_xy: tuple[float, float],
    candidate_mps: float,
    method: str,
    cfg: Config,
) -> bool:
    """Common rollout and margin; only obstacle occupancy prediction differs."""
    x = agent.x_m
    v = agent.speed_mps
    ox0, oy0 = measured_xy
    ovx, ovy = estimated_velocity_xy if method == "predictive" else (0.0, 0.0)
    steps = max(1, round(cfg.prediction_horizon_s / cfg.physics_dt_s))
    for i in range(1, steps + 1):
        tau = i * cfg.physics_dt_s
        rate = cfg.acceleration_mps2 if candidate_mps >= v else cfg.braking_mps2
        v = approach(v, candidate_mps, rate * cfg.physics_dt_s)
        x = min(cfg.route_goal_x_m, x + v * cfg.physics_dt_s)
        if method == "reference":
            ox, oy = ox0, oy0
        else:
            ox, oy = ox0 + ovx * tau, oy0 + ovy * tau
        if math.hypot(x - ox, agent.lane_y_m - oy) < cfg.safe_center_distance_m:
            return False
        if cfg.planner_constraints == "guard-aware":
            # Predict the independent safety monitor's trigger, using ONLY the
            # planner's observed/static or fitted/dynamic obstacle model.
            distance, trigger_distance, closing = protection_envelope(
                x, agent.lane_y_m, v, (ox, oy), (ovx, ovy), cfg
            )
            # One navigation cycle of approach provides a discretization/
            # response margin. Same expression and settings for both methods.
            if distance <= trigger_distance + closing * cfg.navigation_dt_s:
                return False
    return True


def protection_envelope(
    robot_x: float, robot_y: float, speed: float,
    obstacle_xy: tuple[float, float],
    obstacle_velocity_xy: tuple[float, float], cfg: Config,
) -> tuple[float, float, float]:
    """Shared radial research-model trigger; not a certified stopping model."""
    dx, dy = obstacle_xy[0] - robot_x, obstacle_xy[1] - robot_y
    distance = math.hypot(dx, dy)
    if distance > 1e-9:
        closing = max(0.0, -(dx * (obstacle_velocity_xy[0] - speed)
                             + dy * obstacle_velocity_xy[1]) / distance)
    else:
        closing = cfg.speed_cap_mps + math.hypot(*obstacle_velocity_xy)
    threshold = cfg.protective_center_distance_m + closing**2 / (2.0 * cfg.braking_mps2)
    return distance, threshold, closing


def projected_min_clearance(
    agent: Agent,
    obstacle_xy: tuple[float, float],
    obstacle_velocity_xy: tuple[float, float],
    cfg: Config,
    *,
    command_steps: int,
) -> float:
    """Minimum clearance if the current command runs briefly, then brakes.

    The obstacle is extrapolated from its CURRENT state and velocity only.
    command_steps=0 means emergency braking starts now; a positive count
    models a short decision delay. The robot then remains stationary.
    """
    x, v, t_s = agent.x_m, agent.speed_mps, 0.0
    dt = cfg.physics_dt_s
    radius_sum = cfg.robot_radius_m + cfg.obstacle_radius_m
    minimum = math.hypot(x - obstacle_xy[0], agent.lane_y_m - obstacle_xy[1]) - radius_sum
    for step in range(round(cfg.safety_preview_s / dt)):
        if step < command_steps:
            target = agent.target_speed_mps
            rate = cfg.acceleration_mps2 if target >= v else cfg.braking_mps2
        else:
            target = 0.0
            rate = cfg.braking_mps2
        v = approach(v, target, rate * dt)
        x = min(cfg.route_goal_x_m, x + v * dt)
        t_s += dt
        ox = obstacle_xy[0] + obstacle_velocity_xy[0] * t_s
        oy = obstacle_xy[1] + obstacle_velocity_xy[1] * t_s
        minimum = min(minimum, math.hypot(x - ox, agent.lane_y_m - oy) - radius_sum)
    return minimum


def plan_speed(
    agent: Agent,
    measured_xy: tuple[float, float],
    estimated_velocity_xy: tuple[float, float],
    cfg: Config,
) -> float:
    best_speed = 0.0
    best_score = -math.inf
    for candidate in cfg.candidate_speeds:
        if not candidate_is_safe(agent, measured_xy, estimated_velocity_xy, candidate, agent.method, cfg):
            continue
        x = agent.x_m
        v = agent.speed_mps
        steps = max(1, round(cfg.prediction_horizon_s / cfg.physics_dt_s))
        for _ in range(steps):
            rate = cfg.acceleration_mps2 if candidate >= v else cfg.braking_mps2
            v = approach(v, candidate, rate * cfg.physics_dt_s)
            x = min(cfg.route_goal_x_m, x + v * cfg.physics_dt_s)
        progress = x - agent.x_m
        score = progress - cfg.speed_change_weight * (candidate - agent.speed_mps) ** 2
        if score > best_score:
            best_score, best_speed = score, candidate
    return best_speed


class Scene:
    """Programmatic USD scene. The robot is an explicitly simplified visual model."""

    def __init__(self, app: Any, output_dir: Path, cfg: Config):
        from pxr import Gf, UsdGeom, UsdLux, UsdPhysics
        import omni.usd

        self.Gf, self.UsdGeom = Gf, UsdGeom
        self.output_dir = output_dir
        ctx = omni.usd.get_context()
        ctx.new_stage()
        self.stage = ctx.get_stage()
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.stage.SetTimeCodesPerSecond(1.0 / cfg.physics_dt_s)
        UsdGeom.Xform.Define(self.stage, "/World")
        physics_scene = UsdPhysics.Scene.Define(self.stage, "/World/PhysicsScene")
        physics_scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
        physics_scene.CreateGravityMagnitudeAttr().Set(0.0)
        dome = UsdLux.DomeLight.Define(self.stage, "/World/Light")
        dome.CreateIntensityAttr(700.0)

        self._box("/World/Floor", (0.0, 0.0, -0.10), (13.0, 13.0, 0.20), (0.43, 0.48, 0.52))
        self._box("/World/Crosswalk", (0.0, 0.0, 0.052), (1.55, 10.0, 0.006), (0.66, 0.69, 0.68))
        for stripe_index, x in enumerate((-0.60, -0.36, -0.12, 0.12, 0.36, 0.60)):
            self._box(
                f"/World/CrosswalkStripe_{stripe_index:02d}",
                (x, 0.0, 0.058), (0.08, 9.9, 0.006), (0.91, 0.92, 0.88),
            )
        agents = [
            Agent("reference", -cfg.lane_separation_m / 2, cfg.route_start_x_m),
            Agent("predictive", cfg.lane_separation_m / 2, cfg.route_start_x_m),
        ]
        self.robots: dict[str, dict[str, Any]] = {}
        self.obstacles: dict[str, dict[str, Any]] = {}
        colors = {
            "reference": (0.12, 0.40, 0.78),
            "predictive": (0.08, 0.60, 0.43),
        }
        for agent in agents:
            label = agent.method.title()
            self._box(
                f"/World/{label}Lane",
                (0.0, agent.lane_y_m, 0.025),
                (9.3, 0.92, 0.05),
                (0.13, 0.17, 0.21),
            )
            for edge_index, edge_y in enumerate((agent.lane_y_m - 0.43, agent.lane_y_m + 0.43)):
                self._box(
                    f"/World/{label}LaneEdge_{edge_index}",
                    (0.0, edge_y, 0.055), (9.15, 0.025, 0.008), (0.72, 0.78, 0.78),
                )
            for dash_index, dash_x in enumerate(
                [x * 0.75 for x in range(-5, -1)] + [x * 0.75 for x in range(2, 6)]
            ):
                self._box(
                    f"/World/{label}LaneCenterDash_{dash_index:02d}",
                    (dash_x, agent.lane_y_m, 0.056), (0.38, 0.022, 0.008), (0.73, 0.79, 0.79),
                )
            self._box(
                f"/World/{label}ApproachStopLine",
                (-0.92, agent.lane_y_m, 0.057), (0.07, 0.79, 0.010), (0.98, 0.66, 0.12),
            )
            self._box(
                f"/World/{label}StartMark",
                (cfg.route_start_x_m, agent.lane_y_m, 0.06),
                (0.10, 0.92, 0.035),
                (0.18, 0.82, 0.96),
            )
            self._box(
                f"/World/{label}GoalMark",
                (cfg.route_goal_x_m, agent.lane_y_m, 0.06),
                (0.10, 0.92, 0.035),
                (0.98, 0.68, 0.12),
            )
            chassis = self._box(
                f"/World/{label}ChassisBumper",
                (agent.x_m, agent.lane_y_m, 0.060),
                (cfg.robot_length_m, cfg.robot_width_m, 0.10),
                (0.055, 0.075, 0.09),
            )
            body = self._box(
                f"/World/{label}MiR250SimplifiedBody",
                (agent.x_m, agent.lane_y_m, 0.155),
                (cfg.robot_length_m * 0.90, cfg.robot_width_m * 0.90, 0.16),
                colors[agent.method],
            )
            top = self._box(
                f"/World/{label}TopPlate",
                (agent.x_m - 0.035, agent.lane_y_m, 0.244),
                (0.43, 0.36, 0.035),
                (0.075, 0.095, 0.12),
            )
            front_marker = self._box(
                f"/World/{label}FrontDirectionMarker",
                (agent.x_m + cfg.robot_length_m * 0.36, agent.lane_y_m, 0.240),
                (0.075, 0.44, 0.018),
                (0.98, 0.76, 0.18),
            )
            obstacle_color = (0.95, 0.48, 0.08) if agent.method == "reference" else (0.04, 0.72, 0.88)
            obstacle = self._cylinder(
                f"/World/{label}CrossingObstacle",
                (0.0, agent.lane_y_m - 3.3, cfg.obstacle_height_m / 2),
                cfg.obstacle_radius_m,
                cfg.obstacle_height_m,
                obstacle_color,
            )
            obstacle_base = self._cylinder(
                f"/World/{label}ObstacleBase",
                (0.0, agent.lane_y_m - 3.3, 0.045),
                cfg.obstacle_radius_m * 0.84, 0.09, (0.11, 0.14, 0.17),
            )
            obstacle_cap = self._cylinder(
                f"/World/{label}ObstacleCap",
                (0.0, agent.lane_y_m - 3.3, cfg.obstacle_height_m - 0.012),
                cfg.obstacle_radius_m * 0.48, 0.024, (0.94, 0.94, 0.88),
            )
            self.robots[agent.method] = {
                "chassis": chassis, "body": body, "top": top, "front_marker": front_marker,
            }
            self.obstacles[agent.method] = {
                "body": obstacle, "base": obstacle_base, "cap": obstacle_cap,
            }

        # Shelves are deliberately kept outside the crossing corridor.
        rack_index = 0
        for rack_center_x in (-3.0, 0.0, 3.0):
            for side in (-1, 1):
                rack_y = side * 5.35
                for post_offset in (-0.88, 0.88):
                    self._box(
                        f"/World/RackPost_{rack_index:02d}",
                        (rack_center_x + post_offset, rack_y, 0.82),
                        (0.09, 0.12, 1.64), (0.91, 0.48, 0.12),
                    )
                    rack_index += 1
                for level_index, level_z in enumerate((0.42, 0.93, 1.44)):
                    self._box(
                        f"/World/RackBeam_{rack_index:02d}",
                        (rack_center_x, rack_y, level_z),
                        (1.84, 0.14, 0.07), (0.16, 0.20, 0.24),
                    )
                    rack_index += 1
                self._box(
                    f"/World/RackPallet_{rack_index:02d}",
                    (rack_center_x, rack_y, 0.70), (0.84, 0.62, 0.46), (0.54, 0.38, 0.22),
                )
                rack_index += 1

        self.camera = self._camera()
        self._set_viewport_camera()
        self.stage.GetRootLayer().Export(str(output_dir / "mir250_intersection_scene.usd"))

    def _box(self, path: str, xyz: tuple[float, float, float], size: tuple[float, float, float], color: tuple[float, float, float]) -> dict[str, Any]:
        cube = self.UsdGeom.Cube.Define(self.stage, path)
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([self.Gf.Vec3f(*color)])
        xform = self.UsdGeom.Xformable(cube)
        translate = xform.AddTranslateOp()
        translate.Set(self.Gf.Vec3d(*xyz))
        scale = xform.AddScaleOp()
        scale.Set(self.Gf.Vec3f(*size))
        return {"translate": translate}

    def _cylinder(self, path: str, xyz: tuple[float, float, float], radius: float, height: float, color: tuple[float, float, float]) -> dict[str, Any]:
        cyl = self.UsdGeom.Cylinder.Define(self.stage, path)
        cyl.CreateRadiusAttr(radius)
        cyl.CreateHeightAttr(height)
        cyl.CreateAxisAttr(self.UsdGeom.Tokens.z)
        cyl.CreateDisplayColorAttr([self.Gf.Vec3f(*color)])
        translate = self.UsdGeom.Xformable(cyl).AddTranslateOp()
        translate.Set(self.Gf.Vec3d(*xyz))
        return {"translate": translate}

    def _camera(self) -> Any:
        camera = self.UsdGeom.Camera.Define(self.stage, "/World/OverviewCamera")
        camera.CreateFocalLengthAttr(21.0)
        xform = self.UsdGeom.Xformable(camera)
        xform.AddTranslateOp().Set(self.Gf.Vec3d(0.0, -11.3, 13.4))
        xform.AddRotateXYZOp().Set(self.Gf.Vec3f(41.0, 0.0, 0.0))
        return camera

    def _set_viewport_camera(self) -> None:
        from isaacsim.core.rendering_manager import ViewportManager

        ViewportManager.set_camera(self.camera)

    def update(self, agents: list[Agent], scenario: Scenario, t_s: float, cfg: Config) -> None:
        for agent in agents:
            label = agent.method
            z = 0.060
            self.robots[label]["chassis"]["translate"].Set(self.Gf.Vec3d(agent.x_m, agent.lane_y_m, z))
            self.robots[label]["body"]["translate"].Set(self.Gf.Vec3d(agent.x_m, agent.lane_y_m, 0.155))
            self.robots[label]["top"]["translate"].Set(self.Gf.Vec3d(agent.x_m - 0.035, agent.lane_y_m, 0.244))
            self.robots[label]["front_marker"]["translate"].Set(
                self.Gf.Vec3d(agent.x_m + cfg.robot_length_m * 0.36, agent.lane_y_m, 0.240)
            )
            ox, oy = scenario.obstacle_xy(t_s, agent.lane_y_m, cfg)
            self.obstacles[label]["body"]["translate"].Set(self.Gf.Vec3d(ox, oy, cfg.obstacle_height_m / 2))
            self.obstacles[label]["base"]["translate"].Set(self.Gf.Vec3d(ox, oy, 0.045))
            self.obstacles[label]["cap"]["translate"].Set(
                self.Gf.Vec3d(ox, oy, cfg.obstacle_height_m - 0.012)
            )


class LiveController:
    def __init__(
        self, scene: Scene, scenario: Scenario, cfg: Config,
        *, round_index: int = 1, round_count: int = 1,
        output_dir: Path | None = None,
        runtime_info: dict[str, Any] | None = None,
    ):
        self.scene, self.scenario, self.cfg = scene, scenario, cfg
        self.round_index, self.round_count = round_index, round_count
        self.output_dir = output_dir
        self.runtime_info = runtime_info or {}
        self.sim_time_s = 0.0
        self.nav_elapsed_s = 0.0
        self.agents = [
            Agent("reference", -cfg.lane_separation_m / 2, cfg.route_start_x_m, history=deque(maxlen=cfg.observation_history), rng=random.Random(scenario.seed)),
            Agent("predictive", cfg.lane_separation_m / 2, cfg.route_start_x_m, history=deque(maxlen=cfg.observation_history), rng=random.Random(scenario.seed)),
        ]
        self.ros2_io = None
        self.finished = False
        self.results_saved = False
        self.failure: str | None = None

    def physics_pre_step(self, dt: float, _context: Any) -> None:
        """Called by Isaac Sim once per physics step; dt is simulation-time dt."""
        if self.finished or dt <= 0.0:
            return
        cfg, scenario = self.cfg, self.scenario
        t_now = self.sim_time_s
        if self.ros2_io is not None:
            self.ros2_io.step(t_now)
        self.nav_elapsed_s += dt
        nav_due = self.nav_elapsed_s + 1e-9 >= cfg.navigation_dt_s
        if nav_due:
            self.nav_elapsed_s -= cfg.navigation_dt_s

        for agent in self.agents:
            if agent.status != "RUNNING":
                continue
            true_xy = scenario.obstacle_xy(t_now, agent.lane_y_m, cfg)
            if nav_due:
                measured = (
                    true_xy[0] + agent.rng.gauss(0.0, scenario.noise_sigma_m),
                    true_xy[1] + agent.rng.gauss(0.0, scenario.noise_sigma_m),
                )
                agent.history.append(Sample(t_now, measured[0], measured[1]))
                agent.last_measured_xy = measured
                agent.estimated_velocity_xy = estimate_velocity(agent.history)
                vx, vy = agent.estimated_velocity_xy if agent.method == "predictive" else (0.0, 0.0)
                agent.predicted_xy = (measured[0] + vx * cfg.prediction_horizon_s, measured[1] + vy * cfg.prediction_horizon_s)
                if self.ros2_io is not None and agent.method == "predictive":
                    self.ros2_io.observe(t_now, agent, measured)
                elif not agent.protective_stop:
                    agent.target_speed_mps = plan_speed(agent, measured, agent.estimated_velocity_xy, cfg)

            external = self.ros2_io is not None and agent.method == "predictive"
            command_age = None
            if external:
                agent.target_speed_mps, command_age = self.ros2_io.target(t_now)

            self._protective_monitor(agent, true_xy, scenario.obstacle_velocity_xy, dt)
            target = 0.0 if agent.protective_stop else agent.target_speed_mps
            planner_target = agent.target_speed_mps
            accel = cfg.acceleration_mps2 if target >= agent.speed_mps else cfg.braking_mps2
            agent.speed_mps = approach(agent.speed_mps, target, accel * dt)
            agent.x_m = min(cfg.route_goal_x_m, agent.x_m + agent.speed_mps * dt)

            t_next = t_now + dt
            obstacle_next = scenario.obstacle_xy(t_next, agent.lane_y_m, cfg)
            center_distance = math.hypot(agent.x_m - obstacle_next[0], agent.lane_y_m - obstacle_next[1])
            clearance = center_distance - cfg.robot_radius_m - cfg.obstacle_radius_m
            agent.min_clearance_m = min(agent.min_clearance_m, clearance)
            agent.safety_violation = agent.safety_violation or clearance < cfg.minimum_clearance_m
            agent.collision = agent.collision or clearance <= 0.0
            if agent.speed_mps < 0.05 and agent.x_m < cfg.route_goal_x_m:
                agent.wait_time_s += dt

            if agent.collision:
                agent.status = "COLLISION"
                agent.target_speed_mps = 0.0
                agent.speed_mps = 0.0
            elif agent.x_m >= cfg.route_goal_x_m:
                agent.status = "ARRIVED"
                agent.finish_time_s = t_next
                agent.target_speed_mps = 0.0
                agent.speed_mps = 0.0
            elif t_next >= cfg.max_run_time_s - 1e-9:
                agent.status = "TIMEOUT"

            agent.trace.append({
                "time_s": round(t_next, 4),
                "method": agent.method,
                "robot_x_m": round(agent.x_m, 6),
                "robot_y_m": round(agent.lane_y_m, 6),
                "speed_mps": round(agent.speed_mps, 6),
                "target_speed_mps": round(target, 6),
                "planner_target_speed_mps": round(planner_target, 6),
                "applied_target_speed_mps": round(target, 6),
                "command_time_s": round(t_now, 4),
                "planner_backend": "ros2" if external else "local",
                "ros2_command_age_s": "" if command_age is None else round(command_age, 6),
                "observation_time_s": "" if not agent.history else round(agent.history[-1].t_s, 4),
                "prediction_horizon_s": cfg.prediction_horizon_s,
                "obstacle_x_m": round(obstacle_next[0], 6),
                "obstacle_y_m": round(obstacle_next[1], 6),
                "measured_obstacle_x_m": "" if agent.last_measured_xy is None else round(agent.last_measured_xy[0], 6),
                "measured_obstacle_y_m": "" if agent.last_measured_xy is None else round(agent.last_measured_xy[1], 6),
                "estimated_obstacle_vx_mps": round(agent.estimated_velocity_xy[0], 6),
                "estimated_obstacle_vy_mps": round(agent.estimated_velocity_xy[1], 6),
                "predicted_obstacle_x_at_horizon_m": "" if agent.predicted_xy is None else round(agent.predicted_xy[0], 6),
                "predicted_obstacle_y_at_horizon_m": "" if agent.predicted_xy is None else round(agent.predicted_xy[1], 6),
                "clearance_m": round(clearance, 6),
                "protective_stop": int(agent.protective_stop),
                "protective_reason": agent.protective_reason,
                "status": agent.status,
            })

        self.sim_time_s = t_now + dt
        self.scene.update(self.agents, scenario, self.sim_time_s, cfg)
        if self.sim_time_s >= cfg.max_run_time_s:
            for agent in self.agents:
                if agent.status == "RUNNING":
                    agent.status = "TIMEOUT"
                    agent.target_speed_mps = 0.0
                    agent.speed_mps = 0.0
        self.finished = all(agent.status != "RUNNING" for agent in self.agents)

    def _protective_monitor(
        self,
        agent: Agent,
        obstacle_xy: tuple[float, float],
        obstacle_velocity_xy: tuple[float, float],
        dt: float,
    ) -> None:
        """Shared model safety layer using current truth and estimated motion."""
        cfg = self.cfg
        distance, trigger_distance, _ = protection_envelope(
            agent.x_m, agent.lane_y_m, agent.speed_mps,
            obstacle_xy, obstacle_velocity_xy, cfg,
        )
        preemptive = False
        if not agent.protective_stop and agent.x_m < obstacle_xy[0]:
            threshold = cfg.minimum_clearance_m + cfg.field_extra_margin_m
            delay_steps = max(1, round(cfg.navigation_dt_s / cfg.physics_dt_s))
            delayed_brake_gap = projected_min_clearance(
                agent, obstacle_xy, obstacle_velocity_xy, cfg,
                command_steps=delay_steps,
            )
            # Keep a safe stopping location available even if the navigation
            # planner currently intends to drive through without slowing.
            preemptive = delayed_brake_gap < threshold
        if not agent.protective_stop and (preemptive or distance <= trigger_distance):
            agent.protective_stop = True
            agent.protective_stop_count += 1
            agent.clear_timer_s = 0.0
            agent.protective_reason = "preemptive_yield" if preemptive else "radial_guard"
            if preemptive:
                agent.preemptive_yield_count += 1
        if agent.protective_stop:
            relative_y = obstacle_xy[1] - agent.lane_y_m
            passed_and_clear = (
                relative_y * obstacle_velocity_xy[1] > 0.0
                and abs(relative_y) > cfg.protective_center_distance_m
            )
            if passed_and_clear and distance > cfg.protective_center_distance_m and agent.speed_mps <= 0.01:
                agent.clear_timer_s += dt
                if agent.clear_timer_s >= cfg.protective_release_s:
                    agent.protective_stop = False
                    agent.clear_timer_s = 0.0
                    agent.protective_reason = ""
            else:
                agent.clear_timer_s = 0.0


class HUD:
    def __init__(self, controller: LiveController):
        import omni.ui as ui

        self.controller = controller
        self.window = ui.Window("MiR250 | Live paired speed-planning study", width=810, height=305)
        with self.window.frame:
            with ui.VStack(spacing=5):
                self.subtitle = ui.Label(
                    "Simplified kinematic research model | schematic geometry, not an official MiR250 digital twin"
                )
                self.legend = ui.Label(
                    "Blue robot / amber obstacle = Reference | Green robot / cyan obstacle = Predictive | yellow nose points +X"
                )
                self.title = ui.Label("Isaac Sim | two matched lane-relative obstacle copies")
                self.lines = [ui.Label("") for _ in range(3)]
                self.result = ui.Label("Waiting for simulation")
                self.result_detail = ui.Label("")

    def refresh(self) -> None:
        agents = {a.method: a for a in self.controller.agents}
        ref, pred = agents["reference"], agents["predictive"]
        scenario = self.controller.scenario
        self.title.text = (
            f"Round {self.controller.round_index}/{self.controller.round_count} | "
            f"{scenario.scenario_id} | t={self.controller.sim_time_s:5.2f} s"
        )
        scenario_text = (
            f"Matched: obstacle={scenario.obstacle_speed_mps:.2f} m/s | "
            f"crossing={scenario.obstacle_crossing_time_s:.2f} s | "
            f"direction={scenario.obstacle_direction:+d} | noise σ={scenario.noise_sigma_m:.3f} m"
        )

        def agent_text(label: str, agent: Agent) -> str:
            base = (
                f"{label}  v={agent.speed_mps:.2f} m/s | x={agent.x_m:.2f} m | "
                f"{agent.status} | protect={int(agent.protective_stop)}"
            )
            if not self.controller.finished:
                return base
            arrival = "—" if agent.finish_time_s is None else f"{agent.finish_time_s:.2f} s"
            gap = "—" if not math.isfinite(agent.min_clearance_m) else f"{agent.min_clearance_m:.3f} m"
            safe = int(agent.status == "ARRIVED" and not agent.safety_violation and not agent.collision)
            return f"{label} | {agent.status} | time={arrival} | min gap={gap} | collision={int(agent.collision)} | safe={safe}"

        self.lines[0].text = agent_text("REFERENCE (blue / orange)", ref)
        self.lines[1].text = agent_text("PREDICTIVE (green / cyan)", pred)
        self.lines[2].text = scenario_text
        if not self.controller.finished:
            self.result.text = f"RUNNING | {scenario.scenario_id} | final metrics pending"
            self.result_detail.text = ""
            return

        safe_pair = all(
            agent.status == "ARRIVED" and not agent.safety_violation and not agent.collision
            for agent in (ref, pred)
        )
        if safe_pair:
            delta = pred.finish_time_s - ref.finish_time_s
            comparison = f"Paired comparison eligible | Predictive − Reference = {delta:+.2f} s"
        else:
            comparison = "Paired time comparison excluded: both methods did not safely arrive"
        saved = "saved" if self.controller.results_saved else "saving"
        ref_time = "—" if ref.finish_time_s is None else f"{ref.finish_time_s:.2f} s"
        ref_gap = "—" if not math.isfinite(ref.min_clearance_m) else f"{ref.min_clearance_m:.3f} m"
        pred_time = "—" if pred.finish_time_s is None else f"{pred.finish_time_s:.2f} s"
        pred_gap = "—" if not math.isfinite(pred.min_clearance_m) else f"{pred.min_clearance_m:.3f} m"
        self.result.text = f"ROUND COMPLETE | Reference: {ref.status}, time={ref_time}, min gap={ref_gap}, collision={int(ref.collision)}"
        self.result_detail.text = (
            f"Predictive: {pred.status}, time={pred_time}, min gap={pred_gap}, collision={int(pred.collision)} | "
            f"{comparison} | records {saved}"
        )


def rows_for_metrics(controller: LiveController) -> list[dict[str, Any]]:
    cfg, scenario = controller.cfg, controller.scenario
    by_method = {agent.method: agent for agent in controller.agents}
    ref, pred = by_method["reference"], by_method["predictive"]
    safe_pair = all(
        agent.status == "ARRIVED" and not agent.safety_violation and not agent.collision
        for agent in (ref, pred)
    )
    if safe_pair:
        paired_time_delta: float | str = round(pred.finish_time_s - ref.finish_time_s, 4)
        exclusion_reason = ""
    else:
        paired_time_delta = ""
        excluded = []
        for agent in (ref, pred):
            if agent.status != "ARRIVED":
                excluded.append(f"{agent.method}:{agent.status.lower()}")
            elif agent.collision:
                excluded.append(f"{agent.method}:collision")
            elif agent.safety_violation:
                excluded.append(f"{agent.method}:clearance_violation")
        exclusion_reason = ";".join(excluded) or "pair_not_safely_completed"

    rows: list[dict[str, Any]] = []
    for agent in controller.agents:
        if agent.collision:
            verdict = "COLLISION"
        elif agent.safety_violation:
            verdict = "CLEARANCE_VIOLATION"
        elif agent.status == "ARRIVED":
            verdict = "SAFE_ARRIVAL"
        else:
            verdict = agent.status
        rows.append({
            "round_index": controller.round_index,
            "round_count": controller.round_count,
            "scenario_id": scenario.scenario_id,
            "method": agent.method,
            "run_verdict": verdict,
            "status": agent.status,
            "completed": int(agent.status == "ARRIVED"),
            "collision": int(agent.collision),
            "timeout": int(agent.status == "TIMEOUT"),
            "safe_arrival": int(agent.status == "ARRIVED" and not agent.safety_violation and not agent.collision),
            "safety_violation": int(agent.safety_violation),
            "travel_time_s": "" if agent.finish_time_s is None else round(agent.finish_time_s, 4),
            "waiting_time_s": round(agent.wait_time_s, 4),
            "minimum_clearance_m": "" if not math.isfinite(agent.min_clearance_m) else round(agent.min_clearance_m, 4),
            "clearance_margin_to_threshold_m": "" if not math.isfinite(agent.min_clearance_m) else round(agent.min_clearance_m - cfg.minimum_clearance_m, 4),
            "protective_stop_count": agent.protective_stop_count,
            "preemptive_yield_count": agent.preemptive_yield_count,
            "paired_time_comparison_eligible": int(safe_pair),
            "predictive_minus_reference_travel_time_s": paired_time_delta,
            "paired_exclusion_reason": exclusion_reason,
            "obstacle_speed_mps": scenario.obstacle_speed_mps,
            "obstacle_crossing_time_s": scenario.obstacle_crossing_time_s,
            "obstacle_direction": scenario.obstacle_direction,
            "noise_sigma_m": scenario.noise_sigma_m,
            "seed": scenario.seed,
            "robot_radius_approx_m": round(cfg.robot_radius_m, 5),
            "script_version": SCRIPT_VERSION,
            "script_sha256": controller.runtime_info.get("script_sha256_at_start", ""),
            "isaac_sim_version": controller.runtime_info.get("isaac_sim_version", "unknown"),
            "run_directory": "" if controller.output_dir is None else str(controller.output_dir),
        })
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_results(controller: LiveController, scene: Scene, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = rows_for_metrics(controller)
    write_csv(output_dir / "paired_metrics.csv", metrics)
    for agent in controller.agents:
        write_csv(output_dir / f"{agent.method}_trace.csv", agent.trace)
    summary: dict[str, Any] = {
        "script_version": SCRIPT_VERSION,
        "script_sha256": controller.runtime_info.get("script_sha256_at_start", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        "round": {"index": controller.round_index, "count": controller.round_count},
        "runtime": controller.runtime_info,
        "execution_backend": "Isaac Sim physics callback; kinematic mathematical model",
        "scenario": asdict(controller.scenario),
        "config": {k: v for k, v in asdict(controller.cfg).items()},
        "pairing_check": validate_paired_scenario(controller.scenario, controller.cfg),
        "simulation_time_s": round(controller.sim_time_s, 4),
        "results": metrics,
        "comparison": {},
        "model_limitations": [
            "MiR250 is represented by simplified geometry using stated body dimensions; no official USD or CAD model is used.",
            "Robot and obstacle are kinematic visual actors; no wheel, contact, motor, or sensor physics is validated.",
            "Protective stopping is a shared constant-velocity mathematical approximation, not a MiR-certified safety field.",
            "The safety supervisor assumes constant obstacle velocity for 8 s and cannot guarantee safety after unmodelled sudden turns or stops.",
            "A single paired scenario is a demo, not statistical evidence of general performance.",
        ],
    }
    by_name = {row["method"]: row for row in metrics}
    r, p = by_name["reference"], by_name["predictive"]
    if r["safe_arrival"] and p["safe_arrival"]:
        summary["comparison"] = {
            "predictive_minus_reference_travel_time_s": round(float(p["travel_time_s"]) - float(r["travel_time_s"]), 4),
            "time_saving_percent": round(100 * (float(r["travel_time_s"]) - float(p["travel_time_s"])) / float(r["travel_time_s"]), 4),
            "eligible": True,
            "interpretation": "negative delta means predictive arrived sooner; positive means slower",
        }
    else:
        summary["comparison"] = {
            "predictive_minus_reference_travel_time_s": None,
            "time_saving_percent": None,
            "eligible": False,
            "exclusion_reason": next((row["paired_exclusion_reason"] for row in metrics if row["paired_exclusion_reason"]), "pair_not_safely_completed"),
            "interpretation": "time improvement is reported only when both methods safely arrive",
        }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    scene.stage.GetRootLayer().Export(str(output_dir / "mir250_intersection_scene.usd"))


def build_batch_scenarios(profile: str, replicates: int, noise_sigma_m: float) -> list[Scenario]:
    """Predeclare a paired scenario grid; no result-dependent case selection."""
    if profile == "quick":
        speeds = (0.4, 0.6)
        crossing_times = (4.5, 5.5, 6.5)
        directions = (-1, 1)
        noise_levels = (noise_sigma_m,)
    else:
        speeds = (0.3, 0.6, 0.9)
        crossing_times = (4.0, 5.5, 7.0, 8.5)
        directions = (-1, 1)
        noise_levels = tuple(sorted(set((0.0, max(0.01, noise_sigma_m)))))
    scenarios: list[Scenario] = []
    index = 0
    for speed in speeds:
        for crossing_time in crossing_times:
            for direction in directions:
                for noise in noise_levels:
                    for replicate in range(replicates):
                        index += 1
                        scenarios.append(Scenario(
                            scenario_id=f"{profile.upper()}_{index:03d}",
                            obstacle_speed_mps=speed,
                            obstacle_crossing_time_s=crossing_time,
                            obstacle_direction=direction,
                            noise_sigma_m=noise,
                            seed=20261020 + replicate,
                        ))
    return scenarios


def run_live_case(
    app: Any, timeline: Any, simulation_manager: Any, simulation_event: Any,
    scene: Scene, hud: HUD, scenario: Scenario, cfg: Config, output_dir: Path,
    *, round_index: int, round_count: int, runtime_info: dict[str, Any],
    ros2_io: Any = None,
) -> list[dict[str, Any]]:
    controller = LiveController(
        scene, scenario, cfg, round_index=round_index, round_count=round_count,
        output_dir=output_dir, runtime_info=runtime_info,
    )
    controller.ros2_io = ros2_io
    hud.controller = controller
    scene.update(controller.agents, scenario, 0.0, cfg)
    callback_id = simulation_manager.register_callback(
        controller.physics_pre_step, event=simulation_event.PHYSICS_PRE_STEP
    )
    try:
        timeline.stop()
        timeline.set_current_time(0.0)
        timeline.set_end_time(cfg.max_run_time_s + 1.0)
        timeline.set_looping(False)
        app.update()
        timeline.play()
        while app.is_running() and not controller.finished:
            app.update()
            hud.refresh()
        if not controller.finished:
            for agent in controller.agents:
                if agent.status == "RUNNING":
                    agent.status = "ABORTED"
            controller.finished = True
        timeline.pause()
    finally:
        simulation_manager.deregister_callback(callback_id)
    save_results(controller, scene, output_dir)
    controller.results_saved = True
    hud.refresh()
    return rows_for_metrics(controller)


def detect_runtime_info() -> dict[str, Any]:
    """Read version details from whichever Isaac/Kit metadata APIs are exposed."""
    isaac_version: str | None = None
    isaac_version_source: str | None = None
    kit_runtime_version: str | None = None
    kit_build_version: str | None = None

    try:
        import isaacsim

        value = getattr(isaacsim, "__version__", None)
        if value:
            isaac_version = str(value)
            isaac_version_source = "isaacsim.__version__"
    except Exception:
        pass

    if not isaac_version:
        for distribution_name in ("isaacsim", "isaacsim-app"):
            try:
                isaac_version = metadata.version(distribution_name)
                isaac_version_source = f"importlib.metadata:{distribution_name}"
                break
            except metadata.PackageNotFoundError:
                continue
            except Exception:
                continue

    try:
        import omni.kit.app

        kit_app = omni.kit.app.get_app()
        app_version_method = getattr(kit_app, "get_app_version", None)
        if callable(app_version_method):
            try:
                value = app_version_method()
                if value and not isaac_version:
                    isaac_version = str(value)
                    isaac_version_source = "omni.kit.app.get_app_version"
            except Exception:
                pass
        runtime_version_method = getattr(kit_app, "get_version", None)
        if callable(runtime_version_method):
            try:
                value = runtime_version_method()
                if value:
                    kit_runtime_version = str(value)
            except Exception:
                pass
        build_method = getattr(kit_app, "get_build_version", None)
        if callable(build_method):
            try:
                value = build_method()
                if value:
                    kit_build_version = str(value)
            except Exception:
                pass
    except Exception:
        pass

    try:
        import carb

        settings = carb.settings.get_settings()
        value = settings.get("/app/version")
        if value:
            if not isaac_version:
                isaac_version = str(value)
                isaac_version_source = "carb.settings:/app/version"
    except Exception:
        pass

    return {
        "isaac_sim_version": isaac_version or "unknown",
        "isaac_sim_version_source": isaac_version_source,
        "kit_runtime_version": kit_runtime_version,
        "kit_build_version": kit_build_version,
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
    }


def paired_exclusion_reason(
    ref: dict[str, Any] | None, pred: dict[str, Any] | None,
) -> str:
    reasons: list[str] = []
    for method, row in (("reference", ref), ("predictive", pred)):
        if row is None:
            reasons.append(f"{method}:missing_record")
        elif row["status"] != "ARRIVED":
            reasons.append(f"{method}:{row['status'].lower()}")
        elif row["collision"]:
            reasons.append(f"{method}:collision")
        elif row["safety_violation"]:
            reasons.append(f"{method}:clearance_violation")
    return ";".join(reasons)


def summarize_batch(scenarios: list[Scenario], rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_case: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(row["scenario_id"], []).append(row)
    safe_pair_deltas: list[float] = []
    paired_cases: list[dict[str, Any]] = []
    for scenario in scenarios:
        pair = by_case.get(scenario.scenario_id, [])
        lookup = {row["method"]: row for row in pair}
        ref, pred = lookup.get("reference"), lookup.get("predictive")
        delta = None
        if ref and pred and ref["safe_arrival"] and pred["safe_arrival"]:
            delta = round(float(pred["travel_time_s"]) - float(ref["travel_time_s"]), 4)
            safe_pair_deltas.append(delta)
        paired_cases.append({
            "scenario_id": scenario.scenario_id,
            "reference_status": None if not ref else ref["status"],
            "predictive_status": None if not pred else pred["status"],
            "reference_time_s": None if not ref or not ref["safe_arrival"] else ref["travel_time_s"],
            "predictive_time_s": None if not pred or not pred["safe_arrival"] else pred["travel_time_s"],
            "reference_minimum_clearance_m": None if not ref else ref["minimum_clearance_m"],
            "predictive_minimum_clearance_m": None if not pred else pred["minimum_clearance_m"],
            "reference_collision": None if not ref else bool(ref["collision"]),
            "predictive_collision": None if not pred else bool(pred["collision"]),
            "reference_safety_violation": None if not ref else bool(ref["safety_violation"]),
            "predictive_safety_violation": None if not pred else bool(pred["safety_violation"]),
            "time_comparison_eligible": bool(ref and pred and ref["safe_arrival"] and pred["safe_arrival"]),
            "predictive_minus_reference_time_s": delta,
            "exclusion_reason": paired_exclusion_reason(ref, pred),
        })
    per_method: dict[str, Any] = {}
    for method in ("reference", "predictive"):
        selected = [row for row in rows if row["method"] == method]
        safe = [row for row in selected if row["safe_arrival"]]
        per_method[method] = {
            "runs": len(selected),
            "safe_arrivals": len(safe),
            "collisions": sum(row["collision"] for row in selected),
            "clearance_violations": sum(row["safety_violation"] for row in selected),
            "timeouts": sum(row["timeout"] for row in selected),
            "mean_safe_travel_time_s": round(statistics.mean(float(row["travel_time_s"]) for row in safe), 4) if safe else None,
            "mean_safe_wait_time_s": round(statistics.mean(float(row["waiting_time_s"]) for row in safe), 4) if safe else None,
        }
    return {
        "evidence_type": "Isaac Sim callback runs using a simplified kinematic model",
        "scenario_count": len(scenarios),
        "run_count": len(rows),
        "safe_paired_comparisons": len(safe_pair_deltas),
        "predictive_faster_pairs": sum(delta < -1e-9 for delta in safe_pair_deltas),
        "ties": sum(abs(delta) <= 1e-9 for delta in safe_pair_deltas),
        "predictive_slower_pairs": sum(delta > 1e-9 for delta in safe_pair_deltas),
        "unsafe_or_incomplete_pairs": len(scenarios) - len(safe_pair_deltas),
        "methods": per_method,
        "paired_cases": paired_cases,
        "all_runs": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner-backend", choices=("local", "ros2"), default="local")
    parser.add_argument("--mode", choices=("demo", "batch"), default="demo")
    parser.add_argument("--batch-profile", choices=("quick", "full"), default="quick")
    parser.add_argument("--replicates", type=int, default=1, help="number of matched noise seeds per setting")
    parser.add_argument("--noise-sigma", type=float, default=0.0, help="measurement noise standard deviation in metres; full profile also includes 0 and at least 0.01 m")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results_v3")
    parser.add_argument("--planner-constraints", choices=("guard-aware", "distance-only"), default="guard-aware")
    parser.add_argument("--crossing-time", type=float, default=5.5, help="simulation time at which the obstacle crosses y=0, seconds")
    parser.add_argument("--obstacle-speed", type=float, default=0.60, help="obstacle speed in m/s")
    parser.add_argument("--seed", type=int, default=20261020)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.noise_sigma < 0.0 or args.obstacle_speed <= 0.0 or args.crossing_time < 0.0 or args.replicates < 1:
        raise SystemExit("noise must be >= 0; obstacle speed must be > 0; crossing time >= 0; replicates >= 1")
    if args.planner_backend == "ros2" and (args.mode != "demo" or args.planner_constraints != "guard-aware"):
        raise SystemExit("ROS 2 backend supports demo mode with guard-aware constraints.")
    cfg = Config(planner_constraints=args.planner_constraints)
    scenario = Scenario(
        obstacle_speed_mps=args.obstacle_speed,
        obstacle_crossing_time_s=args.crossing_time,
        noise_sigma_m=args.noise_sigma,
        seed=args.seed,
    )
    if scenario == Scenario():
        scenario = Scenario(scenario_id="FULL_023")
    pairing_check = validate_paired_scenario(scenario, cfg)
    # Each launch receives a fresh directory; previous experimental records
    # are never overwritten when re-running or comparing planner versions.
    args.output_dir = args.output_dir / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    source_path = Path(__file__).resolve()
    source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    source_snapshot = args.output_dir / "executed_script.py"
    shutil.copy2(source_path, source_snapshot)
    if hashlib.sha256(source_snapshot.read_bytes()).hexdigest() != source_sha256:
        raise RuntimeError("The saved script snapshot does not match the source used to start this run")
    manifest = {
        "script_version": SCRIPT_VERSION,
        "script_path": str(source_path),
        "script_sha256_at_start": source_sha256,
        "script_snapshot": source_snapshot.name,
        "mode": args.mode,
        "planner_backend": args.planner_backend,
        "batch_profile": args.batch_profile if args.mode == "batch" else None,
        "output_root": str(args.output_dir),
        "started_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
    }
    (args.output_dir / "startup_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[MiR250] {SCRIPT_VERSION} | {source_path} | SHA256 {source_sha256}", flush=True)
    print(f"[MiR250] Result root: {args.output_dir}", flush=True)

    # Isaac Sim must start before importing its Omniverse/Isaac modules.
    from isaacsim import SimulationApp

    # Low-VRAM viewport profile: flat-color primitives use MinimalRendering;
    # the modest 900x506 view keeps labels and lane markings legible.
    app = SimulationApp({
        "headless": False,
        "renderer": "MinimalRendering",
        "minimal_shading_mode": 3,
        "width": 900,
        "height": 506,
        "window_width": 1100,
        "window_height": 720,
        "anti_aliasing": 0,
        "samples_per_pixel_per_frame": 1,
        "denoiser": False,
        "max_bounces": 1,
        "max_specular_transmission_bounces": 1,
        "max_volume_bounces": 1,
        "multi_gpu": False,
        "max_gpu_count": 1,
        "limit_cpu_threads": 8,
    })
    runtime_info = {
        **detect_runtime_info(),
        "script_version": SCRIPT_VERSION,
        "script_sha256_at_start": source_sha256,
    }
    manifest.update(runtime_info)
    manifest["runtime_detected_local"] = datetime.now().astimezone().isoformat(timespec="seconds")
    (args.output_dir / "startup_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[MiR250] Runtime: Isaac Sim {runtime_info['isaac_sim_version']} "
        f"(source={runtime_info['isaac_sim_version_source'] or 'not exposed'}); "
        f"Python {runtime_info['python_version']}",
        flush=True,
    )
    timeline = None
    ros2_io = None
    callback_id = None
    try:
        import omni.timeline
        from isaacsim.core.simulation_manager import PhysicsScene, SimulationEvent, SimulationManager

        if args.planner_backend == "ros2":
            from ros2_io import Ros2IO

            ros2_io = Ros2IO(cfg.speed_cap_mps)
        scene = Scene(app, args.output_dir, cfg)
        app.reset_render_settings()
        physics = PhysicsScene("/World/PhysicsScene")
        physics.set_dt(cfg.physics_dt_s)
        controller = LiveController(scene, scenario, cfg)
        hud = HUD(controller)
        timeline = omni.timeline.get_timeline_interface()
        scenario_list = [scenario] if args.mode == "demo" else build_batch_scenarios(args.batch_profile, args.replicates, args.noise_sigma)
        batch_rows: list[dict[str, Any]] = []
        print("Paired-condition check: PASS")
        print("Both algorithms use the same scenario and obstacle copies translated into matched lane-relative coordinates.")
        for index, case in enumerate(scenario_list, start=1):
            case_check = validate_paired_scenario(case, cfg)
            case_dir = args.output_dir / "scenarios" / case.scenario_id
            print(f"[{index}/{len(scenario_list)}] {case.scenario_id}: speed={case.obstacle_speed_mps:.2f} m/s, crossing={case.obstacle_crossing_time_s:.2f} s, direction={case.obstacle_direction}, noise={case.noise_sigma_m:.3f}, seed={case.seed}")
            case_rows = run_live_case(
                app, timeline, SimulationManager, SimulationEvent, scene, hud,
                case, cfg, case_dir, round_index=index,
                round_count=len(scenario_list), runtime_info=runtime_info, ros2_io=ros2_io,
            )
            batch_rows.extend(case_rows)
            if args.mode == "demo":
                print(json.dumps({"pairing_check": case_check, "results": case_rows}, ensure_ascii=False))
        if args.mode == "batch":
            write_csv(args.output_dir / "batch_metrics.csv", batch_rows)
            batch_summary = summarize_batch(scenario_list, batch_rows)
            batch_summary["script_version"] = SCRIPT_VERSION
            batch_summary["script_sha256_at_start"] = source_sha256
            batch_summary["profile"] = args.batch_profile
            batch_summary["replicates_per_setting"] = args.replicates
            batch_summary["common_config"] = asdict(cfg)
            batch_summary["runtime"] = runtime_info
            batch_summary["evidence_note"] = "Travel-time deltas include only pairs where both methods safely arrived. Unsafe or incomplete pairs remain in the raw per-run records and are excluded from time-improvement counts."
            batch_summary["scenario_grid"] = [asdict(case) for case in scenario_list]
            (args.output_dir / "batch_summary.json").write_text(json.dumps(batch_summary, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps({k: v for k, v in batch_summary.items() if k not in ("all_runs", "paired_cases")}, indent=2, ensure_ascii=False))
        print(f"Completed. Result root: {args.output_dir}")
        # Keep the scene open so the user can inspect the final run and files.
        while app.is_running():
            app.update()
    except Exception:
        # Print before app.close(), whose fast shutdown can hide exceptions.
        error = traceback.format_exc()
        print(error, flush=True)
        (args.output_dir / "error.txt").write_text(error, encoding="utf-8")
        raise
    finally:
        if timeline is not None:
            try:
                timeline.stop()
            except Exception:
                pass
        try:
            if ros2_io is not None:
                ros2_io.close()
        finally:
            app.close()


if __name__ == "__main__":
    main()
