"""PurePursuitExecutor against a reference implementation of the replay plant (`advance`, `AutowareLongitudinal`) on fixed inputs.

`pure_pursuit_golden.json` holds, per case, the pose `[x, y, cos, sin]`, speed and curvature of each of the first ticks of a drive that
the reference `advance` produced: an ego at (10, -5) heading 0.4 rad at 4 m/s (or standing, for the Autoware controller) following, every tick,
a plan of 30 steps of 0.1 s along a circle of curvature 0.03 + 0.005 k at tick k, accelerating at 0.5 m/s^2 from its speed, expressed in the ego frame.
The Autoware controller's case is this model's own drive, recorded when it began to add the planned acceleration.
"""

import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch

from e2e_devkit.geometry.transforms import pose_to_world
from e2e_devkit.sim.batched.executors import ExecutorSpec, PurePursuitExecutor
from e2e_devkit.sim.batched.longitudinal import (
    DELAY_COMPENSATION_S,
    LOOKAHEAD_S,
    NODE_VELOCITY_WINDOW,
    AutowareLongitudinal,
)
from tests.fixtures.closed_loop import step_executor

GOLDEN = json.loads((Path(__file__).parent / "pure_pursuit_golden.json").read_text())
DT = 0.1
VEHICLE = torch.tensor([[4.0, 5.0, 2.0, 2.8, 0.0]], dtype=torch.float64)


def _local_plan(speed: float, curvature: float) -> torch.Tensor:
    t = torch.arange(1, 31, dtype=torch.float64) * DT
    s = (speed * t + 0.25 * t * t).clamp(min=0.0)
    angle = curvature * s
    return torch.stack(
        (angle.sin() / curvature, (1 - angle.cos()) / curvature, angle.cos(), angle.sin()), -1
    )


def _drive(executor: PurePursuitExecutor, speed: float, steps: int, offset: float = 0.0):
    """The `[x, y, cos, sin, speed]` rows of `steps` ticks, from the reference case's start, given the vehicle's base_link offset."""
    heading = torch.tensor([math.cos(0.4), math.sin(0.4)], dtype=torch.float64)
    pose = torch.cat((torch.tensor([10.0, -5.0], dtype=torch.float64), heading))[None]
    # the previous pose: 0.5 m back with the heading 0.005 rad less, so the start curvature is 0.01
    before = torch.cat(
        (pose[0, :2] - 0.5 * heading, torch.tensor([math.cos(0.395), math.sin(0.395)]))
    )
    history = torch.stack((before, pose[0]))[None]
    out = []
    for k in range(steps):
        local = _local_plan(speed, 0.03 + 0.005 * k)
        world = pose_to_world(local[None], pose[:, None])
        pose, new_speed = step_executor(
            executor,
            pose,
            torch.tensor([speed], dtype=torch.float64),
            world,
            torch.zeros(1, dtype=torch.long),
            history,
            DT,
        )
        history = torch.cat((history[:, 1:], pose[:, None]), 1)
        speed = float(new_speed[0])
        out.append([*pose[0].tolist(), speed])
    return np.array(out)


@pytest.mark.parametrize(
    ("case", "speed", "params"),
    [
        ("first_step", 4.0, {"lookahead_s": 1.0}),
        (
            "lags",
            4.0,
            {"lookahead_s": 1.0, "steer_lag_s": 0.3, "steer_delay_s": 0.2, "accel_lag_s": 0.2},
        ),
        (
            "autoware_pure_pursuit",
            0.0,
            {
                "lookahead_s": None,
                "longitudinal": "autoware",
                "controller_speed_lag_s": 0.14,
                "accel_lag_s": 0.2,
            },
        ),
    ],
)
def test_the_plant_follows_the_reference_replay_on_fixed_inputs(case, speed, params) -> None:
    """Pose and speed of every tick match the golden file to 1e-8, its precision."""
    executor = PurePursuitExecutor(VEHICLE, **params)
    got = _drive(executor, speed, len(GOLDEN[case]))
    want = np.array(GOLDEN[case])[:, [0, 1, 2, 3, 4]]
    np.testing.assert_allclose(got, want, atol=1e-8)


@pytest.mark.parametrize("planned", [1.0, -1.0])
def test_the_autoware_controller_adds_half_the_planned_acceleration(planned: float) -> None:
    """Replanned from its own speed at a steady acceleration, the ego settles where the control law puts it.

    The speed the controller reads ahead is the plan's one look-ahead time, one delay compensation and
    half the node's averaging window later; it commands half that error and half the acceleration.
    At 20 m/s the speed hardly changes over the look-ahead distance, so distance and time agree.
    """
    ahead_s = LOOKAHEAD_S + DELAY_COMPENSATION_S + (NODE_VELOCITY_WINDOW - 2) / 2 * DT
    t = np.arange(1, 81) * DT
    ego = AutowareLongitudinal(speed=20.0, accel=0.0, dt=DT)
    speeds = [ego.speed]
    for _ in range(40):
        distance = ego.speed * t + 0.5 * planned * t * t
        ego.follow(np.stack((distance, np.zeros_like(distance)), -1), accel_lag_s=0.2)
        speeds.append(ego.speed)
    settled = (speeds[-1] - speeds[-11]) / (10 * DT)
    assert settled == pytest.approx(planned * (0.5 * ahead_s + 0.5), rel=0.05)


def test_the_autoware_controller_brakes_for_a_stop_inside_its_look_ahead_distance() -> None:
    """Braking at 1.5 m/s^2 from 3 m/s to a line 3 m ahead, the ego stops within 0.5 m of the line.

    The look-ahead point is past the line from the start and stands, with no acceleration: only the
    planned braking at the target stops the ego in time. Without it the ego runs over 2 m past.
    """
    speed, braking = 3.0, 1.5
    line = speed**2 / (2 * braking)
    t = np.arange(1, 81) * DT
    ego = AutowareLongitudinal(speed=speed, accel=-braking, dt=DT)
    driven = 0.0
    for _ in range(100):
        now = math.sqrt(2 * braking * max(line - driven, 0.0))  # the plan's speed at the ego
        braked = np.minimum(t, now / braking)
        distance = now * braked - 0.5 * braking * braked**2
        driven += ego.follow(np.stack((distance, np.zeros_like(distance)), -1), accel_lag_s=0.2)
    assert ego.speed == 0.0
    assert driven == pytest.approx(line, abs=0.5)


def _ahead(poses: torch.Tensor, offset: float) -> torch.Tensor:
    """The poses `(..., 4)` moved `offset` m along their own headings."""
    return torch.cat((poses[..., :2] + offset * poses[..., 2:4], poses[..., 2:4]), -1)


def test_a_vehicle_whose_base_link_is_ahead_of_its_rear_axle_pivots_about_the_axle() -> None:
    """With base_link 1 m ahead of the rear axle, the base_link poses it is given and returns are the rear-axle poses of a vehicle without offset moved 1 m along their headings."""
    shifted = VEHICLE.clone()
    shifted[:, 4] = 1.0
    pose = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    world = pose_to_world(torch.stack([_local_plan(4.0, 0.05)]), pose[:, None])
    history = torch.stack((pose[0] - torch.tensor([0.4, 0, 0, 0]), pose[0]))[None]
    speed, step = torch.tensor([4.0], dtype=torch.float64), torch.zeros(1, dtype=torch.long)
    first, first_speed = step_executor(
        PurePursuitExecutor(VEHICLE), pose, speed, world, step, history, DT
    )
    second, second_speed = step_executor(
        PurePursuitExecutor(shifted),
        _ahead(pose, 1.0),
        speed,
        _ahead(world, 1.0),
        step,
        _ahead(history, 1.0),
        DT,
    )
    np.testing.assert_allclose(_ahead(second, -1.0).numpy(), first.numpy(), atol=1e-9)
    assert float(second_speed[0]) == pytest.approx(float(first_speed[0]))


def _from_speed(accel: float, shift: float = 0.0) -> Callable[[float], torch.Tensor]:
    """Plans of 30 steps, in m ahead of the ego: from its speed at `accel` m/s^2, down to a stop, all poses `shift` m off."""

    def plan(speed: float) -> torch.Tensor:
        speeds = speed + accel * DT * torch.arange(1, 31, dtype=torch.float64)
        return shift + DT * speeds.clamp(min=0.0).cumsum(0)

    return plan


def _follow(
    executor: PurePursuitExecutor, speed: float, plan: Callable[[float], torch.Tensor], ticks: int
) -> list[tuple[float, float]]:
    """The `(x, speed)` of each tick of an ego at the origin that gets a new plan every tick, with its poses `plan(speed)` `(N,)` m ahead of it."""
    pose = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    now, history = torch.tensor([speed], dtype=torch.float64), pose.repeat(1, 2, 1)
    out = []
    for _ in range(ticks):
        ahead = plan(float(now[0]))
        world = torch.zeros(1, len(ahead), 4, dtype=torch.float64)
        world[..., 0], world[..., 2] = pose[0, 0] + ahead, 1.0
        step = torch.zeros(1, dtype=torch.long)
        pose, now = step_executor(executor, pose, now, world, step, history, DT)
        history = torch.cat((history[:, 1:], pose[:, None]), 1)
        out.append((float(pose[0, 0]), float(now[0])))
    return out


@pytest.mark.parametrize("longitudinal", ["first_step", "autoware"])
@pytest.mark.parametrize("offset", [0.03, -0.03])
def test_a_plan_that_stands_a_few_cm_off_the_ego_does_not_move_it(longitudinal, offset) -> None:
    """A planner's plan starts a few cm off the ego: when it stands still there, a stopped ego stays where it is."""
    executor = PurePursuitExecutor(VEHICLE, longitudinal=longitudinal)
    assert _follow(executor, 0.0, _from_speed(0.0, offset), 20) == [(0.0, 0.0)] * 20


def test_an_ego_past_a_plan_that_stands_still_does_not_drive_away_from_it() -> None:
    """Replanned every tick to the same place, 1 cm behind the ego, it stays; every step to that place would double the distance."""
    executor = PurePursuitExecutor(VEHICLE)
    pose = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    world = torch.tensor([-0.01, 0.0, 1.0, 0.0], dtype=torch.float64).expand(1, 30, 4)
    now, step = torch.zeros(1, dtype=torch.float64), torch.zeros(1, dtype=torch.long)
    for _ in range(10):
        pose, now = step_executor(
            executor, pose, now, world, step, pose[:, None].repeat(1, 2, 1), DT
        )
    assert (float(pose[0, 0]), float(now[0])) == (0.0, 0.0)


def test_an_ego_that_overshoots_a_braking_plan_stops_where_the_plan_does() -> None:
    """With an acceleration lag the ego runs past a plan that brakes to a fixed place; it stops there instead of driving on."""
    executor = PurePursuitExecutor(VEHICLE, accel_lag_s=0.26)
    way = DT * (5.0 - DT * torch.arange(1, 181, dtype=torch.float64)).clamp(min=0.0).cumsum(0)
    pose = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    now, step = torch.tensor([5.0], dtype=torch.float64), torch.zeros(1, dtype=torch.long)
    for tick in range(150):
        world = torch.zeros(1, 30, 4, dtype=torch.float64)
        world[..., 0], world[..., 2] = way[tick : tick + 30], 1.0
        pose, now = step_executor(
            executor, pose, now, world, step, pose[:, None].repeat(1, 2, 1), DT
        )
    assert (float(pose[0, 0]), float(now[0])) == (pytest.approx(float(way[-1]), abs=0.2), 0.0)


def test_a_stop_at_2_mps2_brakes_at_less_than_a_strong_brake() -> None:
    """The last step of a stop looks like an offset and is lost; over 0.5 s the ego still brakes at less than 2.5 m/s^2, the closed loop's strong brake."""
    driven = _follow(PurePursuitExecutor(VEHICLE), 5.1, _from_speed(-2.0), 40)
    speeds = torch.tensor([5.1] + [speed for _, speed in driven])
    assert speeds[-1] == 0.0
    assert ((speeds[:-5] - speeds[5:]) / (5 * DT)).max() < 2.45


def test_a_gentle_start_from_rest_covers_the_plans_first_step() -> None:
    """At 0.1 m/s^2 from rest every step of the plan is slow, and its first one is shorter than the next, so the ego covers it."""
    ((x, speed),) = _follow(PurePursuitExecutor(VEHICLE), 0.0, _from_speed(0.1), 1)
    assert (x, speed) == (pytest.approx(0.001), pytest.approx(0.01))


def test_a_plan_that_starts_behind_the_ego_still_gets_it_going() -> None:
    """Plans that leave a standstill at 1 m/s^2 from 3 cm behind the ego move it at their own pace; waiting for them, it would never start."""
    driven = _follow(PurePursuitExecutor(VEHICLE), 0.0, _from_speed(1.0, -0.03), 2)
    assert driven[0] == (pytest.approx(0.02), pytest.approx(0.2))
    assert driven[1][0] > driven[0][0]


def test_an_offset_that_fades_within_the_plan_moves_the_ego_by_the_mean_step_only() -> None:
    """A plan from 3 cm behind the ego to where it stands moves forward in its first steps; the ego covers its mean step, not these."""
    fading = -0.03 * torch.exp(-torch.arange(1, 31, dtype=torch.float64) / 3)
    ((x, _),) = _follow(PurePursuitExecutor(VEHICLE), 0.0, lambda _: fading, 1)
    assert x == pytest.approx(float(fading[10] - fading[0]) / 10)


@pytest.mark.parametrize("speed, covered", [(0.15, 0.015), (0.25, 0.055), (0.5, 0.08)])
def test_a_plan_faster_than_0_2_mps_is_followed_from_the_ego_to_its_first_pose(
    speed, covered
) -> None:
    """The first tick covers the plan's step and the 3 cm to the plan; behind a slower plan, the step alone."""
    ((x, now),) = _follow(PurePursuitExecutor(VEHICLE), speed, _from_speed(0.0, 0.03), 1)
    assert (x, now) == (pytest.approx(covered), pytest.approx(covered / DT))


def test_a_plan_of_one_pose_is_driven_to() -> None:
    """It has no following step, which must not read as a plan that stands still."""
    driven = _follow(
        PurePursuitExecutor(VEHICLE), 5.0, lambda speed: _from_speed(0.0)(speed)[:1], 3
    )
    assert driven == [(pytest.approx(0.5 * tick), pytest.approx(5.0)) for tick in (1, 2, 3)]


def test_a_plan_that_reverses_does_not_drive_the_ego_forwards() -> None:
    """The step to a plan behind a moving ego has a length, not a sign: the ego stays instead."""
    plan = -0.05 * torch.arange(1, 31, dtype=torch.float64)
    assert _follow(PurePursuitExecutor(VEHICLE), 0.0, lambda _: plan, 5) == [(0.0, 0.0)] * 5


@pytest.mark.parametrize("stop, x, speed", [(0.4, 0.4, 1.0), (0.2, 0.3, 0.0)])
def test_a_plan_followed_from_an_earlier_tick_keeps_its_own_steps(stop, x, speed) -> None:
    """From its fourth pose a plan that stops after 0.4 m still covers its 0.1 m step; one that backs up by 0.1 m leaves the ego standing."""
    world = torch.zeros(1, 30, 4, dtype=torch.float64)
    world[0, :3, 0], world[0, 3:, 0], world[..., 2] = torch.tensor([0.1, 0.2, 0.3]), stop, 1.0
    pose = torch.tensor([[0.3, 0.0, 1.0, 0.0]], dtype=torch.float64)
    now, step = torch.tensor([1.0], dtype=torch.float64), torch.tensor([3])
    pose, now = step_executor(
        PurePursuitExecutor(VEHICLE), pose, now, world, step, pose[:, None].repeat(1, 2, 1), DT
    )
    assert (float(pose[0, 0]), float(now[0])) == (pytest.approx(x), pytest.approx(speed))


def test_executor_spec_gives_vehicle_models_their_vehicles() -> None:
    """`ExecutorSpec` hands the batch's vehicles to the executors that have a vehicle model, and builds the others without."""
    assert ExecutorSpec("pure_pursuit")(VEHICLE).vehicle.tolist() == VEHICLE.tolist()
    assert ExecutorSpec("placed")(VEHICLE).half_window == 4


def test_executor_spec_history_covers_what_the_simulator_and_executor_read() -> None:
    """The simulator reads the previous pose; the placed executor reads `half_window` rows back."""
    assert ExecutorSpec("pure_pursuit").history_frames == 2
    assert ExecutorSpec("placed").history_frames == 4
    assert ExecutorSpec("placed", {"half_window": 7}).history_frames == 7
    with pytest.raises(ValueError, match="executor 'pure_pursuit': .*'lookahed'"):
        ExecutorSpec("pure_pursuit", {"lookahed": 1.0})
