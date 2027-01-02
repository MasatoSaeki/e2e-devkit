"""Time to contact with each road user, per tick of an execution, if the ego kept its speed.

Hayward's time to collision: the time until the ego would touch a road user if it kept
its present speed on its own path. The ego's path is where it actually drove, continued
straight along its last heading past its end, so an ego that braked to a stop behind a
vehicle still meets that vehicle. Road users move as they were observed, the way the
NavSim time-to-collision moves them. Only contacts that would be the ego's fault count,
by the rule ``contacts.contact.episode_contacts`` applies to contacts that happened
(PDM scoring's NC rule): a stopped road user or one met with the front bumper is the
ego's fault; one behind the ego, or beside it while the ego keeps to one lane on the
road, is not. A road user the ego has already touched keeps the fault of that first
contact, so one that ran into the ego's side is not blamed on it once it has moved ahead.
A road user centred behind the ego's rear bumper and heading its way
(``contact.from_behind``) and every tick where the ego stands still have no contact.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from e2e_devkit.evaluation.contacts.collisions import TrackTensors, first_contacts_torch
from e2e_devkit.evaluation.contacts.contact import (
    REAR_HEADING_DEG,
    SPEED_HALF_WINDOW_S,
    episode_contacts,
    from_behind,
)
from e2e_devkit.evaluation.contacts.lane_layout import LaneLayout
from e2e_devkit.evaluation.contacts.road_users import EgoTensors, RoadUsers
from e2e_devkit.geometry.angles import cos_sin_to_yaw, unwrap_yaws, yaw_to_cos_sin
from e2e_devkit.geometry.boxes import boxes_intersect
from e2e_devkit.geometry.polylines import arc_lengths, interpolate_at_arc
from e2e_devkit.geometry.transforms import to_local, to_world
from e2e_devkit.sim.kinematics import fitted_speeds
from e2e_devkit.sim.proposals.enums import StateIndex


def path_contact_seconds(
    scene: Any,
    ego: EgoTensors,
    road: RoadUsers,
    *,
    interval_s: float,
    horizon_steps: int,
    standstill_mps: float,
) -> torch.Tensor:
    """The time to contact `(T, A)` of the ego with each road user on every tick: when the ego's box, at its speed of that tick along its own path, first touches the road user's observed box within `horizon_steps` ticks of `interval_s` seconds; 0 when they touch on that tick, `inf` without a contact, where the contact would not be the ego's fault, or while the ego is not faster than `standstill_mps`.

    scene carries the map and global origins the fault rule reads lanes from; without one (`None`)
    a side contact counts as the ego's fault, as in ``episode_contacts``.
    """
    if horizon_steps < 0:
        raise ValueError(f"horizon_steps must not be negative, got {horizon_steps}")
    ticks, count = road.valid.shape
    device, dtype = ego.poses.device, ego.poses.dtype
    steps = torch.arange(horizon_steps + 1, device=device)
    # Where the ego would be: its speed of each tick held along the path it drove.
    arc = arc_lengths(ego.poses[:, :2])
    reach = arc[:, None] + ego.speeds[:, None] * (steps.to(dtype) * interval_s)
    knots = torch.cat((ego.poses[:, :2], unwrap_yaws(ego.poses[:, 2])[:, None]), dim=-1)
    along = interpolate_at_arc(arc[None], knots[None], reach[None])[0]  # (T, S, 3)
    past_end = (reach - arc[-1]).clamp_min(0.0)[..., None]
    end_heading = yaw_to_cos_sin(knots[-1, 2])
    ahead = along[..., :2] + past_end * end_heading
    heading = torch.where(past_end > 0, end_heading, yaw_to_cos_sin(along[..., 2]))
    box = to_local(ego.corners[0], ego.poses[0, :2], yaw_to_cos_sin(ego.poses[0, 2]))
    ego_corners = to_world(box, ahead[..., None, :], heading[..., None, :])  # (T, S, 4, 2)

    # The road users as observed on the tick each projected box stands for.
    when = torch.arange(ticks, device=device)[:, None] + steps  # (T, S)
    seen = when < ticks
    when = when.clamp(max=ticks - 1)
    behind = from_behind(ego, road, rear_heading_deg=REAR_HEADING_DEG)  # (T, A)
    possible = (
        road.valid[when]
        & seen[..., None]
        & ~behind[:, None, :]
        & (ego.speeds > standstill_mps)[:, None, None]
    )  # (T, S, A)
    # Only the pairs whose circumscribed circles meet can touch.
    ego_centre = ego_corners.mean(-2)
    ego_radius = torch.linalg.vector_norm(box - box.mean(-2), dim=-1).amax()
    road_centre = road.xy[when]
    road_radius = torch.linalg.vector_norm(
        road.corners - road.corners.mean(-2, keepdim=True), dim=-1
    ).amax(-1)[when]
    gap = torch.linalg.vector_norm(ego_centre[:, :, None] - road_centre, dim=-1)
    tick, step, column = torch.nonzero(possible & (gap <= ego_radius + road_radius), as_tuple=True)
    hit = torch.zeros((ticks, horizon_steps + 1, count), dtype=torch.bool, device=device)
    hit[tick, step, column] = boxes_intersect(
        ego_corners[tick, step], road.corners[when[tick, step], column]
    )
    layout = None if scene is None else LaneLayout(scene)
    # (T, S) the ego boxes that straddle lanes or leave the road, read only where they touch.
    area_fault = torch.zeros((ticks, horizon_steps + 1), dtype=torch.bool, device=device)
    touching = hit.any(dim=-1)
    if layout is None:
        area_fault[touching] = True
    elif bool(touching.any()):
        straddles, off_road = layout.flags(ego_corners[touching].cpu().numpy())
        area_fault[touching] = torch.from_numpy(straddles | off_road).to(device)
    states = ego.states[:, None].expand(-1, horizon_steps + 1, -1).clone()
    states[..., StateIndex.X : StateIndex.Y + 1] = ahead
    states[..., StateIndex.HEADING] = cos_sin_to_yaw(heading)
    speeds, _ = fitted_speeds(
        road.xy,
        road.valid,
        half_window_rows=round(SPEED_HALF_WINDOW_S / interval_s),
        interval_s=interval_s,
    )
    static = road.track_tensors()
    # One batch entry per tick, its time axis the steps ahead of that tick.
    projected = first_contacts_torch(
        ego_corners[:, None],
        states[:, None],
        area_fault[:, None],
        TrackTensors(
            corners=road.corners[when],
            valid=hit,
            is_agent_instance=static.is_agent_instance,
            velocity=static.velocity,
            is_agent_type=static.is_agent_type,
        ),
        track_speeds=speeds[when],
    )
    seconds = torch.where(
        projected.at_fault[:, 0], projected.tick[:, 0].to(dtype) * interval_s, math.inf
    )
    # A contact that has happened keeps the fault of its own first tick.
    happened = episode_contacts(
        scene, ego, road, interval_s=interval_s, speeds=speeds, layout=layout
    )
    started = happened.contact & (torch.arange(ticks, device=device)[:, None] >= happened.tick)
    seconds = torch.where(started & ~happened.at_fault, math.inf, seconds)
    moving = (ego.speeds > standstill_mps)[:, None]
    still = started & happened.at_fault & happened.touching & ~behind
    return torch.where(still & moving, 0.0, seconds)
