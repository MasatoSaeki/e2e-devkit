"""The collision metrics of the PDM score: no-at-fault collision and time to collision.

Batched over the scored plans on the selected device; the other components live beside the
scorer, which combines them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import torch

from e2e_devkit.evaluation.evaluators.proposal_score.kernels.areas import ego_areas_torch
from e2e_devkit.evaluation.contacts.collisions import (
    TrackTensors,
    no_at_fault_collision_torch,
    ttc_projection_steps,
    ttc_torch,
)
from e2e_devkit.evaluation.evaluators.proposal_score.kernels.scene import MapTensors, items_by_map
from e2e_devkit.geometry.angles import yaw_to_cos_sin
from e2e_devkit.geometry.boxes import box_corners
from e2e_devkit.geometry.polygons import polygons_containing
from e2e_devkit.sim.proposals.enums import StateIndex


@dataclass
class VehicleTensors:
    half_length: float
    half_width: float
    center_offset: float


@dataclass
class WindowScene:
    """Everything one window contributes to the metric stage."""

    tracks: TrackTensors
    map_tensors: MapTensors


def _area_flags(
    simulated: torch.Tensor,  # [B, T, 11]
    corners: torch.Tensor,  # [B, T, 4, 2]
    maps: Sequence[MapTensors],
) -> tuple[torch.Tensor, torch.Tensor]:
    """(multiple lanes OR non-drivable, rear axle in an intersection), each [B, T], of each item on its own map.

    The items on one map are tested in one call.
    """
    fault_area = torch.empty(simulated.shape[:2], dtype=torch.bool, device=simulated.device)
    in_intersection = torch.empty_like(fault_area)
    for rows in items_by_map(maps):
        shared = maps[rows[0]]
        multiple_lanes, non_drivable = ego_areas_torch(
            corners[rows],
            shared.edge_starts,
            shared.edge_ends,
            shared.drivable_area_indices,
            shared.lane_indices,
            shared.lane_groups,
            shared.bboxes,
        )
        fault_area[rows] = multiple_lanes | non_drivable
        rear_axles = simulated[rows, :, :2]
        intersections = shared.intersection_indices
        point, _ = polygons_containing(
            rear_axles,
            shared.edge_starts[intersections],
            shared.edge_ends[intersections],
            bounds=shared.bboxes[intersections],
        )
        inside = torch.zeros(rear_axles.shape[:2], dtype=torch.bool, device=simulated.device)
        inside.view(-1)[point] = True
        in_intersection[rows] = inside
    return fault_area, in_intersection


def _reachable_tracks(
    simulated: torch.Tensor,  # [B, T, 11]
    corners: torch.Tensor,  # [B, T, 4, 2]
    tracks: TrackTensors,  # the tracks of all items, one item after the other
    counts: Sequence[int],  # tracks per item
) -> tuple[torch.Tensor, ...]:
    """Per item, the columns of ``tracks`` that its ego can touch.

    SAT intersection implies bbox overlap, so a track whose bbox misses the ego's reach bbox cannot
    influence any metric. The TTC projection displaces ego corners by less than 1.0 s at the
    fastest simulated speed, which is the margin.
    """
    items = torch.arange(len(counts)).repeat_interleave(torch.tensor(counts))
    items = items.to(simulated.device)
    margin = torch.hypot(
        simulated[..., StateIndex.VELOCITY_X], simulated[..., StateIndex.VELOCITY_Y]
    ).amax(dim=1, keepdim=True)
    reach = corners.flatten(1, 2)
    low, high = reach.amin(dim=1) - margin, reach.amax(dim=1) + margin
    keep = (tracks.bboxes[:, :2] <= high[items]) & (tracks.bboxes[:, 2:] >= low[items])
    kept = keep.all(dim=-1).nonzero().squeeze(-1)
    return kept.split(torch.bincount(items[kept], minlength=len(counts)).tolist())


def contact_metrics(
    simulated: torch.Tensor,  # [B, T+1, 11] one simulated ego plan per item
    scenes: Sequence[WindowScene],
    vehicles: Sequence[VehicleTensors],
    interval_s: float,
    area_known: Sequence[torch.Tensor | None],  # per item [T+1] map coverage, None: all known
) -> tuple[torch.Tensor, torch.Tensor]:  # no-at-fault collision [B], time to collision [B]
    """Score each item's plan in its own window.

    Time to collision is judged at each pose whose whole projection has observed rows, and is NaN
    without such a pose.

    The collision kernels run once per group of items with the same number of reachable tracks and
    the same kind of ``area_known``, so no item is padded: unknown map-dependent contacts cannot
    settle a track.
    """
    offset, half_length, half_width = simulated.new_tensor(
        [[v.center_offset, v.half_length, v.half_width] for v in vehicles]
    ).T[..., None]  # [B, 1] each
    poses = torch.cat(
        (simulated[..., :2], yaw_to_cos_sin(simulated[..., StateIndex.HEADING])), dim=-1
    )
    corners = box_corners(poses, offset, 2.0 * half_length, 2.0 * half_width)  # [B, T, 4, 2]
    fault_area, in_intersection = _area_flags(
        simulated, corners, [scene.map_tensors for scene in scenes]
    )

    windows = [scene.tracks for scene in scenes]
    tracks = TrackTensors(
        corners=torch.cat([w.corners for w in windows], dim=1),  # [T_obs, sum A, 4, 2]
        valid=torch.cat([w.valid for w in windows], dim=1),
        is_agent_instance=torch.cat([w.is_agent_instance for w in windows]),
        velocity=torch.cat([w.velocity for w in windows]),
        is_agent_type=torch.cat([w.is_agent_type for w in windows]),
        bboxes=torch.cat([w.bboxes for w in windows]),
    )
    reachable = _reachable_tracks(
        simulated, corners, tracks, [w.corners.shape[1] for w in windows]
    )
    groups: dict[tuple[int, bool], list[int]] = {}
    for index, (columns, known) in enumerate(zip(reachable, area_known, strict=True)):
        groups.setdefault((len(columns), known is None), []).append(index)
    nc = torch.empty(len(scenes), dtype=simulated.dtype, device=simulated.device)
    ttc = torch.full_like(nc, float("nan"))
    for rows in groups.values():
        columns = torch.stack([reachable[row] for row in rows])  # [G, A]
        members = TrackTensors(
            corners=tracks.corners[:, columns].transpose(0, 1),  # [G, T_obs, A, 4, 2]
            valid=tracks.valid[:, columns].transpose(0, 1),
            is_agent_instance=tracks.is_agent_instance[columns],
            velocity=tracks.velocity[columns],
            is_agent_type=tracks.is_agent_type[columns],
        )
        # One plan per window: [G, 1, T, ...].
        ego = corners[rows][:, None], simulated[rows][:, None], fault_area[rows][:, None]
        known = None
        if area_known[rows[0]] is not None:
            known = torch.stack([cast(torch.Tensor, area_known[row]) for row in rows])[:, None]
        nc[rows] = no_at_fault_collision_torch(*ego, members, area_known=known)[:, 0].to(
            simulated.dtype
        )
        judged = tracks.valid.shape[-2] - ttc_projection_steps(interval_s)[-1]
        if judged <= 0:
            continue
        ttc[rows] = ttc_torch(
            *(value[:, :, :judged] for value in (*ego, in_intersection[rows][:, None])),
            members,
            interval_s,
            area_known=None if known is None else known[:, :, :judged],
        )[:, 0].to(simulated.dtype)
    return nc, ttc
