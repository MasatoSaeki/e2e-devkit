# Scoring kernels adapted for the devkit's native-map representation.
# Parent-lane grouping preserves lane identity across polygon partitions.

"""Torch port of ego-area classification, DAC and DDC.

Containment is exact, by ``geometry.polygons.polygons_containing`` (an even-odd ray cast of every
corner against the polygons whose bounding box holds it) instead of shapely's STRtree.  Interior
points agree with shapely's ``within``; points exactly on a boundary are the only divergence
surface, and those flips are what the CPU-judge harness measures.

The flags are those of ``PDMScorer._calculate_ego_area``, read from the (corner, polygon) pairs
instead of from a mask over every pair, so many plans on one map are one call.
"""

from __future__ import annotations

import torch

from e2e_devkit.geometry.polygons import polygons_containing


def ego_areas_torch(
    corners: torch.Tensor,  # [N, T, 4, 2] FL/RL/RR/FR
    edge_starts: torch.Tensor,  # [L, E, 2] all map polygons
    edge_ends: torch.Tensor,  # [L, E, 2]
    drivable_area_indices: torch.Tensor,  # [Ld] long (ROADBLOCK-group polygons)
    lane_indices: torch.Tensor,  # [Ll] long (exact LANE polygons)
    lane_groups: tuple[torch.Tensor, int] | None = None,  # [Ll] group indices, group count
    bounds: torch.Tensor | None = None,  # [L, 4] the polygons' (min_x, min_y, max_x, max_y)
) -> tuple[torch.Tensor, torch.Tensor]:
    """(multiple_lanes, non_drivable), each [N, T] bool."""

    n_steps = corners.shape[0] * corners.shape[1]
    corner, polygon = polygons_containing(
        corners.flatten(1, 2), edge_starts, edge_ends, bounds=bounds
    )

    groups, n_lanes = (
        (torch.arange(len(lane_indices), device=corners.device), len(lane_indices))
        if lane_groups is None
        else lane_groups
    )
    n_lanes = max(1, n_lanes)
    lane_of = torch.full((edge_starts.shape[0],), -1, dtype=torch.long, device=corners.device)
    lane_of[lane_indices] = groups
    lane = lane_of[polygon]
    # A corner counts once per lane, in however many pieces of the lane it lies.
    held = torch.unique((corner * n_lanes + lane)[lane >= 0])
    step_lane, held_corners = torch.unique(
        held // n_lanes // 4 * n_lanes + held % n_lanes, return_counts=True
    )
    step = step_lane // n_lanes
    in_one_lane = torch.zeros(n_steps, dtype=torch.bool, device=corners.device)
    in_one_lane[step[held_corners == 4]] = True
    in_multiple_lanes = (torch.bincount(step, minlength=n_steps) > 1) & ~in_one_lane

    drivable = torch.zeros(edge_starts.shape[0], dtype=torch.bool, device=corners.device)
    drivable[drivable_area_indices] = True
    covered = torch.zeros(n_steps * 4, dtype=torch.bool, device=corners.device)
    covered[corner[drivable[polygon]]] = True
    non_drivable = ~covered.reshape(-1, 4).all(dim=-1)

    return in_multiple_lanes.reshape(corners.shape[:2]), non_drivable.reshape(corners.shape[:2])
