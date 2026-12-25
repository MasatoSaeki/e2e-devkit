"""A scoring polygon partition is not a second physical lane."""

import numpy as np
import pytest
import shapely
import torch
from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d
from t4scene.data.map import MapData
from t4scene.data.objects import BoxObjects, Objects, ObjectSequence
from t4scene.data.route import RouteSequence

from e2e_devkit.evaluation.evaluators.proposal_score.kernels.areas import ego_areas_torch
from e2e_devkit.evaluation.evaluators.proposal_score.kernels.navsim import (
    _components,
    _prepare_scene,
)
from e2e_devkit.evaluation.evaluators.proposal_score.map_geometry import (
    map_layers,
    registration,
)
from e2e_devkit.evaluation.evaluators.proposal_score.scorer import T4NavSimScorer
from e2e_devkit.evaluation.evaluators.proposal_score.types import T4NavSimScorerConfig
from e2e_devkit.evaluation.evaluators.proposal_score.window_arrays import pack_rings_numpy
from e2e_devkit.maps.queries import exterior_rings
from e2e_devkit.sim.proposals.enums import StateIndex
from tests.fixtures.maps import scene_with_native_map
from tests.fixtures.pdms_oracle import _dense_poses, _simulate
from tests.fixtures.pdms_reference import ego_area_flags, ego_corners
from tests.fixtures.plans import plan_of


def lane_map(with_hole):
    identity = iter(range(1, 100))

    def line(xy):
        return LineString3d(next(identity), [Point3d(next(identity), x, y, 0) for x, y in xy])

    if with_hole:
        left = line([(-10, -10), (10, -10), (10, 10), (-10, 10), (-10, -10)])
        right = line([(-2, -2), (2, -2), (2, 2), (-2, 2), (-2, -2)])
    else:
        left, right = line([(-10, 9), (10, 9)]), line([(-10, 3), (10, 3)])
    lane = Lanelet(next(identity), left, right)
    lane.attributes["subtype"] = "road"
    lane.centerline = line([(-10, 6), (10, 6)])
    native = LaneletMap()
    native.add(lane)
    return MapData(native, scope="full", has_elevation=True, global_origin_3d=np.eye(4)), lane.id


@pytest.mark.parametrize("with_hole", [False, True])
def test_partitioned_lane_does_not_create_false_at_fault_side_collision(with_hole):
    from t4scene.data.route import RouteData, RouteSegment

    scene = scene_with_native_map()
    scene.map, identity = lane_map(with_hole)
    scene.global_origin_3d[:2, 3] = [-6.0, 6.0]
    scene.routes = RouteSequence(
        rows=[RouteData([RouteSegment([identity])], timestamp_ns=0)],
        indices=np.zeros(len(scene.timestamps_ns), dtype=np.int64),
    )
    actor = Objects(
        boxes=BoxObjects(
            positions=np.array([[0.5, 1.5, 0.0]]),
            dimensions=np.array([[2.0, 2.0, 1.5]]),
            headings=np.zeros(1),
            velocities=np.array([[1.0, 0.0]]),
            labels=np.array([2]),
        )
    )
    scene.annotations = ObjectSequence.from_frames([actor] * len(scene.timestamps_ns))
    scene.validate()
    layers = map_layers(scene.current_frame, registration(scene.current_frame))
    assert len(set(layers[4])) == 1
    assert len(layers[0]) == (8 if with_hole else 1)
    config = T4NavSimScorerConfig(device="cpu", version="v1")
    poses = np.column_stack(
        [np.arange(1, config.num_steps + 1) * 0.025, np.zeros((config.num_steps, 2))]
    )
    trajectory = plan_of(poses)
    cpu = T4NavSimScorer(config).score(trajectory, scene)
    assert cpu.values["no_at_fault_collisions"] == 1
    selected = ["no_at_fault_collisions"]
    prepared = _prepare_scene(scene, config, torch.device("cpu"), torch.float64, selected)
    states = torch.from_numpy(_simulate(_dense_poses(trajectory, config), scene, config))
    plan = torch.from_numpy(np.vstack([[0.0, 0.0, 0.0], poses]))
    gpu = _components(plan[None], states[None], [prepared], config, None, selected, None)
    assert gpu["no_at_fault_collisions"] == 1


def flags(rings, lane_ids, xy):
    states = np.zeros((1, StateIndex.size()))
    states[0, :2] = xy
    cpu = ego_area_flags(states, rings, [], 4.0, 2.0, lane_ids=lane_ids)
    packed = torch.from_numpy(pack_rings_numpy(rings))
    indices = torch.arange(len(rings))
    corners = torch.from_numpy(ego_corners(*xy, 0.0, 4.0, 2.0))[None, None]
    groups = None
    if lane_ids is not None:
        parents, inverse = torch.unique(torch.tensor(lane_ids), return_inverse=True)
        groups = (inverse, len(parents))
    gpu = ego_areas_torch(corners, packed[:, :-1], packed[:, 1:], indices, indices, groups)
    return cpu[0, :2].tolist(), [bool(gpu[0].item()), bool(gpu[1].item())]


@pytest.mark.parametrize("lane_ids,expected", [(None, True), ([11, 12], True), ([11, 11], False)])
def test_count_real_lanes_not_adjacent_pieces(lane_ids, expected):
    rings = [
        np.asarray(shapely.box(-10, -10, 0, 10).exterior.coords),
        np.asarray(shapely.box(0, -10, 10, 10).exterior.coords),
    ]
    assert flags(rings, lane_ids, (0.0, 0.0)) == ([expected, False], [expected, False])


@pytest.mark.parametrize("xy,in_hole", [((-5.0, 6.0), False), ((0.0, 0.0), True)])
def test_internal_partition_seams_are_not_lane_edges_and_holes_stay_excluded(xy, in_hole):
    polygon = shapely.Polygon(
        [(-10, -10), (10, -10), (10, 10), (-10, 10)], [[(-3, -3), (3, -3), (3, 3), (-3, 3)]]
    )
    rings = exterior_rings(polygon)
    # (-7, 7) is a footprint corner exactly on an internal diagonal partition seam.
    assert flags(rings, [-7] * len(rings), xy) == ([False, in_hole], [False, in_hole])


def test_a_corner_in_two_pieces_of_a_lane_counts_once():
    """Both pieces of the first lane hold the whole ego and a second lane its left half: the ego is in one lane."""
    pieces = [shapely.box(-10, -10, 10, 10)] * 2 + [shapely.box(-10, 0, 10, 10)]
    rings = torch.from_numpy(pack_rings_numpy([np.asarray(x.exterior.coords) for x in pieces]))
    corners = torch.from_numpy(ego_corners(0.0, 0.0, 0.0, 4.0, 2.0))[None, None]
    every, lanes = torch.arange(3), (torch.tensor([0, 0, 1]), 2)
    flags = ego_areas_torch(corners, rings[:, :-1], rings[:, 1:], every, every, lanes)
    assert [flag.item() for flag in flags] == [False, False]
