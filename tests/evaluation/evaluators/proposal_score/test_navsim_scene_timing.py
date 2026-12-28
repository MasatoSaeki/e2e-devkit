"""Public Scene scorers use the Source's grid, not a hidden 10 Hz protocol."""

import numpy as np
import pytest
import torch
from t4scene.data.ego import planar_pose_3d
from t4scene.data.objects import ObjectSequence
from t4scene.data.route import RouteSequence

from e2e_devkit.evaluation.evaluators.proposal_score.kernels.navsim import (
    _build_batch_context,
    _prepare_scene,
)
from e2e_devkit.evaluation.evaluators.proposal_score.scorer import T4NavSimScorer
from e2e_devkit.evaluation.evaluators.proposal_score.types import T4NavSimScorerConfig
from e2e_devkit.evaluation.evaluators.proposal_score.window_arrays import (
    associate_boxes,
    extract_track_arrays,
    track_tokens,
)
from e2e_devkit.vendor.nuplan.actor_state.tracked_objects_types import TrackedObjectType
from tests.fixtures.maps import scene_with_native_map
from tests.fixtures.objects import scene_boxes
from tests.fixtures.plans import plan_of, recorded_future


def plan(interval=0.1, count=2):
    return plan_of(np.zeros((count, 3)), interval)


@pytest.mark.parametrize("prediction_step,config_step", [(0.2, 0.1), (0.1, 0.2)])
def test_cpu_and_gpu_reject_mismatched_scene_sampling(prediction_step, config_step):
    scene = scene_with_native_map()
    config = T4NavSimScorerConfig(
        device="cpu",
        version="v1",
        interval_s=config_step,
        horizon_s=0.4,
        metric_names=["drivable_area_compliance"],
    )
    prediction = plan(prediction_step, 4)
    with pytest.raises(ValueError, match="interval.*Scene"):
        T4NavSimScorer(config).score(prediction, scene)
    # Validate the actual CUDA entry's host context without requiring a GPU.
    with pytest.raises(ValueError, match="interval.*Scene"):
        _build_batch_context(
            [prediction],
            [scene],
            config,
            previous_plans=None,
            previous_scenes=None,
            human_plans=None,
        )


@pytest.mark.parametrize("interval,last_projection", [(0.2, 4), (0.05, 18), (0.03, 30)])
def test_non_default_grid_only_needs_the_consumed_annotation_rows(interval, last_projection):
    scene = scene_with_native_map()
    # Include one extra unavailable/off-grid row after the last actual TTC query.
    count = scene.current_index + 2 + last_projection + 2
    scene.timestamps_ns = np.arange(count, dtype=np.int64) * round(interval * 1e9)
    scene.ego.poses_3d = planar_pose_3d(scene.ego.poses[:count])
    scene.ego.velocities_3d = scene.ego.velocities_3d[:count]
    scene.routes = RouteSequence(scene.routes.rows, np.zeros(count, dtype=np.int64))
    scene.traffic_lights = None
    scene.annotations = ObjectSequence.from_frames(
        [scene_boxes(np.empty((0, 9)), np.empty(0, dtype=int))] * count
    )
    scene.annotations.timestamps_ns = scene.timestamps_ns.copy()
    scene.annotations.timestamps_ns[-1] -= 1
    scene.annotations.available[-1] = False
    scene.validate()
    config = T4NavSimScorerConfig(
        device="cpu",
        version="v1",
        interval_s=interval,
        horizon_s=2 * interval,
        metric_names=["no_at_fault_collisions", "time_to_collision_within_bound"],
    )
    result = T4NavSimScorer(config).score(plan(interval), scene)
    assert result.values["no_at_fault_collisions"] == 1
    _prepare_scene(scene, config, torch.device("cpu"), torch.float64, config.metric_names)


@pytest.mark.parametrize(
    ("stream", "offset_ns"), [("ego", -1), ("annotations", 1_001), ("indicator", 1)]
)
def test_metrics_reject_asynchronous_ego_and_future_observations(stream, offset_ns):
    scene = scene_with_native_map()
    count = len(scene.timestamps_ns)
    scene.annotations = ObjectSequence.from_frames(
        [scene_boxes(np.empty((0, 9)), np.empty(0, dtype=int))] * count
    )
    metric = "lane_keeping" if stream == "indicator" else "no_at_fault_collisions"
    config = T4NavSimScorerConfig(
        device="cpu",
        version="v1",
        horizon_s=0.2,
        metric_names=[metric],
    )
    shifted = scene.timestamps_ns.copy()
    shifted[scene.current_index] += offset_ns
    if stream == "ego":
        scene.ego.odometry_timestamps_ns = shifted
    elif stream == "annotations":
        scene.annotations.timestamps_ns = shifted
    else:
        scene.ego.turn_indicators = np.ones(count, dtype=np.int64)
        scene.ego.turn_indicator_timestamps_ns = shifted
    message = "aligned to Scene rows" if stream == "ego" else "future observation"
    with pytest.raises(ValueError, match=message):
        T4NavSimScorer(config).score(plan(), scene)
    with pytest.raises(ValueError, match=message):
        _prepare_scene(scene, config, torch.device("cpu"), torch.float64, [metric])


def test_track_association_uses_the_supplied_scene_interval():
    first = np.array([[0.0, 0.0, 0.0, 2.0, 4.0, 1.0, 0.0, 75.0, 0.0]])
    second = first.copy()
    second[0, 0] = 37.5  # 75m/s for half a second
    labels = [np.array([0]), np.array([0])]
    assert associate_boxes([first, second], labels, interval_s=0.5) == [
        ["t4-agent-00000000"],
        ["t4-agent-00000000"],
    ]
    assert (
        extract_track_arrays([first, second], labels, interval_s=0.5, track_ids=None)[
            "track_valid"
        ].shape[-1]
        == 1
    )


def _box(x=0.0):
    return np.array([[x, 0.0, 0.0, 2.0, 4.0, 2.0, 0.0, 0.0, 0.0]])


def _kinds(*kinds):
    return [np.array([int(kind)]) for kind in kinds]


def test_a_box_of_another_class_opens_a_new_track_even_within_the_gate():
    """A car that vanishes and a pedestrian seen at its place one frame later are two actors:
    the only candidate pair is of different classes, so it must not continue the track."""
    kinds = _kinds(TrackedObjectType.VEHICLE, TrackedObjectType.PEDESTRIAN)
    assert associate_boxes([_box(), _box()], kinds, interval_s=0.5) == [
        ["t4-agent-00000000"],
        ["t4-agent-00000001"],
    ]


@pytest.mark.parametrize(
    ("first", "second", "continues"),
    [
        # The tracker relabels within a class: a walker is a pedestrian, then a bicycle.
        (TrackedObjectType.PEDESTRIAN, TrackedObjectType.BICYCLE, True),
        (TrackedObjectType.BICYCLE, TrackedObjectType.PEDESTRIAN, True),
        (TrackedObjectType.TRAFFIC_CONE, TrackedObjectType.GENERIC_OBJECT, True),
        (TrackedObjectType.VEHICLE, TrackedObjectType.BICYCLE, False),
        (TrackedObjectType.VEHICLE, TrackedObjectType.GENERIC_OBJECT, False),
        (TrackedObjectType.PEDESTRIAN, TrackedObjectType.GENERIC_OBJECT, False),
    ],
)
def test_boxes_without_a_track_id_are_associated_by_coarse_class(first, second, continues):
    tokens = associate_boxes([_box(), _box()], _kinds(first, second), interval_s=0.5)
    assert (tokens[0] == tokens[1]) is continues


def test_the_scenes_track_ids_are_the_tokens_across_a_class_flicker():
    """One tracker ID that flickers pedestrian, bicycle, vehicle stays one actor, even where
    it moves too far between frames for any association to link it."""
    boxes = [_box(0.0), _box(50.0), _box(100.0)]
    kinds = _kinds(
        TrackedObjectType.PEDESTRIAN, TrackedObjectType.BICYCLE, TrackedObjectType.VEHICLE
    )
    ids = [["actor"]] * 3
    tokens = track_tokens(boxes, kinds, ids, interval_s=0.1)
    assert tokens[0] == tokens[1] == tokens[2]
    assert extract_track_arrays(boxes, kinds, interval_s=0.1, track_ids=ids)[
        "track_valid"
    ].shape == (3, 1)
    # Without the IDs the same boxes are three tracks.
    assert (
        len({t for frame in track_tokens(boxes, kinds, None, interval_s=0.1) for t in frame}) == 3
    )


def test_scene_ids_and_associated_tokens_never_collide():
    """An ID that looks like an association token is still the Scene's, and a duplicated or
    empty ID is a box without one: it is associated, never merged into the ID's track."""
    two = np.concatenate([_box(0.0), _box(30.0)])
    kinds = [np.array([0, 0])] * 2
    ids = [["t4-agent-00000000", None]] * 2
    tokens = track_tokens([two, two], kinds, ids, interval_s=0.1)
    assert tokens[0][0] != tokens[0][1]
    assert tokens[0][0] == tokens[1][0] and tokens[0][1] == tokens[1][1]
    assert not tokens[0][0].startswith("t4-agent-")
    duplicated = track_tokens([two], kinds[:1], [["a", "a"]], interval_s=0.1)[0]
    assert duplicated[0] != duplicated[1]
    assert track_tokens([two], kinds[:1], [["", None]], interval_s=0.1)[0][0].startswith(
        "t4-agent-"
    )


def test_the_scorer_builds_its_tracks_from_the_scenes_track_ids():
    scene = scene_with_native_map()
    count = len(scene.timestamps_ns)
    flicker = [3, 4]  # bicycle, pedestrian
    scene.annotations = ObjectSequence.from_frames(
        [scene_boxes(_box(50.0 * i), [flicker[i % 2]], track_ids=["actor"]) for i in range(count)]
    )
    scene.annotations.timestamps_ns = scene.timestamps_ns.copy()
    config = T4NavSimScorerConfig(
        device="cpu", version="v1", horizon_s=0.2, metric_names=["no_at_fault_collisions"]
    )
    prepared = _prepare_scene(
        scene, config, torch.device("cpu"), torch.float64, config.metric_names
    )
    assert prepared.gpu_scene is not None
    assert prepared.gpu_scene.tracks.valid.shape[-1] == 1


def test_recorded_future_interpolates_component_times_on_configured_grid():
    scene = scene_with_native_map()
    scene.timestamps_ns *= 2
    scene.ego.odometry_timestamps_ns = scene.timestamps_ns.copy()
    scene.ego.odometry_timestamps_ns[scene.current_index + 1 :] += 100_000_000
    # The first future ego observation x=.5 occurs at .3s, so x(0.2)=1/3.
    recorded = recorded_future(scene, 2, 0.2, current_ego_local=True)
    assert recorded[0, 0] == pytest.approx(1 / 3)


@pytest.mark.parametrize("which", ["plan", "previous", "human"])
def test_a_plan_with_a_nonfinite_pose_is_refused(which):
    """NaN compares false with every threshold, so it would pass the metrics it reaches."""
    scene = scene_with_native_map()
    poses = np.zeros((40, 3))
    good = plan_of(poses)
    poses = poses.copy()
    poses[20, 0] = np.nan
    bad = plan_of(poses)
    config = T4NavSimScorerConfig(device="cpu", metric_names=["ego_progress", "extended_comfort"])
    with pytest.raises(ValueError, match="finite"):
        T4NavSimScorer(config).score_batch(
            [bad if which == "plan" else good],
            [scene],
            previous_plans=[bad if which == "previous" else good],
            previous_scenes=[scene],
            human_plans=[bad if which == "human" else good],
        )


def test_only_the_poses_of_the_horizon_must_be_finite():
    """The pose at 4.1 s is not scored, so a NaN there changes nothing; one at 4 s is refused."""
    scene = scene_with_native_map()
    config = T4NavSimScorerConfig(device="cpu", metric_names=["ego_progress"])
    scorer = T4NavSimScorer(config)
    poses = np.zeros((60, 3))
    expected = scorer.score(plan_of(poses), scene).metrics
    poses[40, 0] = np.nan
    assert scorer.score(plan_of(poses), scene).metrics == expected
    poses[39, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        scorer.score(plan_of(poses), scene)


def test_unconsumed_annotation_times_do_not_block_collision_scoring():
    scene = scene_with_native_map()
    empty = scene_boxes(np.empty((0, 9)), np.empty(0, dtype=int))
    scene.annotations = ObjectSequence.from_frames([empty] * len(scene.timestamps_ns))
    scene.annotations.timestamps_ns = scene.timestamps_ns.copy()
    scene.annotations.timestamps_ns[scene.current_index + 3 :] -= 1
    config = T4NavSimScorerConfig(
        device="cpu",
        version="v1",
        horizon_s=0.2,
        metric_names=["no_at_fault_collisions"],
    )
    assert T4NavSimScorer(config).score(plan(), scene).values["no_at_fault_collisions"] == 1
    _prepare_scene(scene, config, torch.device("cpu"), torch.float64, config.metric_names)


@pytest.mark.parametrize("interval", [0.2, 0.5])
def test_ttc_projects_physical_time_on_non_default_grid(interval):
    from e2e_devkit.evaluation.contacts.collisions import ttc_torch
    from e2e_devkit.evaluation.evaluators.proposal_score.kernels.scene import (
        track_tensors_from_arrays,
    )
    from tests.fixtures import pdms_reference as formulas
    from tests.fixtures.pdms_reference import ego_corners

    count = int(np.ceil(1.0 / interval))
    boxes = [np.empty((0, 9)) for _ in range(count)]
    labels = [np.empty(0, dtype=int) for _ in range(count)]
    # A stationary actor appears at the last available future time, directly ahead.
    boxes[-1] = np.array([[(count - 1) * interval * 5, 0, 0, 2, 4, 1, 0, 0, 0]])
    labels[-1] = np.array([0])
    states = np.zeros((1, formulas.STATE_SIZE))
    states[:, formulas.STATE_VEL_X] = 5
    assert formulas.time_to_collision(states, boxes, 4, 2, interval) == 0
    tracks = track_tensors_from_arrays(
        extract_track_arrays(boxes, labels, interval_s=interval, track_ids=None),
        torch.device("cpu"),
    )
    corners = torch.from_numpy(ego_corners(0, 0, 0, 4, 2))[None, None]
    empty = torch.zeros((1, 1), dtype=torch.bool)
    value = ttc_torch(corners, torch.from_numpy(states)[None], empty, empty, tracks, interval)
    assert value.item() == 0


@pytest.mark.parametrize("version, expected", [("v1", 0.0), ("v2", 1.0)])
def test_v2_ttc_projects_only_to_the_horizon(version, expected):
    """A parked car that only the projections of the last poses reach fails v1, as in NavSim v1.1, and passes v2."""
    scene = scene_with_native_map()
    # At 5 m/s the ego's front is at 23 m after the 4 s horizon, and v1's last projection at 27.5 m.
    parked = scene_boxes(np.array([[27.0, 0, 0, 2, 4, 1, 0, 0, 0]]), np.array([0]))
    scene.annotations = ObjectSequence.from_frames([parked] * len(scene.timestamps_ns))
    config = T4NavSimScorerConfig(
        device="cpu",
        version=version,
        metric_names=["no_at_fault_collisions", "time_to_collision_within_bound"],
        human_penalty_filter=False,
    )
    drive = plan_of(np.column_stack((np.arange(1, 41) * 0.5, np.zeros((40, 2)))))
    values = T4NavSimScorer(config).score(drive, scene).values
    assert values["no_at_fault_collisions"] == 1.0
    assert values["time_to_collision_within_bound"] == expected


def _v2_ttc(plan, scene, **config):
    """The time to collision of `plan` alone, without the human filter."""
    config = T4NavSimScorerConfig(
        device="cpu",
        version="v2",
        metric_names=["time_to_collision_within_bound"],
        human_penalty_filter=False,
        **config,
    )
    return T4NavSimScorer(config).score(plan, scene).values["time_to_collision_within_bound"]


def test_v2_ttc_judges_the_last_pose_whose_projection_ends_at_the_horizon():
    """The car is there on the last row of the horizon only, which the projection from pose 31 alone reads."""
    scene = scene_with_native_map()
    frames = [scene_boxes(np.zeros((0, 9)), np.zeros(0, dtype=int))] * len(scene.timestamps_ns)
    # At 5 m/s the ego's front is at 18.5 m at pose 31 and would pass the car's rear, at 21.8 m,
    # within 0.9 s. It brakes from there and stays behind it.
    frames[scene.current_index + 40] = scene_boxes(
        np.array([[23.8, 0, 0, 2, 4, 1, 0, 0, 0]]), np.array([0])
    )
    scene.annotations = ObjectSequence.from_frames(frames)
    t = np.arange(1, 41) * 0.1
    braking = np.clip(t - 3.1, 0, 5 / 3.5)
    x = 5 * np.minimum(t, 3.1) + 5 * braking - 3.5 / 2 * braking**2
    assert _v2_ttc(plan_of(np.column_stack((x, np.zeros((40, 2))))), scene) == 0.0


def test_v2_ttc_is_unavailable_over_a_horizon_shorter_than_its_projection():
    scene = scene_with_native_map()
    empty = scene_boxes(np.zeros((0, 9)), np.zeros(0, dtype=int))
    scene.annotations = ObjectSequence.from_frames([empty] * len(scene.timestamps_ns))
    drive = plan_of(np.column_stack((np.arange(1, 9) * 0.5, np.zeros((8, 2)))))
    assert np.isnan(_v2_ttc(drive, scene, horizon_s=0.8))


def test_t4_plan_scorer_keeps_its_grid_and_rejects_other_prediction_sampling():
    from e2e_devkit.evaluation.evaluators.proposal_score.evaluator import ProposalScoreEvaluator

    scene = scene_with_native_map()
    scorer = ProposalScoreEvaluator(
        T4NavSimScorerConfig(version="v1", metric_names=["drivable_area_compliance"], device="cpu")
    )
    assert scorer.config.interval_s == 0.1
    assert scorer.config.horizon_s == 4.0
    with pytest.raises(ValueError, match="interval.*Scene"):
        scorer.scorer.score(plan(0.2, 20), scene)


@pytest.mark.parametrize(
    "offset_m, expected",
    [
        (0.0, {"ego_progress": 1.0}),
        (0.6, {"lane_keeping": 1.0}),
        (8.0, {"driving_direction_compliance": 0.5}),
        (8.0, {"traffic_light_compliance": 0.0}),
    ],
)
def test_route_metrics_judge_the_simulated_drive(offset_m, expected):
    """A plan beside the recorded path: the vehicle starts on the path and only approaches the plan."""
    scene = scene_with_native_map()
    poses = np.array(recorded_future(scene, 40, 0.1, current_ego_local=True), dtype=np.float64)
    poses[:, 1] += offset_m
    config = T4NavSimScorerConfig(
        device="cpu", metric_names=list(expected), human_penalty_filter=False
    )
    assert T4NavSimScorer(config).score(plan_of(poses), scene).values == pytest.approx(expected)


def test_ego_progress_of_a_drive_along_itself_is_full_where_no_vehicle_can_follow_it():
    """Both drives are simulated, so a recorded path with a jump ahead still gives 1.0 against itself."""
    scene = scene_with_native_map()
    poses = np.array(recorded_future(scene, 40, 0.1, current_ego_local=True), dtype=np.float64)
    poses[20:, 0] += 15.0
    config = T4NavSimScorerConfig(
        device="cpu", metric_names=["ego_progress"], human_penalty_filter=False
    )
    plan = plan_of(poses)
    values = T4NavSimScorer(config).score(plan, scene, human_plan=plan).values
    assert values["ego_progress"] == pytest.approx(1.0)


@pytest.mark.parametrize("offset_row", [None, "history", "current"])
def test_extended_comfort_checks_only_previous_current_ego_time(offset_row):
    from e2e_devkit.evaluation.evaluators.proposal_score.kernels.navsim import _previous_states

    previous, current = scene_with_native_map(), scene_with_native_map()
    current.timestamps_ns += 500_000_000
    for row in current.routes.rows:
        row.timestamp_ns += 500_000_000
    if offset_row is not None:
        previous.ego.odometry_timestamps_ns = previous.timestamps_ns.copy()
        row = previous.current_index if offset_row == "current" else 0
        previous.ego.odometry_timestamps_ns[row] -= 50_000_000
    config = T4NavSimScorerConfig(
        device="cpu",
        version="v2",
        metric_names=["extended_comfort"],
        human_penalty_filter=False,
    )
    prediction = plan(count=config.num_steps)
    context = _build_batch_context(
        [prediction],
        [current],
        config,
        previous_plans=[prediction],
        previous_scenes=[previous],
        human_plans=None,
    )

    def cpu():
        return T4NavSimScorer(config).score(
            prediction, current, previous_plan=prediction, previous_scene=previous
        )

    def gpu():
        return _previous_states(context, config, torch.device("cpu"), torch.float64)

    for evaluate in (cpu, gpu):
        if offset_row == "current":
            with pytest.raises(ValueError, match="aligned to Scene rows"):
                evaluate()
        else:
            evaluate()


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_only_v2_history_comfort_requires_past_ego_times_aligned(version):
    scene = scene_with_native_map()
    scene.ego.odometry_timestamps_ns = scene.timestamps_ns.copy()
    scene.ego.odometry_timestamps_ns[0] -= 1
    config = T4NavSimScorerConfig(
        device="cpu",
        version=version,
        metric_names=["history_comfort"],
        human_penalty_filter=False,
    )
    prediction = plan(count=config.num_steps)
    for evaluate in (
        lambda: T4NavSimScorer(config).score(prediction, scene),
        lambda: _prepare_scene(
            scene, config, torch.device("cpu"), torch.float64, config.metric_names
        ),
    ):
        if version == "v2":
            with pytest.raises(ValueError, match="aligned to Scene rows"):
                evaluate()
        else:
            evaluate()


def test_v2_history_comfort_is_invariant_to_scene_translation_and_rotation():
    from e2e_devkit.data.plans import history_poses
    from e2e_devkit.evaluation.evaluators.proposal_score.kernels.navsim import (
        _history_comfort_rows,
    )
    from tests.fixtures.pdms_oracle import _dense_poses, _simulate

    base, transformed = scene_with_native_map(), scene_with_native_map()
    original = transformed.ego.poses.copy()
    _planar_poses = transformed.ego.poses.copy()
    _planar_poses[:, :2] = original[:, :2] @ np.array([[0.0, 1.0], [-1.0, 0.0]]) + [
        20.0,
        30.0,
    ]
    transformed.ego.poses_3d = planar_pose_3d(_planar_poses)
    _planar_poses = transformed.ego.poses.copy()
    _planar_poses[:, 2] += np.pi / 2
    transformed.ego.poses_3d = planar_pose_3d(_planar_poses)
    transformed.ego.velocities[:] = [0.0, 5.0]
    recorded = transformed.ego.poses.copy()
    config = T4NavSimScorerConfig(
        device="cpu",
        version="v2",
        metric_names=["history_comfort"],
        human_penalty_filter=False,
    )
    poses = np.column_stack(
        [np.arange(1, config.num_steps + 1) * 0.5, np.zeros((config.num_steps, 2))]
    )
    prediction = plan_of(poses)
    for scene in (base, transformed):
        assert T4NavSimScorer(config).score(prediction, scene).values["history_comfort"] == 1
        states = torch.from_numpy(_simulate(_dense_poses(prediction, config), scene, config))
        result = _history_comfort_rows(states[None], [history_poses(scene)], config)
        assert result.tolist() == [1]
    np.testing.assert_array_equal(transformed.ego.poses, recorded)
