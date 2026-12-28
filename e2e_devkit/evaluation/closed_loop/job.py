"""One closed-loop job: a Driver over the rows of a T4 data list, rolled out and judged.

The Driver runs on the batched simulator. Every rollout is judged under the job's pass rules and
written as one rank's files, which merge into the run's report.

The rollout itself (the input, its batches and the Driver on the simulator) is ``rollout``."""

from __future__ import annotations

import json
import logging
import shutil
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from e2e_devkit.common.artifact_io import (
    fingerprint,
    json_value,
    read_csv_rows,
    stamp,
    write_csv_atomic,
    write_json_atomic,
    write_text_atomic,
)
from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.errors import DevkitError, from_settings, refusing
from e2e_devkit.common.launch import (
    RankInfo,
    check_input_coverage,
    read_rank_records,
    write_rank_record,
)
from e2e_devkit.common.timestamps import ns_to_s
from e2e_devkit.common.timing import NO_TIMING, StageTimer
from e2e_devkit.common.validation import (
    require_bool,
    require_float,
    require_int,
    require_mapping,
    require_path_text,
    require_rank,
)
from e2e_devkit.data.t4.datalists import (
    AnchorDataList,
    RangeDataList,
    load_data_list,
    select_data_list,
)
from e2e_devkit.data.t4.writer import SceneDatasetWriter, written_dataset
from e2e_devkit.drivers.contract import BindsMapResources
from e2e_devkit.evaluation.closed_loop.label_repair import MINED_SCENES, mined_profile
from e2e_devkit.evaluation.closed_loop.mining import MiningRules, mpd
from e2e_devkit.evaluation.closed_loop.summary import (
    PASS_CHECKS,
    closed_loop_rows,
    groups_manifest,
    passes,
    summarize,
    validate_clearance_digests,
)
from e2e_devkit.evaluation.closed_loop.traces import write_traces
from e2e_devkit.evaluation.runtime.construction import build_driver
from e2e_devkit.evaluation.runtime.inference_identity import inference_identity
from e2e_devkit.sim.batched.executors import ExecutorSpec, executor_build
from e2e_devkit.sim.batched.simulator import (
    PERCEPTION,
    PERCEPTION_MODES,
    SimulatorConfig,
)

from .rollout import ClosedLoopInput, Perturbation, SceneInput, episode_frames

logger = logging.getLogger(__name__)


INPUT_KEYS = frozenset({"data_list", "center_stride", "max_rows", "batch_size"})


CONFIG_KEYS = frozenset(
    {
        "input",
        "driver",
        "simulator",
        "executor",
        "perturbations",
        "pass_conditions",
        "mining",
    }
)


SIMULATOR_KEYS = frozenset(
    {"perception_mode", "replan_steps", "goal_reach_m", "episode_s", "max_steps_per_frame"}
)


#: The pass rules of a job whose config states none.
PASS_CONDITIONS_FILE = Path(__file__).with_name("pass_conditions.yaml")


@dataclass(frozen=True)
class PassRules:
    """The checks a rollout must pass, each a full mapping of every check to whether it is enforced.

    ``default`` applies to every group; ``groups`` holds the per-group overrides.
    """

    default: dict[str, bool]
    groups: dict[str, dict[str, bool]]

    @classmethod
    def read(cls, spec: Mapping[str, Any] | None) -> PassRules:
        """The rules of ``{default: {check: bool}, groups: {group: {check: bool}}}``.

        A check left out is enforced by the default, and inherits the default in a group. Without a
        spec, the packaged per-group table (``pass_conditions.yaml`` beside this module) applies.
        """
        if spec is None:
            spec = yaml.safe_load(PASS_CONDITIONS_FILE.read_text(encoding="utf-8"))[
                "pass_conditions"
            ]
        spec = require_mapping(spec, "pass_conditions")
        unknown = set(spec) - {"default", "groups"}
        if unknown:
            raise ValueError(f"pass_conditions has unknown keys {sorted(unknown)}")
        default = require_mapping(spec.get("default", {}), "pass_conditions default")
        groups = {
            name: require_mapping(values, f"pass_conditions groups.{name}")
            for name, values in require_mapping(
                spec.get("groups", {}), "pass_conditions groups"
            ).items()
        }
        for values in (default, *groups.values()):
            if set(values) - set(PASS_CHECKS):
                raise ValueError(f"unknown pass checks {sorted(set(values) - set(PASS_CHECKS))}")
        base = {
            check: require_bool(default.get(check, True), f"pass_conditions default.{check}")
            for check in PASS_CHECKS
        }
        return cls(
            base,
            {
                name: {
                    check: require_bool(
                        values.get(check, base[check]), f"pass_conditions groups.{name}.{check}"
                    )
                    for check in PASS_CHECKS
                }
                for name, values in groups.items()
            },
        )

    def of(self, group: str) -> dict[str, bool]:
        """The checks of `group`."""
        return self.groups.get(group, self.default)


def rollout_dir(job: Any) -> Path:
    """The directory, relative to the output directory, of a route's trace."""
    return Path("rollouts") / job.key


# ---- the job ---------------------------------------------------------------------------------


def run_rank(
    source: ClosedLoopInput,
    rules: PassRules,
    output_dir: Path,
    rank: int,
    world_size: int,
    *,
    timer: StageTimer = NO_TIMING,
) -> None:
    """Roll out this rank's share of ``source``, judge each rollout under ``rules``.

    The rank takes every ``world_size``-th route from ``rank`` and writes ``segments_<rank>.jsonl``,
    ``tdigests_<rank>.jsonl``, ``failures_<rank>.csv``, the record ``rank_<rank>.json`` and, under
    ``rollouts/<group key>/``, one trace per route. ``timer`` times the stages.

    The JSON-lines files and the failures are written with every finished batch, so a run that stops
    early leaves the rows it judged. Only a complete rank has a record, and the merge reads no rank
    without one.
    """
    rank, world_size = require_rank(rank, world_size)
    scope = {
        "source": source.scope,
        "pass_rules": {"default": rules.default, "groups": rules.groups},
    }
    run = fingerprint(scope | {"world_size": world_size})
    output_dir.mkdir(parents=True, exist_ok=True)
    segments, tdigests, mined = (
        output_dir / f"{name}_{rank}.jsonl" for name in ("segments", "tdigests", "mined")
    )
    for stale in (output_dir / f"rank_{rank}.json", output_dir / f"failures_{rank}.csv", mined):
        stale.unlink(missing_ok=True)
    for path in (segments, tdigests) if source.mining is None else (segments, tdigests, mined):
        write_text_atomic(path, "")
    _remove_tree(output_dir / "rollouts")
    # Captured before anything is read or rolled out: the record describes the input this rank saw.
    input_identity = source.input_record()
    assigned = source.assigned(rank, world_size)
    failures: list[tuple[str, str]] = []
    failures_file = output_dir / f"failures_{rank}.csv"
    started = time.perf_counter()
    _remove_tree(output_dir / MINED_SCENES)
    writer = SceneDatasetWriter(
        output_dir / MINED_SCENES, profile=mined_profile(source.frame_interval_ns)
    )
    if source.mining is not None and source.mining.label is not None:
        writer.path.mkdir(parents=True)
    for batch in source.batches(rank, world_size, failures, timer):
        if source.mining is not None:
            with timer.stage("write_scenes"):
                for scene in batch.scenes:
                    writer.write(scene, name=f"{rank}_{len(writer.samples):06d}")
        with timer.stage("score"):
            rows, sidecars = closed_loop_rows(batch.jobs, batch.results, batch.dt)
        write_traces(
            batch.jobs,
            batch.results,
            batch.dt,
            [output_dir / rollout_dir(job) for job in batch.jobs],
            batch.settings | {"run": run},
            timer,
        )
        for job, row in zip(batch.jobs, rows, strict=True):
            row["passed"] = passes(row, rules.of(job.group))
            row["group"] = job.key
        _append_lines(segments, rows, allow_nan=False)
        _append_lines(tdigests, (side for side in sidecars if len(side) > 1))
        if source.mining is not None:
            _append_lines(mined, batch.mined)
        write_csv_atomic(failures_file, ["route", "error"], failures)
    # A batch whose rows all fail is not yielded, so its failures are written here.
    write_csv_atomic(failures_file, ["route", "error"], failures)
    if source.mining is not None and source.mining.label is not None:
        writer.finish()
    write_rank_record(
        output_dir / f"rank_{rank}.json",
        RankInfo(rank, world_size),
        run,
        scope=scope,
        input=input_identity,
        routes=[list(route) for route in assigned],
        failed=[route for route, _ in failures],
        elapsed_sec=time.perf_counter() - started,
    )


def _check_rank(
    rank_rows: list[dict],
    rank_sidecars: list[dict],
    rank_failures: list[list[str]],
    rank_mined: list[dict] | None,
    routes: Sequence[Sequence[str]],
) -> None:
    """Refuse a rank whose rows, digests and failures are not exactly its assigned routes.

    With mining, every row also has its mining record.
    """
    identities = [(row["group"], row["route"]) for row in rank_rows]
    assigned = {(group, route) for group, route in routes}
    failed = {route for route, _ in rank_failures}
    if len(identities) != len(set(identities)) or not set(identities) <= assigned:
        raise ValueError("a rank's rows are not routes it was assigned, once each")
    if len(failed) != len(rank_failures):
        raise ValueError("a rank lists a failed route twice")
    side_ids = [side["route"] for side in rank_sidecars]
    if len(side_ids) != len(set(side_ids)) or not set(side_ids) <= {r for _, r in identities}:
        raise ValueError("digest identities do not match segment rows")
    if len(identities) + len(failed) != len(assigned):
        raise ValueError("a rank's rows and failures are not exactly its assigned routes")
    if rank_mined is not None and [m["route"] for m in rank_mined] != [r for _, r in identities]:
        raise ValueError("a rank's mining records do not match its segment rows")
    validate_clearance_digests(rank_rows, rank_sidecars)


def _pooled_summary(
    rows: list[dict], sidecars: list[dict], failed: int, records: Sequence[dict]
) -> dict:
    """The summary of every group and of all rows, pooled over the ranks."""
    digests = {side["route"]: side for side in sidecars}
    summaries = {}
    by_group: dict = {}
    for row in rows:
        by_group.setdefault(row["group"], []).append(row)
    for group, mine in by_group.items():
        summaries[group] = summarize(
            mine, [digests[row["route"]] for row in mine if row["route"] in digests]
        )
    total = groups_manifest(list(summaries.values()))
    routes = total["n_segments"] + failed
    return {
        "groups": summaries,
        # A failed rollout has no row, so `pass_rate` leaves it out; over all routes it did not pass.
        "all": {
            **total,
            "failed_routes": failed,
            "pass_rate_of_all_routes": total["n_pass_segments"] / routes if routes else None,
        },
        "elapsed_sec": max(record["elapsed_sec"] for record in records),
    }


def merge_ranks(rank_dirs: Sequence[Path], output_dir: Path) -> dict:
    """Gather the ranks' rows, digests, failures and traces into ``output_dir``; return the summary.

    It writes ``segments.jsonl``, ``tdigests.jsonl``, ``failures.csv``, ``summary.json`` (the pooled
    summary of every group and of all rows) and ``run.json``. A mining run also writes
    ``mined.jsonl`` and puts the pseudo MpD of its records (``mining.mpd``) in ``summary.json`` as
    ``mpd``. A run without mining removes a ``mined.jsonl`` an earlier run left there.

    A lone rank merged into its own directory loses its ``segments_0.jsonl``, ``tdigests_0.jsonl``,
    ``failures_0.csv`` and ``mined_0.jsonl`` once the report is written; a merge that fails before
    that can be repeated.
    """
    # Two layouts: ranks merged into a directory of their own (`--launch-ranks`), or a lone
    # rank merged in place, whose traces are already where they belong.
    in_place = [directory.resolve() == output_dir.resolve() for directory in rank_dirs]
    if any(in_place) and len(rank_dirs) > 1:
        raise ValueError(
            "ranks merge into a directory of their own; only a lone rank merges in place"
        )
    records = read_rank_records(
        [directory / f"rank_{rank}.json" for rank, directory in enumerate(rank_dirs)]
    )
    check_input_coverage(records, [record["routes"] for record in records])
    rows: list[dict] = []
    sidecars: list[dict] = []
    failures: list[list[str]] = []
    mines = records[0]["scope"]["source"]["mining"] is not None
    labels = mines and records[0]["scope"]["source"]["mining"]["label"] is not None
    mined: list[dict] = []
    traces: list[Path] = []
    for rank, directory in enumerate(rank_dirs):
        rank_mined = _read_lines(directory / f"mined_{rank}.jsonl") if mines else None
        rank_rows = _read_lines(directory / f"segments_{rank}.jsonl")
        rank_sidecars = _read_lines(directory / f"tdigests_{rank}.jsonl")
        rank_failures = [
            [row["route"], row["error"]]
            for row in read_csv_rows(directory / f"failures_{rank}.csv")
        ]
        _check_rank(rank_rows, rank_sidecars, rank_failures, rank_mined, records[rank]["routes"])
        mined += rank_mined or []
        rows += rank_rows
        sidecars += rank_sidecars
        failures += rank_failures
        if (directory / "rollouts").exists():
            traces.append(directory / "rollouts")
    if len({(row["group"], row["route"]) for row in rows}) != len(rows):
        raise ValueError("cannot merge duplicate rollout identities")
    # A rank's lines are in the order of its batches; the report has them in the order it was given.
    routes = [route for record in records for _, route in record["routes"]]
    order = {route: index for index, route in enumerate(routes)}
    for lines in (rows, sidecars, mined):
        lines.sort(key=lambda line: order[line["route"]])
    # Everything that can still refuse the ranks runs before anything is published.
    summary = _pooled_summary(rows, sidecars, len(failures), records)
    if mines:
        summary["mpd"] = mpd(mined)
    if labels:
        profile, samples = _mined_samples(rank_dirs, mined)
    segments = "".join(json.dumps(r, default=float, allow_nan=False) + "\n" for r in rows)
    json.dumps(summary, allow_nan=False)
    scope = records[0]["scope"]
    output_dir.mkdir(parents=True, exist_ok=True)
    if not any(in_place):
        _publish_traces(traces, output_dir)
    write_text_atomic(output_dir / "segments.jsonl", segments)
    write_text_atomic(
        output_dir / "tdigests.jsonl",
        "".join(json.dumps(s, default=float) + "\n" for s in sidecars),
    )
    write_csv_atomic(output_dir / "failures.csv", ["route", "error"], failures)
    if mines:
        write_text_atomic(output_dir / "mined.jsonl", "".join(json.dumps(r) + "\n" for r in mined))
    else:
        (output_dir / "mined.jsonl").unlink(missing_ok=True)
    if labels:
        _merge_mined_scenes(rank_dirs, output_dir, profile, samples)
    else:
        _remove_tree(output_dir / MINED_SCENES)
    write_json_atomic(output_dir / "summary.json", summary, sort_keys=False, allow_nan=False)
    write_json_atomic(
        output_dir / "run.json",
        {
            **scope,
            **stamp("t4.closed-loop.run", 1),
            "devkit": records[0]["devkit"],
            "status": "failed" if failures else "completed",
            "world_size": len(rank_dirs),
            "num_completed": len(rows),
            "num_failed": len(failures),
        },
    )
    if any(in_place):
        # Last: until the report is complete, these are the only copy of the rollout.
        for name in ("segments_0.jsonl", "tdigests_0.jsonl", "failures_0.csv", "mined_0.jsonl"):
            (output_dir / name).unlink(missing_ok=True)
    return summary


def _remove_tree(path: Path) -> None:
    """Remove the directory `path` if it exists (`rmtree` refuses a symlink there)."""
    if path.exists():
        shutil.rmtree(path)


def _publish_traces(sources: Sequence[Path], output_dir: Path) -> None:
    """Replace the traces of an earlier run in ``output_dir/rollouts`` with those of ``sources``.

    The ranks have validated by now. The copy is staged beside the target, so a failed copy leaves
    the published traces whole.
    """
    staging = output_dir / ".rollouts.staging"
    _remove_tree(staging)
    staging.mkdir()
    for source in sources:
        shutil.copytree(source, staging, dirs_exist_ok=True)
    _remove_tree(output_dir / "rollouts")
    staging.rename(output_dir / "rollouts")


def _mined_samples(rank_dirs: Sequence[Path], mined: Sequence[dict]) -> tuple[Any, list[tuple]]:
    """The frame grid of the ranks' training Scenes, and the sample of each credited frame.

    The samples cover every credited frame that has a Scene, in the order of the records ``mined``
    and their credited frames. Raises ValueError when the ranks' grids differ or a credited Scene is
    missing.
    """
    written = [written_dataset(directory / MINED_SCENES) for directory in rank_dirs]
    profiles = [profile for profile, _ in written]
    if any(profile != profiles[0] for profile in profiles):
        raise ValueError("the ranks wrote their training Scenes on different frame grids")
    found = {scene_id: entry for _, scenes in written for scene_id, entry in scenes.items()}
    wanted = [
        entry["scene_id"]
        for record in mined
        for entry in record.get("credited", ())
        if "scene_id" in entry
    ]
    if missing := sorted(set(wanted) - found.keys()):
        raise ValueError(f"the ranks wrote no training Scene for {missing[:3]}")
    return profiles[0], [found[scene_id] for scene_id in wanted]


def _merge_mined_scenes(
    rank_dirs: Sequence[Path], output_dir: Path, profile: Any, samples: Sequence[tuple]
) -> None:
    """Gather the ranks' training Scenes into the Scene dataset ``output_dir/mined_scenes``.

    The dataset is on the frame grid ``profile``; its index is the written ``samples`` in order.
    """
    target = output_dir / MINED_SCENES
    if not any(directory.resolve() == output_dir.resolve() for directory in rank_dirs):
        _remove_tree(target)
        for directory in rank_dirs:
            shutil.copytree(directory / MINED_SCENES, target, dirs_exist_ok=True)
    writer = SceneDatasetWriter(target, profile=profile)
    for sample in samples:
        writer.include_written_sample(*sample)
    writer.finish()


def _append_lines(
    path: Path, records: Iterable[Mapping[str, Any]], *, allow_nan: bool = True
) -> None:
    """Append ``records`` to a JSON-lines file."""
    text = "".join(
        json.dumps(record, default=float, allow_nan=allow_nan) + "\n" for record in records
    )
    with path.open("a", encoding="utf-8") as stream:
        stream.write(text)


def _read_lines(path: Path) -> list[dict]:
    """The JSON objects of a JSON-lines file."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# ---- from a config ---------------------------------------------------------------------------


def _input_data_list(
    spec: Mapping[str, Any], simulator: Mapping[str, Any]
) -> AnchorDataList | RangeDataList:
    """The data list of the input, restricted to the rows the job runs."""
    data_list = load_data_list(require_path_text(spec["data_list"], "input.data_list"))
    if isinstance(data_list, RangeDataList):
        if "episode_s" in simulator or "center_stride" in spec:
            raise ValueError("explicit ranges already define starts and lengths")
        if spec.get("max_rows") is not None:
            limit = require_int(spec["max_rows"], "max_rows", minimum=1)
            data_list = RangeDataList(
                data_list.range_index, data_list.rows[:limit], path=data_list.path
            )
    else:
        data_list = select_data_list(
            data_list, center_stride=spec.get("center_stride"), max_rows=spec.get("max_rows")
        )
        if "episode_s" not in simulator:
            raise ValueError("an anchor data list requires simulator.episode_s")
        _check_episodes_fit(data_list, float(simulator["episode_s"]))
    return data_list


def _check_episodes_fit(data_list: AnchorDataList, episode_s: float) -> None:
    """Refuse an ``episode_s`` longer than the recording left after a row of ``data_list``.

    A shorter episode has a nearer goal, so its verdict does not compare with the others'.
    """
    interval_ns = data_list.dataset.interval_ns
    frames = episode_frames(episode_s, interval_ns)
    left = [data_list.dataset[scene]["rows"] - start for scene, start in data_list.rows]
    short = sum(rows < frames for rows in left)
    if short:
        raise DevkitError(
            f"simulator.episode_s is {episode_s:g} s, but {short} of {len(left)} rows of the data "
            f"list have less recording left, the shortest {ns_to_s(min(left) * interval_ns):g} s: "
            "set it to at most that, or build the list with a longer --future-seconds"
        )


def _named_modes(
    data_list: AnchorDataList | RangeDataList, simulator: Mapping[str, Any]
) -> set[str]:
    """The perception modes the spans of a range list name, checked; empty when none does."""
    # A range list may name each span's perception mode; then the list alone decides it.
    spans = (
        [ref.perception_mode for ref in data_list] if isinstance(data_list, RangeDataList) else []
    )
    named = {name for name in spans if name is not None}
    if named:
        if None in spans:
            raise ValueError("name a perception_mode on every span of the data list or on none")
        if "perception_mode" in simulator:
            raise ValueError(
                "the data list names each span's perception_mode; drop simulator.perception_mode"
            )
        if not named <= set(PERCEPTION_MODES):
            raise ValueError(f"a span's perception_mode must be one of {PERCEPTION_MODES}")
    return named


def _simulator_configs(simulator: Mapping[str, Any], modes: set[str]) -> dict[str, SimulatorConfig]:
    """The simulator of each perception mode, with the job's settings over its defaults."""
    return {
        name: replace(
            PERCEPTION[name],
            replan_steps=require_int(
                simulator.get("replan_steps", PERCEPTION[name].replan_steps),
                "replan_steps",
                minimum=1,
            ),
            goal_reach_m=require_float(
                simulator.get("goal_reach_m", PERCEPTION[name].goal_reach_m),
                "goal_reach_m",
                minimum=0.0,
            ),
            max_steps_per_frame=require_int(
                simulator.get("max_steps_per_frame", PERCEPTION[name].max_steps_per_frame),
                "max_steps_per_frame",
                minimum=1,
            ),
        )
        for name in modes
    }


def build_job(config: Mapping[str, Any], device: str) -> tuple[ClosedLoopInput, PassRules]:
    """The input and pass rules a job config describes.

    The config keys are those of ``docs/examples/closed_loop.yaml``, which a test keeps complete. The
    whole config is read before the driver is built, so a mistake in it is refused before a model loads.
    """
    with refusing("the job config"):
        config = require_mapping(config, "the job config")
        if set(config) - CONFIG_KEYS:
            raise ValueError(f"unknown job config keys {sorted(set(config) - CONFIG_KEYS)}")
        spec = require_mapping(config.get("input"), "input")
        if set(spec) - INPUT_KEYS:
            raise ValueError(f"unknown input keys {sorted(set(spec) - INPUT_KEYS)}")
        simulator = require_mapping(config.get("simulator", {}), "simulator")
        if set(simulator) - SIMULATOR_KEYS:
            raise ValueError(f"unknown simulator keys {sorted(set(simulator) - SIMULATOR_KEYS)}")
        mode = simulator.get("perception_mode", PERCEPTION_MODES[0])
        if mode not in PERCEPTION_MODES:
            raise ValueError(f"perception_mode must be one of {PERCEPTION_MODES}")
        target = resolve_device(device)
        rules = PassRules.read(config.get("pass_conditions"))
        episode_s = (
            require_float(simulator["episode_s"], "episode_s", minimum=0.0, inclusive=False)
            if "episode_s" in simulator
            else None
        )
        if "data_list" not in spec:
            raise ValueError("input needs a data_list")
        if not config.get("driver"):
            raise ValueError("a data_list input takes a driver")
        driver_spec = require_mapping(config["driver"], "driver")
        data_list = _input_data_list(spec, simulator)
        named = _named_modes(data_list, simulator)
        modes = named or {mode}
        sims = _simulator_configs(simulator, modes)
        executor = from_settings(
            ExecutorSpec, require_mapping(config.get("executor") or {}, "executor"), "executor"
        )
        named_perturbations = config.get("perturbations") or [{}]
        if not isinstance(named_perturbations, Sequence):
            raise ValueError("perturbations must be a list")
        perturbations = tuple(
            from_settings(Perturbation, require_mapping(p, "perturbations item"), "perturbations")
            for p in named_perturbations
        )
        batch_size = require_int(
            spec.get("batch_size", SceneInput.batch_size), "batch_size", minimum=1
        )
        mining = MiningRules.read(config["mining"]) if "mining" in config else None
        if mining is not None and mining.label is not None:
            index = (
                data_list.range_index if isinstance(data_list, RangeDataList) else data_list.dataset
            )
            mining.label.steps(index.interval_ns)
        identity = inference_identity(driver_spec)
    built = build_driver(driver_spec, device=str(target))
    sensors = built.sensors
    scope = {
        "driver": dict(driver_spec),
        "inference_identity": {
            **identity,
            "source": json_value(
                {
                    "history_frames": built.requirements.history_frames,
                    "sensors": sensors.__dict__,
                },
                what="inference identity",
                require_finite=True,
            ),
        },
        "executor": _executor_scope(executor),
        "center_stride": spec.get("center_stride"),
        "max_rows": spec.get("max_rows"),
    }
    source = SceneInput(
        built,
        data_list,
        target,
        sims,
        None if named else mode,
        episode_s,
        sensors,
        executor,
        perturbations,
        batch_size=batch_size,
        scope=scope,
        mining=mining,
    )
    if isinstance(built, BindsMapResources):
        built.bind_map_resources(source.dataset.osm_resource)
    return source, rules


def _executor_scope(executor: ExecutorSpec) -> dict[str, Any]:
    """The executor's name and parameters for the run scope, with its native build when it has one.

    A missing binding stops the command here.
    """
    build = executor_build(executor.name)
    return {
        "name": executor.name,
        "params": dict(executor.params),
        **({"build": build} if build else {}),
    }
