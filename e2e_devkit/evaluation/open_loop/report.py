"""Merged Scene reports and portable visualization links."""

import shutil
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from e2e_devkit.common.artifact_io import write_json_atomic

from .results import write_details


def write_report(
    directory: str | Path, records: Iterable[dict[str, Any]], report: dict[str, Any]
) -> dict[str, Any]:
    """Write the evaluator-owned aggregates, original diagnostics and copied images.

    ``records`` are read once and not kept.
    """
    directory = Path(directory)
    image_owners: dict[Path, str] = {}

    def with_copied_images() -> Iterator[dict[str, Any]]:
        """Each record, its image copied into the report and named relative to it."""
        for record in records:
            if image := record["logs"].get("visualization_path"):
                target = directory / "visualization" / Path(image).name
                owner = image_owners.setdefault(target, record["case_id"])
                if owner != record["case_id"]:
                    raise ValueError(f"duplicate visualization filename: {target.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(image, target)
                record["logs"]["visualization_path"] = str(target.relative_to(directory))
            yield record

    write_details(directory, with_copied_images())
    for path in (directory / "visualization").rglob("*.png"):
        if path not in image_owners:
            path.unlink()
    write_json_atomic(directory / "report.json", report)
    return report
