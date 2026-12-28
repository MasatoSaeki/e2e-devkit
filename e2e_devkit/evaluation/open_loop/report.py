"""Merged Scene reports and portable visualization links."""

import shutil
from pathlib import Path
from typing import Any

from e2e_devkit.common.artifact_io import write_json_atomic

from .results import write_details


def write_report(
    directory: str | Path, records: list[dict[str, Any]], report: dict[str, Any]
) -> dict[str, Any]:
    """Write the evaluator-owned aggregates, original diagnostics and copied images."""
    directory = Path(directory)
    current_images = set()
    for record in records:
        image = record["logs"].get("visualization_path")
        if not image:
            continue
        target = directory / "visualization" / Path(image).name
        if target in current_images:  # another rank drew a case of this name and anchor
            target = target.with_stem(f"{target.stem}__{record['metadata']['source_index']}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image, target)
        current_images.add(target)
        record["logs"] = {
            **record["logs"],
            "visualization_path": str(target.relative_to(directory)),
        }
    write_details(directory, records)
    for path in (directory / "visualization").rglob("*.png"):
        if path not in current_images:
            path.unlink()
    write_json_atomic(directory / "report.json", report)
    return report
