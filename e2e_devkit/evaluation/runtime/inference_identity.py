"""Content and policy identity for model-owned integrations."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from e2e_devkit.common.artifact_io import directory_sha256, file_sha256, json_value
from e2e_devkit.common.errors import DevkitError, refusing
from e2e_devkit.common.validation import (
    require_int,
    require_mapping,
    require_path_text,
    require_text,
)


def inference_identity(
    driver: Mapping[str, Any], *, source: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Record explicit model policy without importing or initializing its runtime.

    A factory spec may declare identity.artifacts (name -> checkpoint file or directory),
    model_revision, preprocessing and sampling (seed/policy). Undeclared values
    remain unknown. Paths alone never stand in for checkpoint content identity. The
    sampling seed is recorded, never propagated: the model owns its sampler and
    receives its seed through its own factory arguments. A mistake in the declaration is
    refused.
    """
    with refusing("driver.identity"):
        declared = require_mapping(driver.get("identity", {}), "driver.identity")
        sampling = declared.get("sampling")
        if sampling is not None:
            sampling = require_mapping(sampling, "sampling")
            require_int(sampling.get("seed"), "sampling seed", minimum=0)
            require_text(sampling.get("policy"), "sampling policy")
        revision = declared.get("model_revision")
        if revision is not None:
            require_text(revision, "model revision")
        artifacts = {}
        for name, item in require_mapping(declared.get("artifacts", {}), "artifacts").items():
            path = require_path_text(item, f"artifact {require_text(name, 'artifact name')}")
            digest = directory_sha256 if Path(path).is_dir() else file_sha256
            artifacts[name] = {"sha256": digest(path)}
    identity = {
        "driver": {key: value for key, value in driver.items() if key != "identity"},
        "model_revision": revision,
        "artifacts": artifacts,
        "preprocessing": declared.get("preprocessing"),
        "sampling": sampling,
        "source": source,
    }
    try:
        return json_value(identity, what="inference identity", require_finite=True)
    except (TypeError, ValueError) as error:  # all of it is from the config, as an unquoted date
        raise DevkitError(str(error)) from error
