"""The proposal simulator's captured CUDA graph against its eager rollout."""

from dataclasses import replace

import pytest
import torch

from e2e_devkit.sim.proposals.enums import StateIndex
from e2e_devkit.sim.proposals.torch_simulate import TorchSimulatorConfig, simulate_proposals_torch


@pytest.mark.gpu
@pytest.mark.parametrize("per_row", [False, True])
def test_a_captured_rollout_follows_the_config_it_is_called_with(per_row) -> None:
    """The graph holds the config's values: after a rollout with one config, one with another equals its own eager rollout."""
    speeds = torch.tensor([4.0, 9.0], dtype=torch.float64, device="cuda")
    times = 0.1 * torch.arange(41, dtype=torch.float64, device="cuda")
    proposals = torch.zeros(2, 41, 11, dtype=torch.float64, device="cuda")
    turn = 0.02 * speeds[:, None] * times  # a curve of 50 m radius
    proposals[..., StateIndex.X], proposals[..., StateIndex.Y] = (
        50 * turn.sin(),
        50 * (1 - turn.cos()),
    )
    proposals[..., StateIndex.HEADING] = turn
    initial = torch.zeros(2, 11, dtype=torch.float64, device="cuda")
    initial[:, StateIndex.VELOCITY_X] = 0.8 * speeds
    wheel_base = torch.full_like(speeds, 2.8) if per_row else 2.8
    default = TorchSimulatorConfig(wheel_base=wheel_base, dt=0.1)
    slow = replace(default, accel_time_constant=1.0, max_steering_angle=0.02)
    eager = [simulate_proposals_torch(proposals, initial, config) for config in (default, slow)]
    assert (eager[0] - eager[1]).abs().max() > 0.1
    for config, expected in zip((default, slow, default), (*eager, eager[0]), strict=True):
        captured = simulate_proposals_torch(proposals, initial, config, compile_rollout=True)
        torch.testing.assert_close(captured, expected, rtol=0, atol=1e-9)
