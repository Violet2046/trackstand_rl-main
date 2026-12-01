"""Helper for Isaac Lab's slice-or-index ``env_ids`` arguments."""

from __future__ import annotations

import torch


def normalize_env_ids(env, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
    """Return a 1-D index tensor for ``env_ids``.

    Isaac Lab 3.x passes ``slice(None)`` for whole-scene resets, while earlier
    releases passed an index tensor. Callers that need ``len()``, fancy
    indexing, or ``num_envs``-sized random draws should normalize first.
    """
    if env_ids is None:
        return torch.arange(env.num_envs, device=env.device)
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)[env_ids]
    return env_ids
