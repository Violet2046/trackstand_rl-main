"""Compatibility shim for Isaac Lab's Hydra env/agent config decorator.

Older Isaac Lab releases exported ``hydra_task_config`` (a decorator) from
``isaaclab_tasks.utils.hydra``. Isaac Lab 3.0 replaced it with the
``resolve_task_config`` function, which returns ``(env_cfg, agent_cfg)``.

This module re-exports the decorator when it exists and otherwise rebuilds it
on top of ``resolve_task_config``, so the training/evaluation scripts work with
both APIs without changing their call sites.
"""

from __future__ import annotations

import functools

try:
    from isaaclab_tasks.utils.hydra import hydra_task_config
except ImportError:
    from collections.abc import Callable
    from typing import Any

    from isaaclab_tasks.utils.hydra import resolve_task_config

    def hydra_task_config(task_name: str, agent_cfg_entry_point: str | None, play_mode: bool = False) -> Callable:
        """Return a decorator that injects ``(env_cfg, agent_cfg)``."""

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                env_cfg, agent_cfg = resolve_task_config(
                    task_name, agent_cfg_entry_point, play_mode=play_mode
                )
                return func(env_cfg, agent_cfg, *args, **kwargs)

            return wrapper

        return decorator


__all__ = ["hydra_task_config"]
