"""Autonomous browser agent built on Playwright, Pydantic, and Pillow."""

from .brain import Brain, BrainConfig, BrainError, parse_decision
from .driver import BrowserDriver, DomainNotAllowedError
from .executor import (
    AgentExecutor,
    AgentRunResult,
    AgentStepRecord,
    HumanInterlock,
    run_agent_loop,
)
from .logger import TrajectoryLogger, sanitize_dom_snapshot, sanitize_prompt_context
from .perception import Observation, Perception, render_som
from .schemas import ActionType, AgentStepDecision, DomElement, ElementBBox

__all__ = [
    "ActionType",
    "AgentExecutor",
    "AgentRunResult",
    "AgentStepDecision",
    "AgentStepRecord",
    "Brain",
    "BrainConfig",
    "BrainError",
    "BrowserDriver",
    "DomainNotAllowedError",
    "DomElement",
    "ElementBBox",
    "HumanInterlock",
    "Observation",
    "Perception",
    "TrajectoryLogger",
    "parse_decision",
    "render_som",
    "run_agent_loop",
    "sanitize_dom_snapshot",
    "sanitize_prompt_context",
]
