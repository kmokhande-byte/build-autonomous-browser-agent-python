"""Pydantic v2 contracts shared by perception, the model, and the executor."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ActionType = Literal["click", "type_text", "scroll", "navigate", "wait", "done"]
ScrollDirection = Literal["up", "down"]


class ElementBBox(BaseModel):
    """Element bounds in viewport pixels."""

    model_config = ConfigDict(extra="ignore")

    x: float
    y: float
    width: float
    height: float


class DomElement(BaseModel):
    """One visible, viewport-intersecting interactive element."""

    model_config = ConfigDict(extra="ignore")

    id: int = Field(ge=1, description="Sequential data-agent-id stamped on the element.")
    tag: str
    text: str = ""
    aria_label: str | None = None
    placeholder: str | None = None
    bbox: ElementBBox


class AgentStepDecision(BaseModel):
    """The model's single next action, validated before execution."""

    model_config = ConfigDict(extra="ignore")

    thought: str = Field(description="Brief reasoning for the chosen action.")
    action: ActionType
    element_id: int | None = Field(
        default=None, ge=1, description="data-agent-id to act on for click/type_text."
    )
    text: str | None = Field(
        default=None, description="Text to type, or the question/instruction for wait."
    )
    scroll_direction: ScrollDirection | None = None
    url: str | None = Field(default=None, description="Absolute URL for navigate.")
    final_answer: str | None = Field(
        default=None, description="Structured final output; required for done."
    )

    @model_validator(mode="after")
    def _check_action_fields(self) -> "AgentStepDecision":
        if self.action in {"click", "type_text"} and self.element_id is None:
            raise ValueError(f"action '{self.action}' requires element_id")
        if self.action == "type_text" and self.text is None:
            raise ValueError("action 'type_text' requires text")
        if self.action == "scroll" and self.scroll_direction is None:
            self.scroll_direction = "down"
        if self.action == "navigate" and not self.url:
            raise ValueError("action 'navigate' requires url")
        if self.action == "done" and not (self.final_answer or "").strip():
            raise ValueError("action 'done' requires final_answer")
        return self


class AgentStepRecord(BaseModel):
    """Public, serialisable summary of one executed step."""

    step: int
    url: str
    thought: str
    action: ActionType | Literal["error"]
    element_id: int | None = None
    text: str | None = None
    scroll_direction: ScrollDirection | None = None
    target_url: str | None = None
    result_ok: bool
    result_message: str
    final_answer: str | None = None
