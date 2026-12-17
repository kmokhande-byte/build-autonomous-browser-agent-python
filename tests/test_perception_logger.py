from __future__ import annotations

import json

import pytest
from PIL import Image

from src.logger import (
    TrajectoryLogger,
    sanitize_dom_snapshot,
    sanitize_prompt_context,
)
from src.perception import SOM_BOX_COLOR, render_som
from src.schemas import DomElement, ElementBBox


def _element(element_id: int, x: int, y: int, width: int = 90, height: int = 30) -> DomElement:
    return DomElement(
        id=element_id,
        tag="button",
        text=f"Button {element_id}",
        bbox=ElementBBox(x=x, y=y, width=width, height=height),
    )


def test_render_som_draws_boxes_and_number_labels_without_resizing(tmp_path) -> None:
    screenshot = tmp_path / "raw.png"
    Image.new("RGB", (320, 220), "white").save(screenshot)
    output = tmp_path / "nested" / "som.png"

    result = render_som(screenshot, [_element(1, 20, 40), _element(2, 180, 120)], output)

    assert result == output
    assert output.is_file()
    with Image.open(output) as image:
        assert image.size == (320, 220)
        rgb = image.convert("RGB")
        # Box border pixels use the high-contrast SoM colour.
        assert rgb.getpixel((20, 55)) == SOM_BOX_COLOR
        assert rgb.getpixel((180, 135)) == SOM_BOX_COLOR
        # The interior of each box stays untouched.
        assert rgb.getpixel((60, 55)) == (255, 255, 255)
        assert rgb.getpixel((220, 135)) == (255, 255, 255)
        # Label patches sit above each box and are filled with the same colour.
        assert rgb.getpixel((24, 30)) == SOM_BOX_COLOR
        assert rgb.getpixel((184, 110)) == SOM_BOX_COLOR
        pixels = (rgb.getpixel((x, y)) for y in range(rgb.height) for x in range(rgb.width))
        assert sum(1 for pixel in pixels if pixel == SOM_BOX_COLOR) > 200


def test_render_som_clamps_elements_at_viewport_edges(tmp_path) -> None:
    screenshot = tmp_path / "raw.png"
    Image.new("RGB", (200, 100), "white").save(screenshot)
    output = tmp_path / "som.png"
    edge = DomElement(
        id=9,
        tag="a",
        text="edge",
        bbox=ElementBBox(x=-10, y=-5, width=80, height=40),
    )
    render_som(screenshot, [edge], output)
    with Image.open(output) as image:
        assert image.size == (200, 100)
        # The label patch is clamped inside the image; pixel 0 is its white border.
        assert image.convert("RGB").getpixel((1, 10)) == SOM_BOX_COLOR
    # Rendering an empty list still produces a valid copy.
    empty = render_som(screenshot, [], tmp_path / "empty.png")
    assert empty.is_file()


def test_sanitize_dom_snapshot_drops_values_and_truncates_text() -> None:
    snapshot = sanitize_dom_snapshot(
        [
            {
                "id": 1,
                "tag": "input",
                "text": "x" * 200 + "\n",
                "aria_label": "Search",
                "placeholder": "Type  here",
                "value": "super-secret-password",
                "password": "also-secret",
                "bbox": {"x": 1.234, "y": 2, "width": 30, "height": 40, "extra": "drop"},
            }
        ]
    )
    assert len(snapshot) == 1
    item = snapshot[0]
    assert item["text"] == "x" * 80
    assert item["placeholder"] == "Type here"
    assert "value" not in item
    assert "password" not in item
    assert item["bbox"] == {"x": 1.23, "y": 2.0, "width": 30.0, "height": 40.0}


def test_sanitize_prompt_context_redacts_secret_like_keys() -> None:
    cleaned = sanitize_prompt_context(
        {
            "goal": "find trends",
            "api_key": "sk-not-real",
            "nested": {"password": "hunter2", "cookie": "sid=abc", "safe": "value"},
            "total_tokens": 42,
        }
    )
    assert cleaned["goal"] == "find trends"
    assert cleaned["api_key"] == "[redacted]"
    assert cleaned["nested"]["password"] == "[redacted]"
    assert cleaned["nested"]["cookie"] == "[redacted]"
    assert cleaned["nested"]["safe"] == "value"
    assert cleaned["total_tokens"] == 42


@pytest.mark.asyncio
async def test_jsonl_logger_appends_complete_records(tmp_path) -> None:
    path = tmp_path / "trajectory.jsonl"
    logger = TrajectoryLogger(path, session_id="session-123")
    element = _element(1, 10, 20)

    common = {
        "url": "https://example.com/",
        "viewport": {"width": 1280, "height": 800, "scroll_x": 0, "scroll_y": 120},
        "dom_snapshot": [element],
        "prompt_context": {"goal": "test", "system_prompt": "prompt text", "api_key": "sk-secret"},
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "cost_usd": 0.0},
    }
    first = await logger.log_step(
        step=1,
        screenshot_paths={"raw": "/tmp/raw.png", "som": "/tmp/som.png"},
        thought="click the button",
        action={"action": "click", "element_id": 1},
        execution_result={"ok": True, "message": "Clicked element 1"},
        duration_ms=12.345,
        **common,
    )
    second = await logger.log_step(
        step=2,
        thought="finish",
        action={"action": "done"},
        execution_result={"ok": True, "message": "Final answer produced"},
        final_answer="all done",
        guardrails=["step_budget_forced_extraction"],
        **common,
    )

    assert first["session_id"] == "session-123"
    assert second["step"] == 2
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    record = json.loads(lines[0])
    assert isinstance(record["timestamp"], float)
    assert record["session_id"] == "session-123"
    assert record["step"] == 1
    assert record["url"] == "https://example.com/"
    assert record["viewport_resolution"] == "1280x800"
    assert record["viewport"]["scroll_y"] == 120
    assert record["dom_snapshot"][0]["id"] == 1
    assert record["screenshot_paths"] == {"raw": "/tmp/raw.png", "som": "/tmp/som.png"}
    assert record["prompt_context"]["system_prompt"] == "prompt text"
    assert record["prompt_context"]["api_key"] == "[redacted]"
    assert record["thought"] == "click the button"
    assert record["chosen_action"] == {"action": "click", "element_id": 1}
    assert record["execution_result"] == {"ok": True, "message": "Clicked element 1"}
    assert record["usage"]["total_tokens"] == 15
    assert record["duration_ms"] == 12.35

    last = logger.read_records()[1]
    assert last["final_answer"] == "all done"
    assert last["guardrails"] == ["step_budget_forced_extraction"]
    assert last["screenshot_paths"] == {"raw": None, "som": None}
