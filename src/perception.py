"""DOM compression and Set-of-Mark screenshot rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field

from .driver import BrowserDriver
from .schemas import DomElement

DOM_INDEXER_PATH = Path(__file__).with_name("dom_indexer.js")
SOM_BOX_COLOR = (255, 45, 85)
SOM_LABEL_TEXT_COLOR = (255, 255, 255)
SOM_LABEL_BORDER_COLOR = (255, 255, 255)
SOM_OUTLINE_WIDTH = 3


class Observation(BaseModel):
    """Everything the model needs to know about the current viewport."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    url: str
    title: str = ""
    elements: list[DomElement] = Field(default_factory=list)
    screenshot_path: str | None = None
    som_screenshot_path: str | None = None
    viewport_width: int = 1280
    viewport_height: int = 800
    scroll_x: int = 0
    scroll_y: int = 0

    @property
    def dom_map(self) -> list[dict[str, Any]]:
        return [element.model_dump() for element in self.elements]


def _load_font(size: int = 14) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has no size argument.
        return ImageFont.load_default()


def render_som(
    screenshot_path: str | Path,
    elements: Iterable[DomElement],
    output_path: str | Path,
) -> Path:
    """Draw high-contrast numbered boxes over the screenshot and save a PNG."""

    source = Path(screenshot_path)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    font = _load_font(14)

    with Image.open(source) as raw:
        image = raw.convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size

    for element in elements:
        left = max(0, int(round(element.bbox.x)))
        top = max(0, int(round(element.bbox.y)))
        right = min(width - 1, int(round(element.bbox.x + element.bbox.width)))
        bottom = min(height - 1, int(round(element.bbox.y + element.bbox.height)))
        if right <= left or bottom <= top:
            continue

        draw.rectangle(
            (left, top, right, bottom),
            outline=SOM_BOX_COLOR,
            width=SOM_OUTLINE_WIDTH,
        )

        label = str(element.id)
        text_box = draw.textbbox((0, 0), label, font=font)
        label_width = (text_box[2] - text_box[0]) + 10
        label_height = (text_box[3] - text_box[1]) + 8
        label_left = min(max(0, left), max(0, width - label_width - 1))
        label_top = top - label_height
        if label_top < 0:
            label_top = min(top + SOM_OUTLINE_WIDTH, max(0, height - label_height - 1))

        draw.rectangle(
            (label_left, label_top, label_left + label_width, label_top + label_height),
            fill=SOM_BOX_COLOR,
            outline=SOM_LABEL_BORDER_COLOR,
            width=1,
        )
        draw.text(
            (label_left + 5 - text_box[0], label_top + 4 - text_box[1]),
            label,
            fill=SOM_LABEL_TEXT_COLOR,
            font=font,
        )

    image.save(destination, format="PNG")
    return destination


class Perception:
    """Inject the DOM indexer, capture a screenshot, and build an Observation."""

    def __init__(
        self,
        driver: BrowserDriver,
        output_dir: str | Path,
        *,
        max_elements: int = 150,
        include_screenshot: bool = True,
        draw_som: bool = True,
    ) -> None:
        self.driver = driver
        self.output_dir = Path(output_dir)
        self.screenshot_dir = self.output_dir / "screenshots"
        self.max_elements = max(1, min(int(max_elements), 150))
        self.include_screenshot = include_screenshot
        self.draw_som = draw_som
        self._indexer_source = DOM_INDEXER_PATH.read_text(encoding="utf-8")

    async def refresh_elements(self) -> list[DomElement]:
        """Re-inject the indexer and return fresh element ids for the current DOM."""

        page = self.driver.page
        await page.evaluate(self._indexer_source)
        raw_elements: Sequence[dict[str, Any]] = await page.evaluate(
            "(limit) => window.domIndexer({ maxElements: limit })",
            self.max_elements,
        )
        elements: list[DomElement] = []
        for raw in raw_elements or []:
            try:
                elements.append(DomElement.model_validate(raw))
            except Exception:
                continue
        return elements

    async def observe(self, step: int = 0) -> Observation:
        page = self.driver.page
        elements = await self.refresh_elements()

        title = ""
        try:
            title = await page.title()
        except Exception:
            pass

        viewport = await page.evaluate(
            "() => ({ width: window.innerWidth, height: window.innerHeight, "
            "scrollX: Math.round(window.scrollX), scrollY: Math.round(window.scrollY) })"
        )

        screenshot_path: str | None = None
        som_path: str | None = None
        if self.include_screenshot:
            self.screenshot_dir.mkdir(parents=True, exist_ok=True)
            raw_path = self.screenshot_dir / f"step_{step:04d}.png"
            saved = await self.driver.screenshot(raw_path)
            screenshot_path = str(saved)
            if self.draw_som and elements:
                som_target = self.screenshot_dir / f"step_{step:04d}_som.png"
                som_path = str(render_som(saved, elements, som_target))

        return Observation(
            url=page.url,
            title=title,
            elements=elements,
            screenshot_path=screenshot_path,
            som_screenshot_path=som_path,
            viewport_width=int(viewport.get("width", 1280)),
            viewport_height=int(viewport.get("height", 800)),
            scroll_x=int(viewport.get("scrollX", 0)),
            scroll_y=int(viewport.get("scrollY", 0)),
        )
