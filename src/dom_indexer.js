(() => {
  "use strict";

  const SELECTOR = [
    "a[href]",
    "button",
    "input",
    "textarea",
    "select",
    '[role="button"]',
    '[role="link"]',
    '[contenteditable="true"]',
  ].join(", ");
  const DEFAULT_MAX = 150;
  const TEXT_LIMIT = 80;

  const clean = (value) =>
    String(value == null ? "" : value)
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, TEXT_LIMIT);

  const isVisible = (el) => {
    if (!(el instanceof Element)) return false;
    if (el.closest('[aria-hidden="true"]')) return false;
    const style = window.getComputedStyle(el);
    if (!style) return false;
    if (style.display === "none" || style.visibility === "hidden" || style.visibility === "collapse") {
      return false;
    }
    if (Number.parseFloat(style.opacity || "1") === 0) return false;

    const rect = el.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return false;
    if (rect.bottom <= 0 || rect.right <= 0) return false;
    if (rect.top >= window.innerHeight || rect.left >= window.innerWidth) return false;

    const x = Math.min(Math.max(rect.left + rect.width / 2, 0), window.innerWidth - 1);
    const y = Math.min(Math.max(rect.top + rect.height / 2, 0), window.innerHeight - 1);
    const hit = document.elementFromPoint(x, y);
    if (!hit) return false;
    return hit === el || el.contains(hit) || hit.contains(el);
  };

  const elementText = (el) => {
    const tag = el.tagName.toLowerCase();
    if (tag === "input") {
      const type = (el.getAttribute("type") || "text").toLowerCase();
      if (type === "submit" || type === "button" || type === "reset") return clean(el.value);
      return "";
    }
    const ownText = clean(el.innerText || el.textContent || "");
    if (ownText) return ownText;
    return clean(el.getAttribute("aria-label") || el.getAttribute("title") || "");
  };

  const ariaLabel = (el) => {
    const direct = clean(el.getAttribute("aria-label") || "");
    if (direct) return direct;
    const labelledBy = el.getAttribute("aria-labelledby");
    if (!labelledBy) return null;
    const parts = labelledBy
      .split(/\s+/)
      .map((id) => document.getElementById(id))
      .filter(Boolean)
      .map((node) => clean(node.textContent || ""));
    const joined = clean(parts.join(" "));
    return joined || null;
  };

  window.domIndexer = function domIndexer(options) {
    const opts = options || {};
    const requested = Number.parseInt(opts.maxElements, 10);
    const maxElements = Math.min(
      DEFAULT_MAX,
      Math.max(1, Number.isFinite(requested) ? requested : DEFAULT_MAX)
    );

    document.querySelectorAll("[data-agent-id]").forEach((node) => {
      node.removeAttribute("data-agent-id");
    });

    const candidates = Array.from(document.querySelectorAll(SELECTOR));
    const indexed = [];

    for (const el of candidates) {
      if (indexed.length >= maxElements) break;
      if (el.disabled === true || el.getAttribute("aria-disabled") === "true") continue;
      if (!isVisible(el)) continue;

      const rect = el.getBoundingClientRect();
      const id = indexed.length + 1;
      el.setAttribute("data-agent-id", String(id));
      indexed.push({
        id,
        tag: el.tagName.toLowerCase(),
        text: elementText(el),
        aria_label: ariaLabel(el),
        placeholder: clean(el.getAttribute("placeholder") || "") || null,
        bbox: {
          x: Math.round(rect.left * 100) / 100,
          y: Math.round(rect.top * 100) / 100,
          width: Math.round(rect.width * 100) / 100,
          height: Math.round(rect.height * 100) / 100,
        },
      });
    }

    return indexed;
  };

  window.domIndexer.VERSION = "1.0.0";
})();
