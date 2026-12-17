// Injected into the page when the toolbar icon is clicked (see background.js).
// Lets the user drag a box over a card illustration, like a screenshot tool,
// and sends the box to the service worker, which captures and crops the tab.
(() => {
  if (window.__ygofinderSelecting) return; // already waiting for a drag in this page
  window.__ygofinderSelecting = true;

  const MIN_SIZE = 10; // a smaller box is treated as a stray click

  const overlay = document.createElement("div");
  overlay.style.cssText = `
    all: initial; position: fixed; inset: 0; z-index: 2147483647;
    cursor: crosshair; background: rgba(0, 0, 0, 0.3);`;
  const box = document.createElement("div");
  box.style.cssText = `
    all: initial; position: fixed; display: none; pointer-events: none;
    border: 2px solid #4da3ff; box-shadow: 0 0 0 100vmax rgba(0, 0, 0, 0.3);`;
  const hint = document.createElement("div");
  hint.textContent = "카드 일러스트를 드래그하세요 (Esc: 취소)";
  hint.style.cssText = `
    all: initial; position: fixed; top: 16px; left: 50%; transform: translateX(-50%);
    padding: 8px 14px; border-radius: 6px; pointer-events: none;
    background: rgba(0, 0, 0, 0.8); color: #fff; font: 14px sans-serif;`;
  overlay.append(box, hint);
  document.documentElement.append(overlay);

  let start; // { x, y } of the pointer down, in CSS pixels of the viewport

  overlay.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    event.preventDefault();
    overlay.setPointerCapture(event.pointerId);
    start = { x: event.clientX, y: event.clientY };
    overlay.style.background = "transparent"; // the box's shadow darkens the rest
    hint.style.display = "none";
    draw(toRect(event));
  });
  overlay.addEventListener("pointermove", (event) => start && draw(toRect(event)));
  overlay.addEventListener("pointerup", (event) => {
    if (!start) return;
    const rect = toRect(event);
    start = undefined;
    if (rect.width < MIN_SIZE || rect.height < MIN_SIZE) {
      box.style.display = "none";
      overlay.style.background = "rgba(0, 0, 0, 0.3)";
      hint.style.display = "";
      return;
    }
    close();
    // wait until the overlay is gone from the screen, or it would be in the capture
    requestAnimationFrame(() =>
      requestAnimationFrame(() =>
        chrome.runtime.sendMessage({ type: "region-selected", rect, viewportWidth: window.innerWidth }),
      ),
    );
  });
  window.addEventListener("keydown", onKeyDown, true);

  function onKeyDown(event) {
    if (event.key !== "Escape") return;
    event.preventDefault();
    event.stopPropagation();
    close();
  }

  function close() {
    overlay.remove();
    window.removeEventListener("keydown", onKeyDown, true);
    delete window.__ygofinderSelecting;
  }

  function toRect(event) {
    const x = Math.min(start.x, event.clientX);
    const y = Math.min(start.y, event.clientY);
    return { x, y, width: Math.abs(event.clientX - start.x), height: Math.abs(event.clientY - start.y) };
  }

  function draw({ x, y, width, height }) {
    Object.assign(box.style, {
      display: "block", left: `${x}px`, top: `${y}px`, width: `${width}px`, height: `${height}px`,
    });
  }
})();
