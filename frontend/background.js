// Two ways to search, both ending in the side panel (see sidepanel.js):
// - right-click an image and choose "YGOFinder로 카드 찾기"
// - click the toolbar icon and drag a box over a card illustration (see select.js)
// The side panel reads chrome.storage.session "request": { imageUrl } | { notice } | { error }.

const MENU_ID = "search-card";

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: MENU_ID, title: "YGOFinder로 카드 찾기", contexts: ["image"] });
});

chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (info.menuItemId !== MENU_ID) return;
  // open() must be called right away, while Chrome still treats it as the user's click
  openSidePanel(tab.windowId);
  setRequest({ imageUrl: info.srcUrl });
});

chrome.action.onClicked.addListener(async (tab) => {
  openSidePanel(tab.windowId);
  try {
    await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["select.js"] });
    setRequest({ notice: "페이지에서 카드 일러스트를 드래그하세요. (Esc: 취소)" });
  } catch {
    // chrome:// pages, the Chrome Web Store, PDF viewer, ...
    setRequest({ error: "이 페이지에서는 영역을 선택할 수 없습니다." });
  }
});

chrome.runtime.onMessage.addListener((message, sender) => {
  if (message.type !== "region-selected" || !sender.tab) return;
  searchRegion(sender.tab.windowId, message).catch((error) =>
    setRequest({ error: `화면을 캡처하지 못했습니다: ${error.message}` }),
  );
});

// Captures the visible tab and crops it to the box the user dragged.
async function searchRegion(windowId, { rect, viewportWidth }) {
  const screenshot = await chrome.tabs.captureVisibleTab(windowId, { format: "png" });
  const bitmap = await createImageBitmap(await (await fetch(screenshot)).blob());
  // the screenshot is in device pixels; the box is in CSS pixels (covers zoom and HiDPI)
  const scale = bitmap.width / viewportWidth;
  const x = clamp(Math.round(rect.x * scale), 0, bitmap.width - 1);
  const y = clamp(Math.round(rect.y * scale), 0, bitmap.height - 1);
  const width = clamp(Math.round(rect.width * scale), 1, bitmap.width - x);
  const height = clamp(Math.round(rect.height * scale), 1, bitmap.height - y);

  const canvas = new OffscreenCanvas(width, height);
  canvas.getContext("2d").drawImage(bitmap, x, y, width, height, 0, 0, width, height);
  bitmap.close();
  const blob = await canvas.convertToBlob({ type: "image/png" });
  setRequest({ imageUrl: await toDataUrl(blob) });
}

function openSidePanel(windowId) {
  chrome.sidePanel.open({ windowId }).catch(() => {}); // already open, or the window closed
}

function setRequest(request) {
  // time makes every request a change, so an open side panel always hears about it
  chrome.storage.session.set({ request: { ...request, time: Date.now() } });
}

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

// FileReader is not guaranteed in a service worker, so build the data URL by hand.
async function toDataUrl(blob) {
  const bytes = new Uint8Array(await blob.arrayBuffer());
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return `data:${blob.type};base64,${btoa(binary)}`;
}
