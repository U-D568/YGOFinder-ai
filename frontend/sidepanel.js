// Shows the card for the image chosen in the right-click menu or dragged on the page (see background.js).
import { searchCards } from "./api.js";
import { BACKEND_URL, MODEL_PATH } from "./config.js";
import { isWholeCard, loadEmbedder } from "./embedding.js";

const element = (id) => document.getElementById(id);
let embedderPromise; // loaded once, on the first search
let current; // { bitmap, results, selected }: results ({ similarity, card, image_url }) come from the backend, closest first

chrome.storage.session.get("request").then(({ request }) => request && handle(request));
chrome.storage.session.onChanged.addListener((changes) => {
  if (changes.request?.newValue) handle(changes.request.newValue);
});
element("lang").addEventListener("change", () => current && showResults());
element("retry").addEventListener("click", () => current && find(current.bitmap, "pendulum"));
// a card whose image is not in Garage yet is shown without it
element("card-image").addEventListener("error", () => (element("card-image").hidden = true));

function handle(request) {
  if (request.imageUrl) return search(request.imageUrl);
  hideResult();
  if (request.error) showError(new Error(request.error));
  else setStatus(request.notice);
}

async function search(imageUrl) {
  hideResult(); // the previous card must not stay next to a new image
  try {
    setStatus("이미지를 불러오는 중...");
    const response = await fetch(imageUrl);
    if (!response.ok) throw new Error(`이미지를 불러오지 못했습니다 (${response.status})`);
    const bitmap = await createImageBitmap(await response.blob());
    await find(bitmap, "normal");
  } catch (error) {
    showError(error);
  }
}

async function find(bitmap, layout) {
  try {
    hideResult();
    setStatus("카드를 찾는 중...");
    embedderPromise ??= loadEmbedder(chrome.runtime.getURL(MODEL_PATH));
    const embedding = await (await embedderPromise).embed(bitmap, layout);
    const results = await searchCards(BACKEND_URL, embedding);
    current = { bitmap, results, selected: 0 };
    if (!results.length) return setStatus("카드를 찾지 못했습니다.");
    setStatus("");
    showResults();
    // only a whole card image can be cut out differently
    element("retry").hidden = layout === "pendulum" || !isWholeCard(bitmap.width, bitmap.height);
  } catch (error) {
    showError(error);
  }
}

// The candidates with their similarity, and the selected one in full.
function showResults() {
  const { results, selected } = current;
  fillLanguages(results[selected].card);
  element("candidates").replaceChildren(
    ...results.map(({ card, similarity }, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = index === selected ? "selected" : "";
      const percent = `${Math.round(Math.max(similarity, 0) * 100)}%`;
      button.style.setProperty("--similarity", percent);
      const name = document.createElement("span");
      name.className = "name";
      name.textContent = textOf(card).name;
      const value = document.createElement("span");
      value.className = "similarity";
      value.textContent = percent;
      button.append(name, value);
      button.addEventListener("click", () => {
        current.selected = index;
        showResults();
      });
      return button;
    }),
  );
  element("candidates").hidden = false;
  showCard(results[selected]);
}

function fillLanguages(card) {
  const select = element("lang");
  const previous = select.value;
  const langs = card.texts.map((text) => text.lang);
  select.replaceChildren(...langs.map((lang) => new Option(lang, lang)));
  select.value = preferredLangs(previous).find((lang) => langs.includes(lang)) ?? langs[0];
}

// The text in the chosen language, or the closest fallback when the card lacks it.
function textOf(card) {
  const langs = card.texts.map((text) => text.lang);
  const lang = preferredLangs(element("lang").value).find((l) => langs.includes(l));
  return card.texts.find((text) => text.lang === lang) ?? card.texts[0];
}

function preferredLangs(chosen) {
  return [chosen, chrome.i18n.getUILanguage().split("-")[0], "ko", "en"];
}

function showCard({ card, image_url }) {
  const text = textOf(card);
  showCardImage(image_url, text.name);
  element("name").textContent = text.name;
  element("summary").textContent = summary(card);
  element("effect").textContent = text.effect ?? "";
  element("pendulum-effect").textContent = text.pendulum_effect ?? "";
  element("pendulum").hidden = !text.pendulum_effect;
  element("card").hidden = false;
}

function showCardImage(url, name) {
  const image = element("card-image");
  image.alt = name;
  if (image.getAttribute("src") === url) return; // same card, e.g. another language: keep it as it is
  image.hidden = false;
  image.src = url;
}

function summary(card) {
  const stat = (value) => (value === -1 ? "?" : value);
  const parts = [card.type, card.race, card.attribute];
  if (card.level !== null) parts.push(`${card.frame_type === "xyz" ? "랭크" : "레벨"} ${card.level}`);
  if (card.link_value !== null) parts.push(`LINK-${card.link_value}`);
  if (card.pendulum_scale !== null) parts.push(`스케일 ${card.pendulum_scale}`);
  if (card.atk !== null) parts.push(`ATK ${stat(card.atk)}`);
  if (card.def !== null) parts.push(`DEF ${stat(card.def)}`);
  return parts.filter((part) => part !== null).join(" · ");
}

function hideResult() {
  element("card-image").hidden = true;
  element("card-image").removeAttribute("src"); // the same card found again must be shown again
  element("candidates").hidden = true;
  element("card").hidden = true;
  element("retry").hidden = true;
}

function setStatus(message) {
  element("status").textContent = message;
  element("status").className = "";
}

function showError(error) {
  element("status").textContent = `오류: ${error.message}`;
  element("status").className = "error";
}
