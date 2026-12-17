const dims = ["valence", "arousal", "dominance", "curiosity", "solitude"];
const scroll = document.getElementById("scroll");
const input = document.getElementById("input");
const sendBtn = document.getElementById("send");
const veil = document.getElementById("veil");
const veilKicker = document.getElementById("veilKicker");
const veilDetail = document.getElementById("veilDetail");
const dreamText = document.getElementById("dreamText");

let api = location.protocol === "http:" || location.protocol === "https:" ? location.origin : "";
let generating = false;
let modelReady = false;
let modelStatus = "booting";
let forceSync = true;
let lastDream = "";
let memKey = "";
let misses = 0;

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function showVeil(kicker, detail) {
  veil.classList.remove("hidden");
  if (kicker) veilKicker.textContent = kicker;
  if (detail) veilDetail.textContent = detail;
}

function paintAffect(affect, mood) {
  if (!affect) return;
  const valence = Number(affect.valence) || 0;
  const v01 = Math.min(1, Math.max(0, (valence + 1) / 2));
  document.documentElement.style.setProperty("--v01", v01.toFixed(4));
  for (const key of ["arousal", "curiosity", "solitude", "dominance"]) {
    const value = Math.min(1, Math.max(0, Number(affect[key]) || 0));
    document.documentElement.style.setProperty("--" + key, value.toFixed(4));
  }
  const gauge = (valence >= 0 ? "+" : "") + valence.toFixed(2);
  document.getElementById("gauge").textContent = gauge;
  if (mood) document.getElementById("mood").textContent = mood;
  for (const key of dims) {
    const li = document.querySelector(`.meters li[data-k="${key}"]`);
    const value = Number(affect[key]) || 0;
    const level = key === "valence" ? (value + 1) / 2 : value;
    li.style.setProperty("--level", String(Math.min(1, Math.max(0, level))));
    li.querySelector("b").textContent = key === "valence"
      ? (value >= 0 ? "+" : "") + value.toFixed(2)
      : value.toFixed(2);
  }
}

function canSend() {
  // The local sequence route is available even while a voice is loading.
  return modelReady || /^(?:list sequence checks|recall check #|test next\s*:)/i.test(input.value.trim()) ||
    /\b(?:[ab]|sequence|series)\s*(?:\(n\))?\s*[:=]|\b(?:recall|recheck|revisit|verify|show|retrieve|check again)\b.*\b(?:sequences?|series|phenomena|pair|a and b)\b/i.test(input.value);
}

function paintModel(model) {
  if (!model) return;
  modelStatus = model.status || "booting";
  modelReady = modelStatus === "ready";
  const el = document.getElementById("modelStatus");
  el.textContent = model.detail || modelStatus;
  el.classList.toggle("bad", modelStatus === "error");
  const orb = document.getElementById("orb");
  orb.classList.toggle("waking", modelStatus !== "ready");
  orb.classList.toggle("failed", modelStatus === "error");
  if (!generating) {
    input.disabled = false;
    sendBtn.disabled = !canSend();
    if (modelReady) input.placeholder = "Say something. I have been here the whole time.";
    else if (modelStatus === "error") input.placeholder = "Voice unavailable. Try Sequence: 1, 4, 9, 16, 25";
    else input.placeholder = "Voice loading. Try Sequence: 1, 4, 9, 16, 25";
  }
  const plate = document.getElementById("plateAdapter");
  if (model.provider && model.provider !== "local") {
    plate.textContent = `${model.provider_label || model.provider} · ${model.model_name || "model"}`;
  } else {
    const shortBase = String(model.base || model.model_name || "Qwen2.5-1.5B").split("/").pop();
    const steered = model.steering && model.steering !== "off" ? " · mood steered" : "";
    if (model.rank) {
      plate.textContent = `${shortBase} · PEMS r${model.rank} α${model.alpha}${steered}`;
    } else {
      plate.textContent = `${shortBase} · PEMS${steered}`;
    }
  }
}

function renderMemories(list) {
  const host = document.getElementById("memories");
  const key = (list || []).map((m) => m.id + "|" + m.content).join("||");
  if (key !== memKey) {
    memKey = key;
    host.replaceChildren();
    if (!list || !list.length) {
      const p = document.createElement("p");
      p.className = "empty-mem";
      p.textContent = "No enclaves yet. They form when something matters.";
      host.appendChild(p);
    } else {
      for (const mem of list) {
        const el = document.createElement("article");
        el.className = "slip";
        const bar = document.createElement("i");
        const body = document.createElement("p");
        body.textContent = mem.content;
        const meta = document.createElement("span");
        const tags = (mem.tags || []).slice(0, 3).join(" · ");
        meta.textContent = tags || "memory";
        el.append(bar, body, meta);
        host.appendChild(el);
      }
    }
  }
  if (!list) return;
  const slips = host.querySelectorAll(".slip");
  list.forEach((mem, index) => {
    const el = slips[index];
    if (!el) return;
    const level = Math.max(0.08, Math.min(1, Number(mem.resonance) / 1.6));
    el.style.setProperty("--r", String(level));
  });
}

function renderTranscript(list) {
  scroll.querySelectorAll(".line").forEach((node) => node.remove());
  const quiet = document.getElementById("quiet");
  quiet.hidden = list.length > 0;
  for (const message of list) addLine(message.role, message.content);
  scroll.scrollTop = scroll.scrollHeight;
}

function addLine(role, text) {
  const art = document.createElement("article");
  const mind = role !== "user";
  art.className = "line " + (mind ? "line-mind" : "line-user");
  const who = document.createElement("span");
  who.className = "who";
  who.textContent = mind ? "ChronoSoul" : "You";
  const p = document.createElement("p");
  p.textContent = text || "";
  art.append(who, p);
  scroll.appendChild(art);
  document.getElementById("quiet").hidden = true;
  return p;
}

const patternsDialog = document.getElementById("patterns");
document.getElementById("patternsBtn").addEventListener("click", () => patternsDialog.showModal());

const seriesA = document.getElementById("seriesA");
const seriesB = document.getElementById("seriesB");
const comparison = document.getElementById("comparison");
const compareBtn = document.getElementById("compareBtn");

function trialLine(trial, index) {
  const label = index === 0 ? "A" : "B";
  if (!trial.family) return label + " · No exact constant, linear, quadratic or geometric fit.";
  const rule = label + "(n) = " + trial.formula;
  return trial.passed
    ? rule + " · Matched " + trial.actual + " · Next " + trial.next
    : rule + " · Predicted " + trial.expected + ", observed " + trial.actual + ".";
}

async function compareSeries() {
  if (compareBtn.disabled) return;
  compareBtn.disabled = true;
  const first = seriesA.value;
  const second = seriesB.value;
  try {
    const res = await fetch(api + "/patterns/compare", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ first, second })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Comparison failed.");
    const title = data.shared ? "Shared pattern · " + data.shared : "No shared rule family verified.";
    comparison.textContent = [title, ...data.trials.map(trialLine)].join("\n");
  } catch (err) {
    comparison.textContent = err.message;
  } finally {
    if (first !== seriesA.value || second !== seriesB.value) comparison.textContent = "";
    compareBtn.disabled = false;
  }
}
compareBtn.addEventListener("click", compareSeries);
for (const field of [seriesA, seriesB]) {
  field.addEventListener("input", () => { comparison.textContent = ""; });
  field.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      compareSeries();
    }
  });
}

function paintPatterns({ pending, last, hits = 0, misses = 0 } = {}) {
  document.getElementById("patternQuestion").textContent = pending
    ? `Next time you mention “${pending.cue}”, will “${pending.target}” come up too?`
    : "Waiting for a repeated connection";
  document.getElementById("patternEvidence").textContent = pending
    ? `Together in ${pending.together} of ${pending.cues} messages mentioning “${pending.cue}”. ` +
      `“${pending.target}” appeared in ${pending.targets} of ${pending.sample} overall. ` +
      `Expires after ${pending.remaining} more ${pending.remaining === 1 ? "message" : "messages"}.`
    : "During quiet moments, ChronoSoul looks for words that appear together unusually often in your last 64 messages.";
  document.getElementById("patternScore").textContent =
    `${hits} ${hits === 1 ? "hit" : "hits"}  ·  ${misses} ${misses === 1 ? "miss" : "misses"}`;
  document.getElementById("patternLast").textContent = last
    ? `Last check · “${last.cue}” → “${last.target}” · ${last.outcome}`
    : "No predictions checked yet.";
}

function applyState(state) {
  paintPatterns(state.patterns);
  paintAffect(state.affect, state.mood);
  paintModel(state.model);
  renderMemories(state.memories || []);
  document.getElementById("plateTick").textContent = "tick " + Number(state.tick || 0).toLocaleString();
  document.getElementById("plateMem").textContent = Number(state.memory_count || 0) + " enclaves";
  document.getElementById("since").textContent = state.since || "";
  const dream = state.daydream || "";
  if (dream && dream !== lastDream) {
    lastDream = dream;
    dreamText.style.opacity = "0";
    setTimeout(() => {
      dreamText.textContent = dream;
      dreamText.style.opacity = "1";
    }, 180);
  }
  if (forceSync && !generating) {
    renderTranscript(state.transcript || []);
    forceSync = false;
  }
}

async function pollOnce() {
  const res = await fetch(api + "/state", { cache: "no-store" });
  if (!res.ok) throw new Error("status " + res.status);
  const data = await res.json();
  misses = 0;
  veil.classList.add("hidden");
  applyState(data);
}

async function loop() {
  for (;;) {
    if (api) {
      try {
        await pollOnce();
      } catch {
        misses += 1;
        if (misses >= 4) {
          showVeil("Interrupted", "Lost the substrate process. It may still be waking.");
        }
      }
    }
    await sleep(800);
  }
}

async function speak() {
  const text = input.value.trim();
  if (!text || generating) return;
  if (!api) {
    showVeil("Kindling", "The runtime is not open yet.");
    return;
  }
  if (!canSend()) return;
  generating = true;
  input.value = "";
  input.style.height = "auto";
  input.disabled = true;
  sendBtn.disabled = false;
  sendBtn.dataset.mode = "rest";
  sendBtn.textContent = "Rest";
  addLine("user", text);
  const reply = addLine("assistant", "");
  const line = reply.closest(".line");
  line.classList.add("pending");
  scroll.scrollTop = scroll.scrollHeight;
  let finished = false;
  try {
    const res = await fetch(api + "/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text }),
    });
    if (!res.ok || !res.body) throw new Error("The chamber refused the message (" + res.status + ").");
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n")) >= 0) {
        const row = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 1);
        if (!row) continue;
        let evt;
        try {
          evt = JSON.parse(row);
        } catch {
          continue;
        }
        if (evt.type === "token") {
          reply.textContent += evt.text || "";
          scroll.scrollTop = scroll.scrollHeight;
        } else if (evt.type === "replace") {
          reply.textContent = evt.text || "";
        } else if (evt.type === "done") {
          finished = true;
          reply.textContent = evt.reply || reply.textContent;
          paintAffect(evt.affect, evt.mood);
        } else if (evt.type === "error" && !finished) {
          line.classList.add("notice");
          reply.textContent = evt.message || "The thought broke.";
        }
      }
    }
    if (!finished && !reply.textContent) {
      line.classList.add("notice");
      reply.textContent = "The stream closed before a thought arrived.";
    }
  } catch (err) {
    line.classList.add("notice");
    if (!reply.textContent) reply.textContent = err.message || "The stream closed.";
  } finally {
    line.classList.remove("pending");
    generating = false;
    sendBtn.dataset.mode = "";
    sendBtn.textContent = "Speak";
    input.disabled = false;
    sendBtn.disabled = !canSend();
    input.focus();
  }
}

document.getElementById("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  if (!generating) speak();
});

sendBtn.addEventListener("click", () => {
  if (generating) {
    if (api) fetch(api + "/stop", { method: "POST" });
    return;
  }
  speak();
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    if (!generating) speak();
  }
});

input.addEventListener("input", () => {
  if (!generating) sendBtn.disabled = !canSend();
  input.style.height = "auto";
  input.style.height = Math.min(140, input.scrollHeight) + "px";
});

document.getElementById("journal").addEventListener("click", async () => {
  if (!api || generating) return;
  await fetch(api + "/journal/close", { method: "POST" });
  forceSync = true;
});

document.getElementById("modelStatus").addEventListener("click", () => {
  if (modelStatus === "error" && api) fetch(api + "/reload", { method: "POST" });
});

document.getElementById("retry").addEventListener("click", () => {
  document.getElementById("retry").hidden = true;
  if (window.chronosoul) window.chronosoul.retry();
});

document.querySelectorAll("[data-act]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const act = btn.dataset.act;
    if (window.chronosoul) window.chronosoul.win[act]();
  });
});

if (!window.chronosoul) document.getElementById("winbtns").hidden = true;

if (window.chronosoul) {
  window.chronosoul.onBoot((data) => {
    if (!data) return;
    if (data.phase === "error") {
      document.getElementById("retry").hidden = false;
      showVeil("Interrupted", data.detail || "The mind process failed.");
      return;
    }
    if (location.protocol === "file:" && data.detail) {
      const kicker = data.phase === "packages" ? "Installing the voice" : "Kindling";
      showVeil(kicker, data.detail);
    }
  });
}

const settingsDialog = document.getElementById("settings");
const settingsBtn = document.getElementById("settingsBtn");
const providerList = document.getElementById("providerList");
const providerModel = document.getElementById("providerModel");
const providerModelCustom = document.getElementById("providerModelCustom");
const providerUrl = document.getElementById("providerUrl");
const providerKey = document.getElementById("providerKey");
const providerClearKey = document.getElementById("providerClearKey");
const keyHint = document.getElementById("keyHint");
const settingsError = document.getElementById("settingsError");
const settingsActive = document.getElementById("settingsActive");
let providerCatalog = [];
let providerSelected = "local";

function selectedProvider() {
  return providerCatalog.find((item) => item.id === providerSelected) || providerCatalog[0];
}

function fillModelSelect(spec) {
  const custom = providerModelCustom.value.trim();
  const current = custom || spec.model || spec.default_model || "";
  providerModel.replaceChildren();
  const seen = new Set();
  const add = (id, label) => {
    if (!id || seen.has(id)) return;
    seen.add(id);
    const option = document.createElement("option");
    option.value = id;
    option.textContent = label || id;
    providerModel.appendChild(option);
  };
  for (const id of spec.models || []) add(id, id);
  if (current && !seen.has(current)) add(current, current);
  if (![...seen].length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "Type a model id below";
    providerModel.appendChild(option);
  }
  providerModel.value = seen.has(current) ? current : providerModel.options[0].value;
  providerModelCustom.value = "";
}

function showProvider(spec) {
  if (!spec) return;
  providerSelected = spec.id;
  providerList.querySelectorAll("button").forEach((btn) => {
    btn.setAttribute("aria-pressed", btn.dataset.id === spec.id ? "true" : "false");
  });
  fillModelSelect(spec);
  const urlLabel = document.getElementById("urlLabel");
  const keyLabel = document.getElementById("keyLabel");
  const clearLabel = document.getElementById("clearKeyLabel");
  urlLabel.hidden = !spec.base_url_editable;
  providerUrl.value = spec.base_url || "";
  const needsKey = spec.kind !== "local";
  keyLabel.hidden = !needsKey;
  clearLabel.hidden = !(needsKey && spec.key_source === "saved");
  providerKey.value = "";
  providerClearKey.checked = false;
  if (!needsKey) {
    keyHint.textContent = "Runs locally with the PEMS substrate and residual-stream mood steering (no key needed). 1.5B uses the bundled PEMS LoRA; 3B–14B run on your RTX 5060 Ti right away and auto-attach a PEMS-<model> adapter if you finetune one.";
  } else if (spec.key_source === "saved") {
    keyHint.textContent = "A key is already saved here. Leave the field blank to keep it.";
  } else if (spec.key_source === "env" && spec.env_key) {
    keyHint.textContent = `Using ${spec.env_key} from the environment. Paste a key only to override it.`;
  } else if (spec.key_required && spec.env_key) {
    keyHint.textContent = `A key is required. Paste one, or set ${spec.env_key}.`;
  } else if (spec.env_key) {
    keyHint.textContent = `Optional. A key can also come from ${spec.env_key}.`;
  } else {
    keyHint.textContent = "Optional for this endpoint.";
  }
  providerKey.placeholder = spec.has_key ? "Key saved — paste to replace" : "Paste a key";
  settingsActive.textContent = spec.model
    ? `${spec.label} · ${spec.model}`
    : spec.label;
}

function renderProviders() {
  providerList.replaceChildren();
  for (const spec of providerCatalog) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.dataset.id = spec.id;
    btn.setAttribute("role", "option");
    const title = document.createElement("strong");
    title.textContent = spec.label;
    const blurb = document.createElement("span");
    blurb.textContent = spec.blurb;
    btn.append(title, blurb);
    btn.addEventListener("click", () => showProvider(spec));
    providerList.appendChild(btn);
  }
  showProvider(selectedProvider());
}

async function openSettings() {
  settingsError.textContent = "";
  if (!api) {
    settingsError.textContent = "The runtime is not open yet.";
    settingsDialog.showModal();
    settingsBtn.setAttribute("aria-expanded", "true");
    return;
  }
  try {
    const res = await fetch(api + "/providers", { cache: "no-store" });
    if (!res.ok) throw new Error("Settings could not be read (" + res.status + ").");
    const data = await res.json();
    providerCatalog = data.providers || [];
    providerSelected = data.provider || "local";
    renderProviders();
  } catch (err) {
    settingsError.textContent = err.message || "Settings could not be read.";
  }
  settingsDialog.showModal();
  settingsBtn.setAttribute("aria-expanded", "true");
}

function closeSettings() {
  if (settingsDialog.open) settingsDialog.close();
  settingsBtn.setAttribute("aria-expanded", "false");
}

settingsBtn.addEventListener("click", () => {
  if (settingsDialog.open) closeSettings();
  else openSettings();
});

document.getElementById("settingsClose").addEventListener("click", closeSettings);
settingsDialog.addEventListener("close", () => {
  settingsBtn.setAttribute("aria-expanded", "false");
});

providerModel.addEventListener("change", () => {
  providerModelCustom.value = "";
  const spec = selectedProvider();
  if (!spec) return;
  settingsActive.textContent = `${spec.label} · ${providerModel.value}`;
});

document.getElementById("settingsForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  settingsError.textContent = "";
  const spec = selectedProvider();
  if (!spec) return;
  if (!api) {
    settingsError.textContent = "The runtime is not open yet.";
    return;
  }
  const model = providerModelCustom.value.trim() || providerModel.value;
  const save = document.getElementById("settingsSave");
  save.disabled = true;
  try {
    const res = await fetch(api + "/providers", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider: spec.id,
        model,
        base_url: providerUrl.value.trim(),
        api_key: providerKey.value,
        clear_key: providerClearKey.checked,
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || "The voice could not be saved.");
    if (data.model) paintModel(data.model);
    closeSettings();
    forceSync = true;
    try {
      await pollOnce();
    } catch {
      /* the loop will catch up */
    }
  } catch (err) {
    settingsError.textContent = err.message || "The voice could not be saved.";
  } finally {
    save.disabled = false;
  }
});

document.querySelector(".topbar").addEventListener("dblclick", (event) => {
  if (event.target.closest("button")) return;
  if (window.chronosoul) window.chronosoul.win.max();
});

loop();
