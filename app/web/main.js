// Korat in a browser: gets the app from the server and runs it in workers; here is what only the page itself may do: hear the keyboard and
// the pointer, open dialogs, download, play, use the clipboard. (docs/web.md)

const $ = id => document.getElementById(id);
const canvas = $("canvas"), words = $("words"), veil = $("veil"), bar = $("bar"), said = $("said"), again = $("again");
const zh = (navigator.language || "").toLowerCase().startsWith("zh");
const t = (a, b) => zh ? a : b;
const mac = /Mac|iP(hone|ad)/.test(navigator.platform || navigator.userAgent);

// ---------------------------------------------------------------- what is over the page: loading, and when it cannot go on
let dead = false;
function show(text, { button, act, over } = {}) {
  veil.className = over ? "over" : "";
  bar.hidden = true;
  said.textContent = text || "";
  again.hidden = !button;
  again.textContent = button || "";
  again.onclick = act || (() => location.reload());
}
function stop(text, button = t("重新载入", "Reload"), act) {
  if (dead) return;
  dead = true;
  events?.close();
  show(text, { button, act, over: true });
}
const progress = share => { bar.hidden = false; bar.firstElementChild.style.width = `${Math.round(share * 100)}%`; };

// ---------------------------------------------------------------- the start
let ui, events, module, memory, env, later, session = 0;

async function json(url, how) {
  const r = await fetch(url, how);
  const v = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(v.error || `HTTP ${r.status}`), { status: r.status, why: v.why });
  return v;
}

async function start() {
  if (!self.crossOriginIsolated || !self.SharedArrayBuffer) {
    return stop(isSecureContext
      ? t("服务器的两个响应头没有传到浏览器（Cross-Origin-Opener-Policy、Cross-Origin-Embedder-Policy），网页版跑不起来", "Two of the server's headers did not reach the browser (Cross-Origin-Opener-Policy, Cross-Origin-Embedder-Policy)")
      : t("要用 https 或 localhost 打开", "Open it with https, or as localhost"));
  }
  if (!canvas.transferControlToOffscreen) return stop(t("这个浏览器太旧了，换新版的 Chrome、Edge、Safari 或 Firefox", "This browser is too old: use a new Chrome, Edge, Safari or Firefox"));
  progress(0.02);
  const key = new URLSearchParams(location.search).get("key") || "";
  let hello;
  try {
    hello = await json("web/enter", { method: "POST", headers: { "x-korat": "1" }, body: JSON.stringify({ key }) });
  } catch (e) {
    if (e.status === 403) return stop(t("这个 Korat 已经有主人了。\n要在这个浏览器里用，在它的终端里运行 korat-web key，打开给出的链接。", "This Korat has an owner.\nTo use it in this browser, run korat-web key in its terminal and open the link it gives."), t("再试一次", "Try again"));
    return stop(t("连不上服务器：", "The server does not answer: ") + e.message);
  }
  if (key) history.replaceState(null, "", location.pathname);
  session = hello.session;
  const got = { wasm: 0, all: hello.size || 1 };
  const code = fetch(`korat.wasm?v=${hello.build}`).then(r => {
    if (!r.ok) throw new Error(`korat.wasm: HTTP ${r.status}`);
    const count = new TransformStream({ transform(piece, to) { got.wasm += piece.byteLength; progress(0.05 + 0.85 * Math.min(1, got.wasm / got.all)); to.enqueue(piece); } });
    return WebAssembly.compileStreaming(new Response(r.body.pipeThrough(count), { headers: { "content-type": "application/wasm" } }));
  });
  const font = async name => {
    const r = await fetch(`fonts/${name.split("/").map(encodeURIComponent).join("/")}?v=${hello.build}`);
    if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
    return [`/fonts/${name.split("/").pop()}`, await r.arrayBuffer()];
  };
  const fonts = Promise.all(hello.fonts.map(font));
  // (rare characters: once everything else is there)
  later = () => hello.later.forEach(name => font(name).then(f => ui.postMessage({ font: f }, [f[1]])).catch(console.warn));
  const tree = fetch("web/tree").then(r => r.text());
  let files;
  [module, files, hello.tree] = await Promise.all([code, fonts, tree]);
  progress(0.95);
  // (as much as the browser gives: the most is only ever reserved)
  for (const most of [65536, 32768, 16384]) {
    try { memory = new WebAssembly.Memory({ initial: hello.pages, maximum: most, shared: true }); break; } catch { memory = null; }
  }
  if (!memory) return stop(t("浏览器给不出这么多内存", "The browser has not enough memory"));
  const shared = n => new SharedArrayBuffer(n);
  env = {
    vars: { KORAT_APP_DIR: hello.data, KORAT_TEMP: hello.temp, KORAT_ZONE: String(-new Date().getTimezoneOffset()), LANGUAGE: (navigator.languages || [navigator.language]).join(":") },
    began: performance.timeOrigin, THREADS: new Int32Array(shared(4)), SOUNDS: new Int32Array(shared(4)), SAVES: new Int32Array(shared(4)), PLACES: new Float64Array(shared(8 * 64)),
  };
  for (let i = 0; i < 4; i++) idle.push(worker());
  ui = new Worker("ui.js", { type: "module" });
  ui.onmessage = ({ data }) => hear(data);
  ui.onerror = e => stop(t("网页出错了：", "The page failed: ") + e.message);
  const off = canvas.transferControlToOffscreen();
  const [w, h] = size();
  ui.postMessage({
    module, memory, env, canvas: off, fonts: files,
    start: { tree: hello.tree, instance: hello.instance, w, h, scale: devicePixelRatio, dark: dark.matches, still: still.matches, mac },
  }, [off, ...files.map(f => f[1])]);
}

// ---------------------------------------------------------------- the app's threads
const idle = [];
function worker() {
  const w = new Worker("thread.js", { type: "module" });
  w.onmessage = ({ data }) => { if (data.done) { if (idle.length < 16) idle.push(w); else w.terminate(); } else hear(data); };
  w.onerror = e => stop(t("网页出错了：", "The page failed: ") + e.message);
  return w;
}

function hear(m) {
  if (m.wake) ui.postMessage(m);
  else if (m.thread) (idle.pop() || worker()).postMessage({ module, memory, env, id: m.thread, arg: m.arg });
  else if (m.tell) told(JSON.parse(m.tell));
  else if (m.started) { listen(); veil.className = "gone"; bar.hidden = true; said.textContent = ""; later(); }
  else if (m.save !== undefined) download(URL.createObjectURL(m.blob), m.save, true);
  else if (m.copy_png) navigator.clipboard?.write([new ClipboardItem({ "image/png": m.copy_png })]).catch(() => wrong(t("浏览器不让写剪贴板", "The browser refused the clipboard")));
  else if (m.sound) sound(m);
  else if (m.out) stop(t("要重新进入", "Enter again"));
  else if (m.died) { console.error(m.died); stop(t("网页出错了：", "The page failed: ") + m.died.split("\n")[0]); }
}

const say = (words, move) => { if (ui && !dead) ui.postMessage({ words }, move); };
const event = (kind, a = 0, b = 0, c = 0, mods = 0) => { if (ui && !dead) ui.postMessage({ event: [kind, a, b, c, mods] }); };
const wrong = words => say({ wrong: words });

// ---------------------------------------------------------------- the server's word
function listen() {
  let gone = 0;
  events = new EventSource(`web/events?session=${session}`);
  events.onmessage = ({ data }) => {
    const v = JSON.parse(data);
    if (v.moved) return stop(t("Korat 在别的页面里打开了", "Korat was opened in another page"), t("在这里打开", "Open it here"));
    // (the server was started again: it has nothing of this page)
    if (v.stranger) return afresh();
    if (v.hello) { clearTimeout(gone); gone = 0; if (!dead && veil.className === "over") veil.className = "gone"; return; }
    say({ server: v });
  };
  events.onerror = () => {
    if (dead) return;
    gone ||= setTimeout(() => { if (!dead) show(t("和服务器的连接断了，正在重连…", "The connection to the server is gone, trying again…"), { over: true }); }, 3000);
    // (refused, not broken: this page is not let in any more, or the server is another one by now)
    if (events.readyState === EventSource.CLOSED) setTimeout(back, 2000);
  };
}

// ---------------------------------------------------------------- what the app has the page do
let typing = null, roman = false;
function told(m) {
  if (m.cursor) canvas.style.cursor = m.cursor;
  if ("typing" in m) {
    [typing, roman] = [m.typing, m.roman];
    if (typing && !roman) {
      const [x, y, w, h] = typing;
      Object.assign(words.style, { left: `${x}px`, top: `${y}px`, height: `${Math.max(h, 1)}px` });
      if (document.activeElement !== words) words.focus({ preventScroll: true });
    } else if (document.activeElement === words) {
      // (no input method where nothing is typed, or only Latin letters are)
      words.blur();
      canvas.focus({ preventScroll: true });
    }
  }
  if (m.title) document.title = m.title;
  if (m.open) window.open(m.open, "_blank", "noopener");
  if (m.download) download(m.download, m.name);
  if (m.copy !== undefined) copy(m.copy);
  if (m.pick) pick(m);
  if (m.look) look(m.look);
  if (m.died) stop(t("网页出错了：", "The page failed: ") + m.died);
}

function download(url, name, ours) {
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  a.click();
  if (ours) setTimeout(() => URL.revokeObjectURL(url), 60000);
}

function copy(text) {
  const old = () => {
    const was = words.value;
    words.value = text;
    words.focus();
    words.select();
    document.execCommand("copy");
    words.value = was;
    if (!typing) words.blur();
  };
  navigator.clipboard?.writeText ? navigator.clipboard.writeText(text).catch(old) : old();
}

// what is on the clipboard (the browser may ask first)
async function look(id) {
  let text = null, picture = null;
  try {
    for (const item of await navigator.clipboard.read()) {
      if (item.types.includes("text/plain")) text ??= await (await item.getType("text/plain")).text();
      if (item.types.includes("image/png")) picture ??= await (await item.getType("image/png")).arrayBuffer();
    }
  } catch { /* not allowed: what was copied here last, then */
    return say({ kept: id });
  }
  ui.postMessage({ picture, words: { looked: id, text } }, picture ? [picture] : []);
}

// ---- files on their way to the server
const up = Object.assign(document.createElement("div"), { id: "up", hidden: true });
document.body.append(up);
let sending = [];
const tell_up = () => {
  const now = sending.filter(s => performance.now() - s.since > 400);
  up.hidden = !now.length;
  up.textContent = now.map(s => `${t("正在上传", "Uploading")} ${s.name}  ${Math.floor(100 * s.done / Math.max(1, s.size))}%`).join("\n");
};
function send(file) {
  return new Promise((done, failed) => {
    const s = { name: file.name, size: file.size, done: 0, since: performance.now() };
    sending.push(s);
    const r = new XMLHttpRequest();
    r.open("PUT", `web/upload?name=${encodeURIComponent(file.name || "file")}`);
    r.setRequestHeader("x-korat", "1");
    r.upload.onprogress = e => { s.done = e.loaded; tell_up(); };
    const end = f => () => { sending = sending.filter(x => x !== s); tell_up(); f(); };
    r.onload = end(() => {
      const v = (() => { try { return JSON.parse(r.responseText); } catch { return {}; } })();
      r.status === 200 ? done(v) : failed(new Error(v.error || `HTTP ${r.status}`));
    });
    r.onerror = end(() => failed(new Error(t("连接断了", "the connection is gone"))));
    r.send(file);
  });
}
async function send_all(files) {
  const sent = [];
  for (const f of files) {
    try { sent.push(await send(f)); } catch (e) { wrong(`${f.name}：${e.message}`); }
  }
  return { files: sent.map(s => s.path), there: sent.map(s => s.line).join("\n") };
}

function pick({ pick: id, endings, many }) {
  const input = Object.assign(document.createElement("input"), { type: "file", multiple: many, accept: endings.map(e => "." + e).join(",") });
  let over = false;
  const end = async files => {
    if (over) return;
    over = true;
    say({ picked: id, ...(files.length ? await send_all(files) : { files: null }) });
  };
  input.onchange = () => end([...input.files]);
  input.addEventListener("cancel", () => end([]));
  input.click();
}

// ---- sounds
const sounds = new Map();
let ticking = 0;
const tick = () => {
  let any = false;
  for (const [id, s] of sounds) {
    if (s.audio.paused) continue;
    any = true;
    env.PLACES[id % env.PLACES.length] = s.audio.currentTime;
  }
  if (!any) { clearInterval(ticking); ticking = 0; }
};
function sound({ sound: id, blob, what, at }) {
  if (blob) {
    const audio = new Audio(URL.createObjectURL(blob));
    audio.onended = () => { env.PLACES[id % env.PLACES.length] = -1 - audio.duration; ui.postMessage({ wake: 1 }); };
    sounds.set(id, { audio });
    return;
  }
  const s = sounds.get(id);
  if (!s) return;
  if (what === 0) s.audio.pause();
  if (what === 1) { s.audio.play().catch(e => { env.PLACES[id % env.PLACES.length] = -1; wrong(e.message); }); ticking ||= setInterval(tick, 30); }
  if (what === 2) s.audio.currentTime = at;
  if (what === 3) s.audio.volume = Math.min(1, Math.max(0, at));
  if (what === 4) { s.audio.pause(); URL.revokeObjectURL(s.audio.src); sounds.delete(id); }
}

// ---------------------------------------------------------------- what the page hears
const dark = matchMedia("(prefers-color-scheme: dark)"), still = matchMedia("(prefers-reduced-motion: reduce)");
dark.onchange = () => event(8, dark.matches ? 1 : 0);
still.onchange = () => event(9, still.matches ? 1 : 0);
const mods = e => (e.shiftKey ? 1 : 0) | (e.ctrlKey ? 2 : 0) | (e.altKey ? 4 : 0) | (e.metaKey ? 8 : 0);

let pixels = null;
const size = () => pixels || [Math.round(innerWidth * devicePixelRatio), Math.round(innerHeight * devicePixelRatio)];
new ResizeObserver(([e]) => {
  const box = e.devicePixelContentBoxSize?.[0];
  pixels = box ? [box.inlineSize, box.blockSize] : null;
  event(5, ...size(), devicePixelRatio);
}).observe(canvas, (() => { try { new ResizeObserver(() => {}).observe(document.body, { box: "device-pixel-content-box" }); return { box: "device-pixel-content-box" }; } catch { return {}; } })());

canvas.tabIndex = -1;
canvas.addEventListener("pointermove", e => event(0, e.clientX, e.clientY, 0, mods(e)));
canvas.addEventListener("pointerleave", e => { if (!e.buttons) event(1, 0, 0, 0, mods(e)); });
canvas.addEventListener("pointerdown", e => {
  // (the keyboard stays where it is: what has it is the app's to say)
  e.preventDefault();
  try { canvas.setPointerCapture(e.pointerId); } catch { /* gone already */ }
  if (document.activeElement !== words) canvas.focus({ preventScroll: true });
  event(2, e.clientX, e.clientY, e.button, mods(e));
});
canvas.addEventListener("mousedown", e => e.preventDefault());
canvas.addEventListener("pointerup", e => event(3, e.clientX, e.clientY, e.button, mods(e)));
canvas.addEventListener("pointercancel", e => event(3, e.clientX, e.clientY, e.button, mods(e)));
addEventListener("contextmenu", e => e.preventDefault());
addEventListener("wheel", e => {
  e.preventDefault();
  // (a window at the back is told of the wheel and not of the pointer: where that is comes with it)
  event(0, e.clientX, e.clientY, 0, mods(e));
  // (a mouse's notches, or a trackpad's pixels: those say three times as much the old way)
  const notches = e.deltaMode === 1 || (e.wheelDeltaY && e.wheelDeltaY !== -3 * e.deltaY) || (!e.deltaY && e.wheelDeltaX && e.wheelDeltaX !== -3 * e.deltaX);
  if (notches) event(4, e.deltaMode === 1 ? -e.deltaX / 3 : (e.wheelDeltaX || 0) / 120, e.deltaMode === 1 ? -e.deltaY / 3 : (e.wheelDeltaY || 0) / 120, 1, mods(e));
  else if (e.ctrlKey && !e.metaKey) event(4, 0, -e.deltaY / 100, 2, mods(e));
  else event(4, -e.deltaX, -e.deltaY, 0, mods(e));
}, { passive: false });
for (const g of ["gesturestart", "gesturechange", "gestureend"]) addEventListener(g, e => e.preventDefault());

// ---- the keyboard
let composing = false, shifted = false;
const NAMED = new Set(["Enter", "Backspace", "Delete", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End", "Escape", "Tab", "PageUp", "PageDown"]);
addEventListener("keydown", e => {
  if (dead || e.isComposing || e.keyCode === 229) return;
  const cmd = mac ? e.metaKey : e.ctrlKey, one = [...e.key].length === 1;
  if (e.code === "Space" && !e.repeat) say({ space: true });
  // (the browser's own: load again, its tools, its zoom, full screen)
  if (/^F\d+$/.test(e.key) || (cmd && (/^[rlqn=+-]$/i.test(e.key) || (e.shiftKey && /^[ijc]$/i.test(e.key) && !mac) || (e.altKey && /^[ijuç∆ˆ]$/i.test(e.key))))) return;
  if (cmd && /^v$/i.test(e.key)) { shifted = e.shiftKey; return; }
  if (NAMED.has(e.key) || cmd || e.altKey || one) say({ key: e.key, code: e.code, mods: mods(e) });
  if (one && !cmd && !e.ctrlKey && document.activeElement !== words) say({ text: e.key });
  if (NAMED.has(e.key) || cmd || (one && document.activeElement !== words)) e.preventDefault();
});
addEventListener("keyup", e => { if (e.code === "Space") say({ space: false }); });
words.addEventListener("compositionstart", () => { composing = true; });
words.addEventListener("compositionupdate", e => say({ composing: e.data || "" }));
words.addEventListener("compositionend", e => {
  composing = false;
  words.value = "";
  say({ composed: e.data || "" });
});
words.addEventListener("input", e => {
  if (composing || e.isComposing) return;
  const text = words.value;
  words.value = "";
  if (text) say({ text });
});
addEventListener("paste", async e => {
  e.preventDefault();
  const files = [...e.clipboardData.files], text = e.clipboardData.getData("text/plain");
  const picture = files.find(f => f.type === "image/png") || files.find(f => f.type.startsWith("image/"));
  if (files.length && !(files.length === 1 && picture)) return drop(files, ...pointer);
  if (picture) {
    const picture_bytes = await picture.arrayBuffer();
    ui.postMessage({ picture: picture_bytes, words: { pasted: { text: null }, shift: shifted } }, [picture_bytes]);
  } else say({ pasted: { text }, shift: shifted });
  shifted = false;
});

// ---- files dragged in
let pointer = [0, 0];
addEventListener("pointermove", e => { pointer = [e.clientX, e.clientY]; });
const carries = e => [...(e.dataTransfer?.types || [])].includes("Files");
async function drop(files, x, y) {
  const { files: dropped, there } = await send_all(files);
  if (dropped.length) say({ dropped, there, x, y });
}
addEventListener("dragover", e => { if (carries(e)) { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; event(10, e.clientX, e.clientY, 1); } });
addEventListener("dragleave", e => { if (carries(e) && !e.relatedTarget) event(10, 0, 0, 0); });
addEventListener("drop", e => {
  if (!carries(e)) return;
  e.preventDefault();
  event(10, 0, 0, 0);
  drop([...e.dataTransfer.files], e.clientX, e.clientY);
});

document.addEventListener("visibilitychange", () => event(6, document.hidden ? 1 : 0));
addEventListener("focus", () => event(7, 1));
addEventListener("blur", () => event(7, 0));
// (a change is on its way for a moment after it was made)
// (a proxy answers for a server that is away: not before that is there itself)
async function back() {
  const r = await fetch("", { method: "HEAD", cache: "no-store" }).catch(() => null);
  r?.ok ? afresh() : setTimeout(back, 2000);
}
const saving = () => env && Atomics.load(env.SAVES, 0) > 0;
addEventListener("beforeunload", e => { if (sending.length || saving()) e.preventDefault(); });
async function afresh() {
  for (let i = 0; saving() && i < 200; i++) await new Promise(r => setTimeout(r, 50));
  location.reload();
}

start().catch(e => { console.error(e); stop(t("打不开：", "Cannot open: ") + e.message); });
