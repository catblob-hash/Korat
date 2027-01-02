// The app's main thread: it has the canvas, and hears of everything (src/web/shell.rs).
import { system } from "./wasi.js";
import { painter } from "./gl.js";

let app, x, drawing = false, timer = 0;
const post = m => postMessage(m);

const die = e => { x = null; post({ died: String(e && e.stack || e) }); };
const guard = f => (...a) => { if (!x) return; try { return f(...a); } catch (e) { die(e); } };

// a frame when one is due: at the next refresh, or in so many milliseconds
const frame = guard(() => {
  drawing = false;
  plan(x.web_frame());
});
const plan = wait => {
  clearTimeout(timer);
  if (wait < 0 || drawing) return;
  if (wait === 0) { drawing = true; requestAnimationFrame(frame); return; }
  timer = setTimeout(() => plan(0), wait);
};
const soon = () => { if (!drawing) { drawing = true; requestAnimationFrame(frame); } };

const hold = ([path, bytes]) => {
  const [p, b] = [new TextEncoder().encode(path), new Uint8Array(bytes)];
  x.web_hold(app.give(p), p.length, app.give(b), b.length);
};

let hidden = false;
const heard = guard(m => {
  if (m.wake) { if (hidden) x.web_frame(); else soon(); return; }
  if (m.event) { if (m.event[0] === 6) hidden = m.event[1] > 0; x.web_event(...m.event); soon(); return; }
  if (m.font) { hold(m.font); soon(); return; }
  if (m.picture) { const b = new Uint8Array(m.picture); x.web_picture(app.give(b), b.length); }
  if (m.words) { app.say(m.words); if (hidden) x.web_frame(); else soon(); }
});

onmessage = async ({ data: m }) => {
  if (!m.module) return heard(m);
  try {
    app = system(m.memory, m.env, post, painter(m.canvas, m.memory, () => post({ died: "the graphics card's context is gone" })));
    const it = await app.load(m.module);
    it._initialize?.();
    x = it;
    m.fonts.forEach(hold);
    const start = new TextEncoder().encode(JSON.stringify(m.start));
    it.web_start(app.give(start), start.length);
    post({ started: 1 });
    soon();
  } catch (e) { die(e); }
};
