// Draws the frames the app makes (crates/fluent/src/gpu/web.rs) with WebGL 2. One thread has the canvas and calls all of this.

const RECT = 80, GLYPH = 32, IMAGE = 80;
const PROGRAMS = ["rect", "glyph", "image", "mica"];
// (at, how many, type, 0 a float, 1 a byte as a share, 2 a whole number)
const LAYOUTS = [
  [RECT, g => [[0, 4, g.FLOAT, 0], [16, 4, g.FLOAT, 0], [32, 4, g.FLOAT, 0], [48, 4, g.UNSIGNED_BYTE, 1], [52, 4, g.UNSIGNED_BYTE, 1], [56, 4, g.UNSIGNED_BYTE, 1], [60, 4, g.UNSIGNED_BYTE, 1], [64, 4, g.FLOAT, 0]]],
  [GLYPH, g => [[0, 2, g.FLOAT, 0], [8, 4, g.UNSIGNED_SHORT, 2], [16, 4, g.UNSIGNED_BYTE, 1], [20, 4, g.SHORT, 2], [28, 1, g.UNSIGNED_INT, 2]]],
  [IMAGE, g => [[0, 4, g.FLOAT, 0], [16, 4, g.FLOAT, 0], [32, 4, g.FLOAT, 0], [48, 4, g.FLOAT, 0], [64, 4, g.FLOAT, 0]]],
];
const [RECTS, GLYPHS, ONE_IMAGE, GROUND, STILL] = [0, 1, 2, 3, 4];

export function painter(canvas, memory, lost) {
  let g, sources, programs, arrays, buffer, room, uniforms, mask, color, images = new Map(), still = null, staging = new Uint8Array(1 << 16);
  // (WebGL does not read shared memory everywhere)
  const copy = (ptr, len) => {
    if (staging.length < len) staging = new Uint8Array(Math.max(len, staging.length * 2));
    staging.set(new Uint8Array(memory.buffer, ptr, len));
    return staging.subarray(0, len);
  };
  const texture = (w, h, inner, format, linear, data) => {
    const t = g.createTexture();
    g.activeTexture(g.TEXTURE3);
    g.bindTexture(g.TEXTURE_2D, t);
    const how = linear ? g.LINEAR : g.NEAREST;
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, how);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MAG_FILTER, how);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE);
    g.texStorage2D(g.TEXTURE_2D, 1, inner, w, h);
    if (data) g.texSubImage2D(g.TEXTURE_2D, 0, 0, 0, w, h, format, g.UNSIGNED_BYTE, data);
    return { t, w, h };
  };
  const program = ([vs, fs]) => {
    const p = g.createProgram();
    for (const [kind, text] of [[g.VERTEX_SHADER, vs], [g.FRAGMENT_SHADER, fs]]) {
      const s = g.createShader(kind);
      g.shaderSource(s, text);
      g.compileShader(s);
      g.attachShader(p, s);
      p.shaders = [...(p.shaders || []), s];
    }
    g.linkProgram(p);
    return p;
  };
  const start = () => {
    g = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, stencil: false, premultipliedAlpha: true, preserveDrawingBuffer: false, powerPreference: "low-power" });
    if (!g) throw new Error("no WebGL 2");
    programs = PROGRAMS.map(name => program(sources[name]));
    programs.forEach((p, i) => {
      if (!g.getProgramParameter(p, g.LINK_STATUS)) throw new Error(PROGRAMS[i] + ": " + p.shaders.map(s => g.getShaderInfoLog(s)).join(" ") + g.getProgramInfoLog(p));
      const block = g.getUniformBlockIndex(p, "Globals_");
      if (block !== g.INVALID_INDEX) g.uniformBlockBinding(p, block, 0);
      g.useProgram(p);
      ["mask_atlas", "color_atlas", "image_tex"].forEach((name, unit) => {
        const at = g.getUniformLocation(p, name);
        if (at) g.uniform1i(at, unit);
      });
    });
    uniforms = g.createBuffer();
    g.bindBufferBase(g.UNIFORM_BUFFER, 0, uniforms);
    g.bufferData(g.UNIFORM_BUFFER, 64, g.DYNAMIC_DRAW);
    buffer = g.createBuffer();
    room = 0;
    arrays = LAYOUTS.map(([stride, of]) => {
      const a = g.createVertexArray();
      g.bindVertexArray(a);
      of(g).forEach((_, i) => { g.enableVertexAttribArray(i); g.vertexAttribDivisor(i, 1); });
      return { a, stride, of: of(g) };
    });
    arrays.push({ a: g.createVertexArray() });
    g.pixelStorei(g.UNPACK_ALIGNMENT, 1);
    g.disable(g.DEPTH_TEST);
    g.blendFunc(g.ONE, g.ONE_MINUS_SRC_ALPHA);
    [mask, color] = [null, null];
  };
  canvas.addEventListener("webglcontextlost", e => { e.preventDefault(); lost(); });

  const point = (kind, at) => {
    const { a, stride, of } = arrays[kind];
    g.bindVertexArray(a);
    g.bindBuffer(g.ARRAY_BUFFER, buffer);
    of.forEach(([off, n, type, how], i) => how === 2 ? g.vertexAttribIPointer(i, n, type, stride, at + off) : g.vertexAttribPointer(i, n, type, how === 1, stride, at + off));
  };

  return {
    start(ptr, len) {
      sources = JSON.parse(new TextDecoder().decode(new Uint8Array(memory.buffer, ptr, len).slice()));
      start();
    },
    atlas(which, side, x, y, w, h, data, row) {
      const bpp = which ? 4 : 1, format = which ? g.RGBA : g.RED;
      let a = which ? color : mask;
      if (!a || a.w !== side) {
        if (a) g.deleteTexture(a.t);
        a = texture(side, side, which ? g.RGBA8 : g.R8, format, false);
        if (which) color = a; else mask = a;
      }
      g.activeTexture(g.TEXTURE3);
      g.bindTexture(g.TEXTURE_2D, a.t);
      // (its rows closed up: only what is new goes)
      const line = w * bpp;
      if (staging.length < line * h) staging = new Uint8Array(line * h * 2);
      const from = new Uint8Array(memory.buffer);
      for (let i = 0; i < h; i++) staging.set(from.subarray(data + i * row, data + i * row + line), i * line);
      g.texSubImage2D(g.TEXTURE_2D, 0, x, y, w, h, format, g.UNSIGNED_BYTE, staging.subarray(0, line * h));
    },
    image(id, w, h, data) {
      images.set(id >>> 0, texture(w, h, g.RGBA8, g.RGBA, true, data ? copy(data, w * h * 4) : null));
    },
    image_write(id, x, y, w, h, data) {
      const i = images.get(id >>> 0);
      if (!i) return;
      g.activeTexture(g.TEXTURE3);
      g.bindTexture(g.TEXTURE_2D, i.t);
      g.texSubImage2D(g.TEXTURE_2D, 0, x, y, w, h, g.RGBA, g.UNSIGNED_BYTE, copy(data, w * h * 4));
    },
    image_free(id) {
      const i = images.get(id >>> 0);
      if (i) g.deleteTexture(i.t);
      images.delete(id >>> 0);
    },
    still_free() {
      if (still) { g.deleteTexture(still.t); g.deleteFramebuffer(still.f); }
      still = null;
    },
    frame(globals, data, len, draws, count, w, h, into) {
      if (into) {
        this.still_free();
        still = texture(w, h, g.RGBA8, g.RGBA, true);
        still.f = g.createFramebuffer();
        g.bindFramebuffer(g.FRAMEBUFFER, still.f);
        g.framebufferTexture2D(g.FRAMEBUFFER, g.COLOR_ATTACHMENT0, g.TEXTURE_2D, still.t, 0);
      } else {
        g.bindFramebuffer(g.FRAMEBUFFER, null);
        if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      }
      g.viewport(0, 0, w, h);
      g.clearColor(0, 0, 0, 1);
      g.clear(g.COLOR_BUFFER_BIT);
      g.bindBuffer(g.UNIFORM_BUFFER, uniforms);
      g.bufferSubData(g.UNIFORM_BUFFER, 0, copy(globals, 64));
      g.bindBuffer(g.ARRAY_BUFFER, buffer);
      if (len > room) room = Math.max(len * 2, 1 << 17);
      // (a new one each time: the last may still be drawn from)
      g.bufferData(g.ARRAY_BUFFER, Math.max(room, 1), g.STREAM_DRAW);
      if (len) g.bufferSubData(g.ARRAY_BUFFER, 0, copy(data, len));
      [mask, color].forEach((a, unit) => { g.activeTexture(g.TEXTURE0 + unit); g.bindTexture(g.TEXTURE_2D, a ? a.t : null); });
      g.activeTexture(g.TEXTURE2);
      const list = new Uint32Array(memory.buffer, draws, count * 4);
      let now = -1;
      for (let i = 0; i < count; i++) {
        const [kind, at, n, id] = [list[i * 4], list[i * 4 + 1], list[i * 4 + 2], list[i * 4 + 3]];
        const as = kind === STILL ? ONE_IMAGE : kind;
        if (as !== now) {
          now = as;
          g.useProgram(programs[as]);
          if (as === GROUND) { g.disable(g.BLEND); g.bindVertexArray(arrays[3].a); } else g.enable(g.BLEND);
        }
        if (kind === GROUND) { g.drawArrays(g.TRIANGLES, 0, 3); continue; }
        if (as === ONE_IMAGE) {
          const image = kind === STILL ? still : images.get(id);
          if (!image) continue;
          g.bindTexture(g.TEXTURE_2D, image.t);
        }
        point(as, at);
        g.drawArraysInstanced(g.TRIANGLE_STRIP, 0, 4, n);
      }
      g.bindVertexArray(null);
    },
  };
}
