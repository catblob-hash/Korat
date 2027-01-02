// The app's wasm in a worker: every thread of it is one, all on one memory. What Rust's standard library asks of a system is answered
// here; files by the app's own half (src/web/disk.rs), which keeps them on the server.

const text = new TextDecoder(), utf8 = new TextEncoder();
const [BADF, INVAL, NOSYS] = [8, 28, 52];

export class Died extends Error {}

// `env`: `vars` (what Rust sees as the environment), `began` (when the clock started), and numbers all threads share (THREADS, SOUNDS, SAVES, PLACES).
// `post`: to the page. `gl`: what draws, in the one thread that does.
export function system(memory, env, post, gl) {
  let x; // what the app gives out
  const u8 = () => new Uint8Array(memory.buffer), view = () => new DataView(memory.buffer);
  const words = (ptr, len) => text.decode(u8().slice(ptr, ptr + len));
  const list = Object.entries(env.vars).map(([k, v]) => utf8.encode(`${k}=${v}\0`));
  const nap = new Int32Array(new SharedArrayBuffer(4));
  const line = ["", ""];
  const print = (fd, s) => {
    const all = (line[fd - 1] + s).split("\n");
    line[fd - 1] = all.pop();
    for (const l of all) (fd === 2 ? console.warn : console.log)(l);
  };
  // each piece of memory of a read or a write in its turn
  const pieces = (iovs, n, each) => {
    let all = 0;
    for (let i = 0; i < n; i++) {
      const v = view(), ptr = v.getUint32(iovs + i * 8, true), len = v.getUint32(iovs + i * 8 + 4, true);
      if (!len) continue;
      const [e, done] = each(ptr, len);
      if (e) return [e, all];
      all += done;
      if (done < len) break;
    }
    return [0, all];
  };
  // (room for a number of the calls below, one a thread)
  let spare = 0;
  const number = () => spare ||= x.web_room(16);
  const read = (fd, iovs, n, from, to) => {
    if (fd === 0) { view().setUint32(to, 0, true); return 0; }
    let at = from;
    const [e, all] = pieces(iovs, n, (ptr, len) => {
      const got = number(), e = x.fs_read(fd, ptr, len, at, got);
      const k = e ? 0 : view().getUint32(got, true);
      if (at >= 0n) at += BigInt(k);
      return [e, k];
    });
    view().setUint32(to, all, true);
    return e;
  };
  const write = (fd, iovs, n, from, to) => {
    let at = from;
    const [e, all] = pieces(iovs, n, (ptr, len) => {
      if (fd === 1 || fd === 2) { print(fd, words(ptr, len)); return [0, len]; }
      const e = x.fs_write(fd, ptr, len, at);
      if (at >= 0n) at += BigInt(len);
      return [e, len];
    });
    view().setUint32(to, all, true);
    return e;
  };

  const wasi = {
    args_sizes_get(n, size) { view().setUint32(n, 0, true); view().setUint32(size, 0, true); return 0; },
    args_get: () => 0,
    environ_sizes_get(n, size) { view().setUint32(n, list.length, true); view().setUint32(size, list.reduce((s, e) => s + e.length, 0), true); return 0; },
    environ_get(at, buf) {
      for (const e of list) { view().setUint32(at, buf, true); at += 4; u8().set(e, buf); buf += e.length; }
      return 0;
    },
    clock_res_get(_, to) { view().setBigUint64(to, 1000n, true); return 0; },
    clock_time_get(id, _, to) {
      // (every thread's the same: each worker's own clock starts with it)
      const ms = performance.timeOrigin + performance.now();
      view().setBigUint64(to, BigInt(Math.round((id === 1 ? ms - env.began : ms) * 1e3)) * 1000n, true);
      return 0;
    },
    random_get(ptr, len) {
      for (let at = 0; at < len; at += 65536) u8().set(crypto.getRandomValues(new Uint8Array(Math.min(65536, len - at))), ptr + at);
      return 0;
    },
    sched_yield: () => 0,
    proc_exit(code) { throw new Died("exit " + code); },
    // (only ever a sleep)
    poll_oneoff(subs, events, n, to) {
      let wait = Infinity;
      for (let i = 0; i < n; i++) {
        const at = subs + i * 48, v = view();
        if (v.getUint8(at + 8) !== 0) return NOSYS;
        const t = Number(v.getBigUint64(at + 24, true)) / 1e6, until = v.getUint16(at + 40, true) & 1;
        wait = Math.min(wait, until ? t - (performance.timeOrigin + performance.now() - (v.getUint32(at + 16, true) === 1 ? env.began : 0)) : t);
      }
      if (wait > 0) Atomics.wait(nap, 0, 0, wait);
      for (let i = 0; i < n; i++) {
        u8().fill(0, events + i * 32, events + i * 32 + 32);
        u8().copyWithin(events + i * 32, subs + i * 48, subs + i * 48 + 8);
      }
      view().setUint32(to, n, true);
      return 0;
    },
    fd_prestat_get(fd, to) { if (fd !== 3) return BADF; view().setUint32(to, 0, true); view().setUint32(to + 4, 1, true); return 0; },
    fd_prestat_dir_name(fd, ptr, len) { if (fd !== 3) return BADF; if (len) u8()[ptr] = 47; return 0; },
    fd_fdstat_get(fd, to) {
      const kind = fd < 3 ? 2 : fd === 3 ? 3 : x.fs_kind(fd);
      if (!kind) return BADF;
      u8().fill(0, to, to + 24);
      view().setUint8(to, kind);
      view().setBigUint64(to + 8, 0x1fffffffn, true);
      view().setBigUint64(to + 16, 0x1fffffffn, true);
      return 0;
    },
    fd_fdstat_set_flags: () => 0,
    fd_fdstat_set_rights: () => 0,
    fd_filestat_get: (fd, to) => x.fs_fd_stat(fd, to),
    fd_filestat_set_size: (fd, size) => x.fs_resize(fd, size),
    fd_filestat_set_times: () => 0,
    fd_read: (fd, iovs, n, to) => read(fd, iovs, n, -1n, to),
    fd_pread: (fd, iovs, n, at, to) => read(fd, iovs, n, at, to),
    fd_write: (fd, iovs, n, to) => write(fd, iovs, n, -1n, to),
    fd_pwrite: (fd, iovs, n, at, to) => write(fd, iovs, n, at, to),
    fd_seek: (fd, by, whence, to) => x.fs_seek(fd, by, whence, to),
    fd_tell: (fd, to) => x.fs_seek(fd, 0n, 1, to),
    fd_close: fd => x.fs_close(fd),
    fd_sync: fd => x.fs_sync(fd),
    fd_datasync: fd => x.fs_sync(fd),
    fd_advise: () => 0,
    fd_allocate: () => 0,
    fd_renumber: () => NOSYS,
    fd_readdir: (fd, buf, len, cookie, used) => x.fs_read_dir(fd, buf, len, cookie, used),
    path_open: (dir, look, ptr, len, how, rights, more, flags, to) => x.fs_path_open(dir, look, ptr, len, how, rights, more, flags, to),
    path_filestat_get: (dir, _, ptr, len, to) => x.fs_path_stat(dir, ptr, len, to),
    path_filestat_set_times: () => 0,
    path_create_directory: (dir, ptr, len) => x.fs_change(0, dir, ptr, len),
    path_remove_directory: (dir, ptr, len) => x.fs_change(1, dir, ptr, len),
    path_unlink_file: (dir, ptr, len) => x.fs_change(2, dir, ptr, len),
    path_rename: (dir, ptr, len, to, to_ptr, to_len) => x.fs_rename(dir, ptr, len, to, to_ptr, to_len),
    path_link: () => x.fs_no(),
    path_symlink: () => x.fs_no(),
    path_readlink: () => INVAL,
    sock_accept: () => NOSYS, sock_recv: () => NOSYS, sock_send: () => NOSYS, sock_shutdown: () => NOSYS,
  };

  let got = null;
  const page = {
    wake: () => post({ wake: 1 }),
    // (a worker may wait for an answer; the page itself never does)
    ask(head, head_len, body, body_len, sizes) {
      const [method, url, ...headers] = words(head, head_len).split("\n");
      const r = new XMLHttpRequest();
      let status = 0;
      got = { head: "", body: new Uint8Array(0) };
      try {
        r.open(method, url, false);
        r.responseType = "arraybuffer";
        for (const h of headers.filter(Boolean)) { const at = h.indexOf(":"); r.setRequestHeader(h.slice(0, at), h.slice(at + 1).trim()); }
        r.send(body_len ? u8().slice(body, body + body_len) : null);
        status = r.status;
        got = { head: r.getAllResponseHeaders(), body: new Uint8Array(r.response || 0) };
      } catch { status = 0; }
      got.head = utf8.encode(got.head);
      if (status === 401) post({ out: 1 });
      view().setUint32(sizes, got.head.length, true);
      view().setUint32(sizes + 4, got.body.length, true);
      return status;
    },
    answer(head, body) { u8().set(got.head, head); u8().set(got.body, body); got = null; },
    tell: (ptr, len) => post({ tell: words(ptr, len) }),
    save: (name, name_len, ptr, len) => post({ save: words(name, name_len), blob: new Blob([u8().slice(ptr, ptr + len)]) }),
    copy_png: (ptr, len) => post({ copy_png: new Blob([u8().slice(ptr, ptr + len)], { type: "image/png" }) }),
    saving: by => { Atomics.add(env.SAVES, 0, by); },
    // (sounds are the page's: how far each is, is written where every thread can read it)
    sound_new(ptr, len) {
      const id = Atomics.add(env.SOUNDS, 0, 1) + 1;
      post({ sound: id, blob: new Blob([u8().slice(ptr, ptr + len)], { type: "audio/wav" }) });
      env.PLACES[id % env.PLACES.length] = -1;
      return id;
    },
    sound_do(id, what, at) {
      const now = env.PLACES[id % env.PLACES.length], place = now < 0 ? -1 - now : now;
      if (what === 0) env.PLACES[id % env.PLACES.length] = -1 - place;
      if (what === 1) env.PLACES[id % env.PLACES.length] = place;
      if (what === 2) env.PLACES[id % env.PLACES.length] = now < 0 ? -1 - at : at;
      post({ sound: id, what, at });
    },
    sound_at: id => env.PLACES[id % env.PLACES.length],
  };

  const nothing = name => () => { throw new Error("only the thread with the canvas draws: " + name); };
  const imports = module => {
    const drawn = Object.fromEntries(WebAssembly.Module.imports(module).filter(i => i.module === "gl").map(i => [i.name, gl ? (...a) => gl[i.name](...a) : nothing(i.name)]));
    return {
      env: { memory },
      wasi_snapshot_preview1: wasi,
      wasi: {
        "thread-spawn"(arg) {
          const id = Atomics.add(env.THREADS, 0, 1) + 1;
          post({ thread: id, arg });
          return id;
        },
      },
      page,
      gl: drawn,
    };
  };
  return {
    async load(module) { x = (await WebAssembly.instantiate(module, imports(module))).exports; return x; },
    // hands the app bytes: a pointer it owns from then on
    give(bytes) { const ptr = x.web_room(bytes.length); u8().set(bytes, ptr); return ptr; },
    say(what) { const b = utf8.encode(JSON.stringify(what)); x.web_said(this.give(b), b.length); },
  };
}
