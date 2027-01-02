// A thread of the app. It stays for the next one when it is done.
import { system, Died } from "./wasi.js";

onmessage = async ({ data: { module, memory, env, id, arg } }) => {
  try {
    const x = await system(memory, env, m => postMessage(m)).load(module);
    x.wasi_thread_start(id, arg);
  } catch (e) {
    if (!(e instanceof Died)) { postMessage({ died: String(e && e.stack || e) }); return; }
  }
  postMessage({ done: id });
};
