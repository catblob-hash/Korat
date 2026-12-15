"""Run an H3 image engine job and cancel it right after sampling step k, for h3_dit_ref.py.

usage: h3_stop_after.py <engine> <job.json> <out_dir> [step=0] [precision.<key>=<value> ...]
The engine rewrites its per-block residual dumps (h3_x_l*.f32) at every step, so a full run leaves the last step's.
Cancelling during step k (the cancel is sent on the "sampling" stage event for k = 0, on the "step" event k otherwise;
the engine checks it after each step) leaves step k's dumps in <out_dir> (KORAT_DUMP_DIR), plus h3_noise/h3_txt/h3_v0.
The engine is deterministic, so the step-k run follows the same trajectory as a full run of the same job.
"""
import json
import os
import subprocess
import sys

eng, jobp, out = sys.argv[1:4]
job = json.load(open(jobp))
stop = 0
for a in sys.argv[4:]:
    k, v = a.split("=", 1)
    if k == "step":
        stop = int(v)
    else:
        job["precision"][k.split(".", 1)[1]] = v
job["output"] = f"{out}/out.rgba"
os.makedirs(out, exist_ok=True)
json.dump(job, open(f"{out}/job.json", "w"))
env = dict(os.environ, KORAT_DUMP_DIR=os.path.abspath(out))
p = subprocess.Popen([eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(f"{out}/engine.log", "w"),
                     text=True, env=env)
p.stdin.write(json.dumps(job) + "\n")
p.stdin.flush()
for line in p.stdout:
    try:
        ev = json.loads(line)
    except ValueError:
        continue
    e = ev.get("event")
    if (stop == 0 and e == "stage" and ev.get("stage") == "sampling") or (e == "step" and ev.get("step") == stop):
        p.stdin.write(json.dumps({"cmd": "cancel", "target": job["id"]}) + "\n")
        p.stdin.flush()
    if e in ("step", "cancelled", "done", "error"):
        print(json.dumps(ev)[:300], flush=True)
    if e in ("cancelled", "done", "error"):
        break
p.stdin.close()
p.wait()
