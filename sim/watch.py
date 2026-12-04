"""Live training dashboard: metrics chart + a video of the latest policy.
Usage:  python watch.py --run mjx_selfright --port 8765   ->  http://localhost:8765

A background thread watches runs/<run>/latest.pkl. Every time training writes a
new checkpoint it runs that policy in the CPU MuJoCo model (full servo/IMU model,
random start, a knock at t = 3 s) and renders runs/<run>/latest.mp4."""
import argparse
import http.server
import json
import os
import pickle
import subprocess
import threading
import time

os.environ.setdefault("MUJOCO_GL", "glfw")      # EGL is not available on this machine

import policy_np  # noqa: E402
from env import SelfRightEnv  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
STATUS = {"video_step": None, "rendering": False, "rendered_at": None, "episodes": []}


def render_latest(run_dir, episodes=3):
    src = os.path.join(run_dir, "latest.pkl")
    step = pickle.load(open(src, "rb"))["step"]
    P = policy_np.load(src)
    env = SelfRightEnv()
    tmp = os.path.join(run_dir, "latest.tmp.mp4")
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", "640x480", "-r", "50", "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", tmp],
                          stdin=subprocess.PIPE)
    results = []
    for ep in range(episodes):
        o, _ = env.reset(seed=500 + ep)          # same starts every time: easy to compare
        env.push_at = 150
        for _ in range(env.max_steps):
            o, r, te, tr, info = env.step(policy_np.forward(P, o))
            ff.stdin.write(env.render().tobytes())
        results.append(bool(info["success"]))
    ff.stdin.close(); ff.wait()
    os.replace(tmp, os.path.join(run_dir, "latest.mp4"))
    return step, results


def renderer(run_dir):
    last = None
    while True:
        src = os.path.join(run_dir, "latest.pkl")
        m = os.path.getmtime(src) if os.path.exists(src) else None
        if m and m != last:
            last = m
            STATUS["rendering"] = True
            try:
                step, res = render_latest(run_dir)
                STATUS.update(video_step=step, rendered_at=time.time(), episodes=res)
            except Exception as e:                # keep the dashboard alive
                print("render failed:", e, flush=True)
            STATUS["rendering"] = False
        time.sleep(3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="mjx_selfright")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    run_dir = os.path.join(HERE, "runs", a.run)
    os.makedirs(run_dir, exist_ok=True)
    threading.Thread(target=renderer, args=(run_dir,), daemon=True).start()

    files = {"/": (os.path.join(HERE, "dashboard.html"), "text/html; charset=utf-8"),
             "/metrics.csv": (os.path.join(run_dir, "metrics.csv"), "text/csv"),
             "/latest.mp4": (os.path.join(run_dir, "latest.mp4"), "video/mp4")}

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/status.json":
                body, ctype = json.dumps(STATUS).encode(), "application/json"
            elif path in files and os.path.exists(files[path][0]):
                body, ctype = open(files[path][0], "rb").read(), files[path][1]
            else:
                self.send_error(404); return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    print(f"dashboard: http://localhost:{a.port}", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
