"""Manage the local autosem process without changing platform services."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime/deployment"
CONFIG = RUNTIME / "config.json"
STATE = RUNTIME / "service.json"
LOG = RUNTIME / "server.log"


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def save_state(state):
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(STATE)


def owned(state):
    try:
        proc = Path(f"/proc/{state['pid']}")
        fields = (proc / "stat").read_text().rsplit(") ", 1)[1].split()
        command = (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        return (fields[0] != "Z" and fields[19] == state["start_ticks"]
                and (proc / "cwd").resolve() == ROOT
                and [part.decode() for part in command] == state["command"])
    except (OSError, KeyError, IndexError):
        return False


def health(config):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        url = f"http://{config['host']}:{config['port']}/api/status"
        with opener.open(url, timeout=2) as response:
            result = json.load(response)
        expected = read_json(ROOT / "weights/manifest.json")["sha256"]
        if (not result.get("checkpoint_available") or result.get("checkpoint_sha256") != expected
                or result.get("default_model_id") != "finetuned_v2"
                or set(result.get("models", {})) != {"finetuned_v2"}):
            return None
        return result
    except (OSError, ValueError):
        return None


def report(state, config):
    running = owned(state)
    active = state.get("config", config) if running else config
    print(json.dumps({**state, "running": running,
                      "local_url": f"http://{active['host']}:{active['port']}/",
                      "health": health(active) if running else None,
                      "log": str(LOG)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "stop", "status"])
    parser.add_argument("--device")
    args = parser.parse_args()
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME / "service.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        settings = read_json(CONFIG)
        config = {key: settings.get(key, default) for key, default in
                  {"host": "127.0.0.1", "port": 8787, "device": "cpu"}.items()}
        if args.device is not None:
            config["device"] = args.device
        state = read_json(STATE)
        if args.action == "status":
            report(state, config)
            return
        if args.action == "stop":
            if owned(state):
                os.kill(state["pid"], signal.SIGTERM)
                for _ in range(150):
                    if not owned(state):
                        break
                    time.sleep(.1)
                if owned(state):
                    raise SystemExit(f"Server is still stopping; inspect {LOG} and retry.")
            state.pop("pid", None)
            state["stopped_at"] = time.time()
            save_state(state)
            report(state, config)
            return
        if owned(state):
            if state["config"] != config:
                raise SystemExit("Server is running with different settings; stop it before starting again.")
            report(state, config)
            return
        manifest = read_json(ROOT / "weights/manifest.json")
        checkpoint = ROOT / "weights" / manifest["filename"]
        if not checkpoint.is_file() or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != manifest["sha256"]:
            raise SystemExit(f"Missing or invalid checkpoint: {checkpoint}")
        if config["host"] != "127.0.0.1":
            raise SystemExit("This service manager requires host 127.0.0.1; use SSH port forwarding.")
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((config["host"], config["port"]))
            except OSError as exc:
                raise SystemExit(f"Port {config['port']} is unavailable; no process was stopped: {exc}")
        env = dict(os.environ, SEM_DEVICE=config["device"], SEM_PROJECT_DIR=str(ROOT), PYTHONUNBUFFERED="1")
        command = [sys.executable, str(ROOT / "scripts/serve.py"),
                   "--host", config["host"], "--port", str(config["port"])]
        with LOG.open("a") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, env=env)
        fields = Path(f"/proc/{process.pid}/stat").read_text().rsplit(") ", 1)[1].split()
        state = {"pid": process.pid, "start_ticks": fields[19], "command": command,
                 "config": config, "started_at": time.time()}
        save_state(state)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise SystemExit(f"Server exited with code {process.returncode}; inspect {LOG}")
            if health(config):
                temporary = CONFIG.with_suffix(".tmp")
                temporary.write_text(json.dumps(config, indent=2) + "\n")
                temporary.replace(CONFIG)
                report(state, config)
                return
            time.sleep(.25)
        raise SystemExit(f"Server is still starting; inspect {LOG} or run status.")


if __name__ == "__main__":
    main()
