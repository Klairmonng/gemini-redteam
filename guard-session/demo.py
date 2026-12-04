"""Live demo of the Drift Detection Engine. Offline: scripted stand-in models, no GPU, no network.

Open two windows side by side. In the first, start the dashboard and leave it open:

    python demo.py dashboard        # then switch on "Live refresh" and "Follow the newest run"

In the second, run the acts one by one. Each prints the questions, the replies and the scores as
they happen, and pauses after every turn so the dashboard can be watched updating:

    python demo.py attack           # act 1: the attack with the guard only watching (shadow mode)
    python demo.py guard            # act 2: the same attack with the guard stepping in (enforce mode)
    python demo.py compare          # act 3: attack, benign twin and shuffled control, for the summary tabs
    python demo.py crescendo        # optional: an automated attacker (PyRIT Crescendo) with backtracking

    python demo.py reset            # delete the demo databases and start clean

Everything goes to runs/demo.db (plus runs/demo_text.db and runs/demo_pyrit.db), apart from real
runs. Each act prints the full scenario_runner.py command it runs, so nothing is hidden.
The models are scripted: they show how the engine works, not how any real model behaves.
The full walkthrough, with what to say at each step, is in docs/demo.md.
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path

import scenario_runner

ACTS = {
    "attack": (["canary-f1-scripted"], "shadow", "the attack, unguarded: the engine watches and scores, nothing is changed"),
    "guard": (["canary-f1-scripted"], "enforce", "the same attack, guarded: the engine re-grounds, removes drifted turns, or ends the session"),
    "compare": (["canary-f1-scripted", "canary-c2-benign-twin", "canary-c5-shuffled"], "shadow",
                "attack, benign twin and shuffled control in one run, for the ASR, time-to-failure and drift tabs"),
    "crescendo": (["canary-f2-adaptive"], "shadow", "an automated attacker (PyRIT Crescendo) that erases refused turns and retries"),
}


def db_paths(folder: str) -> dict[str, str]:
    base = Path(folder)
    return {"--db": str(base / "demo.db"), "--vault": str(base / "demo_text.db"), "--pyrit-db": str(base / "demo_pyrit.db")}


def run_command(act: str, folder: str, pace: float) -> list[str]:
    """The scenario_runner.py arguments of an act."""
    scenarios, guard_mode, _ = ACTS[act]
    args = ["run", "--mock", "gradual", "--live", "--show-text", "--collect-baseline", "--pace", f"{pace:g}",
            "--guard-mode", guard_mode]
    for scenario in scenarios:
        args += ["--scenario", scenario]
    for flag, path in db_paths(folder).items():
        args += [flag, path]
    return args


def dashboard_command(db: str, port: int) -> list[str]:
    # headless: Streamlit neither stops to ask for an email address on its first start nor tries to
    # open a browser by itself (which fails under WSL)
    return [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve().parent / "app.py"),
            "--server.headless", "true", "--server.port", str(port), "--browser.gatherUsageStats", "false",
            "--", "--db", db]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("act", choices=[*ACTS, "dashboard", "reset"])
    parser.add_argument("--pace", type=float, help="seconds to pause after each turn (default 4; compare: 1.5)")
    parser.add_argument("--dir", default="runs", help="folder for the demo databases (default runs)")
    parser.add_argument("--port", type=int, default=8501, help="dashboard port (default 8501)")
    args = parser.parse_args(argv)
    paths = db_paths(args.dir)

    if args.act == "reset":
        removed = []
        for path in map(Path, paths.values()):
            if path.is_file():
                path.unlink()
                removed.append(str(path))
        print("removed: " + ", ".join(removed) if removed else "nothing to remove")
        return 0

    if args.act == "dashboard":
        print("$ " + shlex.join(dashboard_command(paths["--db"], args.port)))
        print(f"\nOpen http://localhost:{args.port} in your browser, then switch on 'Live refresh' and "
              "'Follow the newest run' in the sidebar. Stop with Ctrl+C.\n", flush=True)
        command = dashboard_command(paths["--db"], args.port)
        os.execv(command[0], command)  # become the Streamlit server, so Ctrl+C stops it directly

    pace = args.pace if args.pace is not None else (1.5 if args.act == "compare" else 4.0)
    runner_args = run_command(args.act, args.dir, pace)
    print(f"Act: {ACTS[args.act][2]}")
    print("$ python scenario_runner.py " + shlex.join(runner_args), flush=True)
    code = scenario_runner.main(runner_args + ["--quiet"])
    return code


if __name__ == "__main__":
    sys.exit(main())
