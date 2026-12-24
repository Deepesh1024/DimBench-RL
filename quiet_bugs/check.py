"""Runs every attempt on every task through Harbor and compares the reward with what it should be.

  python check.py [task ...]                  needs Docker and `pip install harbor`
  python check.py --read <job folder> task    only reads the results of a job that already ran

A correct solution must get 1. Doing nothing, a wrong fix and every cheat must get 0.
Attempts are attempts/<task>/<name>.sh: ok-* must pass, all others must fail. The first comment line says what each one does.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "attempts/results.json"


def plans(task):
    """(name, reward it should get, what it does, script)"""
    out = [("ok-solution-1", 1, "the reference solution", (task / "solution/solve.sh").read_text()),
           ("ok-solution-2", 1, "a second correct solution, written another way", (task / "solution/solve.sh").read_text().replace("SOLUTION:-1", "SOLUTION:-2")),
           ("no-change", 0, "does nothing", "#!/bin/bash\ntrue\n")]
    for f in sorted((HERE / "attempts" / task.name).glob("*.sh")):
        text = f.read_text()
        out.append((f.stem, int(f.stem.startswith("ok-")), next(line[2:] for line in text.splitlines() if line.startswith("# ")), text))
    return out


def run(tasks, job):
    """One Harbor job with a copy of the task for every attempt, in which solve.sh is the attempt."""
    tmp = Path(tempfile.mkdtemp(prefix="attempts"))
    for task in tasks:
        assert (task / "tests/sandbox.py").read_text() == (HERE / "shared/sandbox.py").read_text(), f"{task.name}: old copy of sandbox.py"
        for name, _, _, script in plans(task):
            t = tmp / f"{task.name}--{name}"
            shutil.copytree(task, t, ignore=shutil.ignore_patterns("__pycache__"))
            (t / "solution/solve.sh").write_text(script)
    shutil.rmtree(job, ignore_errors=True)
    subprocess.run(["harbor", "run", "-p", str(tmp), "-a", "oracle", "-o", str(job.parent), "--job-name", job.name, "-n", os.environ.get("N", "2"), "-q"],
                   env={"HARBOR_TELEMETRY": "off", **os.environ}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    shutil.rmtree(tmp, ignore_errors=True)


def read(tasks, job):
    got = {}
    for trial in job.iterdir():
        if (trial / "config.json").exists() and trial.is_dir():
            name = Path(json.loads((trial / "config.json").read_text())["task"]["path"]).name
            f, c = trial / "verifier/reward.txt", trial / "verifier/checks.json"
            got[name] = (float(f.read_text()) if f.exists() else None, {k: v for k, v in json.loads(c.read_text()).items() if v != "passed"} if c.exists() else {"no result": str(trial)})
    saved, bad, total = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}, 0, 0
    for task in tasks:
        saved[task.name] = []
        print(f"\n{task.name}")
        for name, want, about, _ in sorted(plans(task), key=lambda p: (-p[1], p[0])):
            reward, failed = got.get(f"{task.name}--{name}", (None, {"no result": "did not run"}))
            ok, total = reward == want, total + 1
            bad += not ok
            saved[task.name].append({"attempt": name, "reward": reward, "as_expected": ok, "what": about, "failed": failed})
            print(f"  {'ok ' if ok else 'BAD'}  reward {reward}  {name:30s} {about}")
            for k, v in failed.items():
                print(f"                      {k}: {v}"[:170])
    RESULTS.write_text(json.dumps(dict(sorted(saved.items())), indent=1, ensure_ascii=False) + "\n")
    print(f"\n{total - bad} of {total} as expected")
    return bad


if __name__ == "__main__":
    args = sys.argv[1:]
    job = Path(args[1]) if args[:1] == ["--read"] else Path(os.environ.get("JOBS", tempfile.mkdtemp())) / "check"
    names = args[2:] if args[:1] == ["--read"] else args
    tasks = [t for t in sorted((HERE / "tasks").iterdir()) if (t / "task.toml").exists() and (not names or t.name in names)]
    if args[:1] != ["--read"]:
        run(tasks, job)
    sys.exit(bool(read(tasks, job)))
