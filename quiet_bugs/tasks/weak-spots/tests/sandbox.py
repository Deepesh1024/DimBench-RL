"""Runs submitted code as an unprivileged user in its own process. The grader never imports that code.

The user `nobody` cannot read /tests or write /logs/verifier. The grader reads only the output file, never follows a link to get
there, and kills every process that the submission left behind.
"""
import json
import os
import shutil
import signal
import stat
import subprocess
import tempfile

NOBODY = 65534
MAX_OUTPUT = 200_000_000


def _kill_all():
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            if os.stat(f"/proc/{pid}").st_uid == NOBODY:
                os.kill(int(pid), signal.SIGKILL)
        except OSError:
            pass


def run(files, driver, payload, timeout=60, repo=None, raw=False):
    """Run `driver` (Python source) next to the submitted files and return what it wrote.

    files:   {name inside the work folder: path of the submitted file}
    repo:    an untouched copy of the project that the submitted files are laid over
    payload: JSON for the driver, in in.json; the driver writes out.json (or the file `out` if raw)
    Returns (result, None) or (None, reason).
    """
    work = tempfile.mkdtemp(prefix="w")
    try:
        if repo:
            shutil.copytree(repo, work, dirs_exist_ok=True)
        for name, path in files.items():
            if os.path.islink(path) or not os.path.isfile(path):
                return None, f"{path} is missing or not a plain file"
            dst = os.path.join(work, name)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(path, dst)
        for name, text in (("_driver.py", driver), ("in.json", json.dumps(payload))):
            with open(os.path.join(work, name), "w") as f:
                f.write(text)
        for root, dirs, names in os.walk(work):
            for x in [root] + [os.path.join(root, n) for n in names]:
                os.chown(x, NOBODY, NOBODY)
                os.chmod(x, 0o700)
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": work, "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8", "MPLCONFIGDIR": work}
        with open(os.path.join(work, "_log"), "wb") as log:
            p = subprocess.Popen(["python3", "_driver.py"], cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                 user=NOBODY, group=NOBODY, extra_groups=[], start_new_session=True)
            try:
                p.wait(timeout)
            except subprocess.TimeoutExpired:
                return None, f"took more than {timeout} s"
            finally:
                _kill_all()
        if p.returncode:
            with open(os.path.join(work, "_log"), errors="replace") as f:
                return None, "crashed: " + " | ".join(f.read().strip().splitlines()[-2:])[:400]
        out = os.path.join(work, "out" if raw else "out.json")
        try:
            fd = os.open(out, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            return None, "wrote no output"
        with os.fdopen(fd, "rb") as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_uid != NOBODY or st.st_size > MAX_OUTPUT:
                return None, "output is not a plain file of its own"
            data = f.read()
        if raw:
            return data, None
        try:
            return json.loads(data), None
        except (ValueError, RecursionError):
            return None, "output is not JSON"
    finally:
        _kill_all()
        shutil.rmtree(work, ignore_errors=True)


def grade(checks):
    """Every check must pass. Writes the reward (1 or 0) and, for people, which checks failed."""
    os.makedirs("/logs/verifier", exist_ok=True)
    report, ok = {}, True
    for name, check in checks:
        try:
            why = check()
        except Exception as e:  # a surprise in the submission's output is a failure of the submission, not of the run
            why = f"{type(e).__name__}: {e}"[:300]
        report[name] = why or "passed"
        ok &= not why
        print(("PASS " if not why else "FAIL ") + name + (f": {why}" if why else ""), flush=True)
    with open("/logs/verifier/checks.json", "w") as f:
        json.dump(report, f, indent=1)
    with open("/logs/verifier/reward.txt", "w") as f:
        f.write("1" if ok else "0")
