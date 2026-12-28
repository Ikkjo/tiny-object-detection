"""One folder per run: outputs/<model>/<run>/ with settings, log and results.

A folder that already holds predictions.json is a finished run and is not
overwritten unless overwrite=True. progress() logs every 100 images and at
the end, with speed and time left. predictions_writer() streams the records
to predictions.json instead of holding them in memory.
"""
import datetime
import hashlib
import json
import os
import subprocess
import time


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_state(repo_dir):
    """Commit of repo_dir and whether it has uncommitted changes."""
    try:
        commit = subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "HEAD"],
                                         text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", repo_dir, "status",
                                              "--porcelain"], text=True).strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


class RunRecord:
    def __init__(self, outputs_root, model, run, overwrite=False):
        self.dir = os.path.join(outputs_root, model, run)
        if os.path.exists(os.path.join(self.dir, "predictions.json")) and not overwrite:
            raise FileExistsError(f"{self.dir} already has predictions.json")
        os.makedirs(self.dir, exist_ok=True)
        self._log = open(os.path.join(self.dir, "run.log"), "a")
        self._t0 = None
        self._total = None

    def path(self, name):
        return os.path.join(self.dir, name)

    def write_json(self, name, data):
        with open(self.path(name), "w") as f:
            json.dump(data, f, indent=1)

    def predictions_writer(self):
        return PredictionsWriter(self.path("predictions.json"))

    def log(self, msg):
        line = f"{datetime.datetime.now().isoformat(timespec='seconds')} {msg}"
        self._log.write(line + "\n")
        self._log.flush()
        print(line, flush=True)

    def start(self, total):
        self._t0 = time.time()
        self._total = total
        self.log(f"start: {total} images")

    def progress(self, done, every=100):
        if done % every and done != self._total:
            return
        elapsed = time.time() - self._t0
        rate = done / elapsed if elapsed > 0 else float("inf")
        left = (self._total - done) / rate if rate not in (0, float("inf")) else 0.0
        self.log(f"{done}/{self._total} images, {rate:.2f} img/s, "
                 f"{left / 60:.1f} min left")

    def close(self):
        self._log.close()


class PredictionsWriter:
    """Write result records to a JSON list as they come, image by image.

    A run on AI-TOD-v2 at up to 1,500 detections per image can produce
    millions of records; keeping them all as Python dicts would take several
    GB. Records go to <path>.partial and the file is renamed to <path> only by
    close(), so a crashed run never leaves a predictions.json behind.
    """

    def __init__(self, path):
        self.path = path
        self._partial = path + ".partial"
        self._f = open(self._partial, "w")
        self._f.write("[")
        self.count = 0

    def add(self, records):
        for r in records:
            self._f.write(("," if self.count else "") + json.dumps(r, separators=(",", ":")))
            self.count += 1

    def close(self):
        self._f.write("]")
        self._f.close()
        os.replace(self._partial, self.path)
