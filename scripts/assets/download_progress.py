# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""One file-progress display for all model downloads, including piped stage logs."""

from contextlib import contextmanager
import io
import json
import os
import shutil
import sys
import threading
import time

PREFIX = "@KACO_DOWNLOAD "
_task = threading.local()
_output_lock = threading.Lock()
_enabled = False


def enable() -> None:
    """Emit machine-readable progress events for the parent prepare_assets display."""
    global _enabled
    _enabled = True


def emit(event: str, **values) -> None:
    if _enabled:
        with _output_lock:
            # A leading newline separates events from concurrent ordinary print calls.
            sys.stdout.write(
                "\n" + PREFIX + json.dumps({"event": event, **values}) + "\n"
            )
            sys.stdout.flush()


@contextmanager
def model_progress(key: str):
    _task.key = key
    emit("start", key=key)
    try:
        yield
    finally:
        emit("end", key=key)
        del _task.key


def progress_class(filename: str):
    """Return the same tqdm callback for Hub/Xet and streamed HTTP transfers."""
    key = getattr(_task, "key", None)
    if key is None or not _enabled:
        return None
    from tqdm import tqdm

    class FileProgress(tqdm):
        def __init__(self, *args, **kwargs):
            self._sent_at = 0.0
            self._network_bytes = None
            kwargs.update(file=io.StringIO(), disable=False, mininterval=1, miniters=1)
            super().__init__(*args, **kwargs)
            self.display()

        def display(self, msg=None, pos=None):
            if not hasattr(self, "start_t"):
                return
            now = time.monotonic()
            if now - self._sent_at < 1:
                return
            self._sent_at = now
            elapsed = max(self._time() - self.start_t, 1e-6)
            file_rate = (self.n - self.initial) / elapsed
            rate = (
                file_rate
                if self._network_bytes is None
                else self._network_bytes / elapsed
            )
            eta = (
                max(0, self.total - self.n) / file_rate
                if self.total and file_rate > 0
                else None
            )
            emit(
                "file",
                key=key,
                file=filename,
                done=self.n,
                total=self.total,
                rate=rate,
                eta=eta,
            )

        # Recent Hub/Xet versions report network and file-reconstruction bytes
        # separately. Keep one row, using network bytes for speed when available.
        def update_transfer(self, n):
            self._network_bytes = (self._network_bytes or 0) + max(0, n)
            self.display()

        def update(self, n=1):
            if n < 0:
                # The Hub rolls back progress if a server ignores a resumed range.
                self.initial = max(0, self.initial + n)
            return super().update(n)

        def set_transfer_postfix_str(self, s, refresh=True):
            if refresh:
                self.display()

        def close(self):
            if not self.disable:
                self._sent_at = 0
                self.display()
            super().close()

    return FileProgress


def _bytes(value):
    if value is None:
        return "?"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024 or unit == "TiB":
            return f"{value:.1f}{unit}"
        value /= 1024


def _eta(seconds):
    if seconds is None:
        return "--"
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"
    return f"{seconds // 60}m{seconds % 60:02d}s"


def _clip(value, width):
    value = "".join(c if c.isprintable() else " " for c in str(value))
    return value if len(value) <= width else value[: width - 3] + "..."


class DownloadDisplay:
    """The preparation parent owns terminal redraws; stage logs remain plain text."""

    def __init__(self):
        self.active = {}
        self.total = self.finished = self.lines = 0
        self.terminal = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
        self.last_logged = {}

    def clear(self):
        if self.lines:
            sys.stdout.write(f"\033[{self.lines}A\033[J")
            sys.stdout.flush()
            self.lines = 0

    def _row(self, key, row, width):
        model_width = min(28, max(8, (width - 50) // 2))
        file_width = max(8, width - 50 - model_width)
        template = f"{{:<{model_width}}} {{:<{file_width}}} {{:>26}} {{:>12}} {{:>8}}"
        if row is None:
            return template.format(
                "MODEL", "CURRENT FILE", "FILE PROGRESS", "SPEED", "ETA"
            )
        total, done = row.get("total"), row.get("done", 0)
        percent = f"{int(100 * done / total):3d}%" if total else " -- "
        progress = (
            f"{percent} {_bytes(done)}/{_bytes(total)}"
            if "file" in row
            else "waiting for file"
        )
        rate = _bytes(row["rate"]) + "/s" if row.get("rate", 0) > 0 else "--"
        return template.format(
            _clip(key.split("@", 1)[0], model_width),
            _clip(row.get("file", "--"), file_width),
            progress,
            rate,
            _eta(row.get("eta")),
        )

    def draw(self):
        if not self.terminal or not self.active:
            return
        width = max(20, shutil.get_terminal_size().columns - 1)
        queued = max(0, self.total - self.finished - len(self.active))
        lines = [
            f"Models finished: {self.finished}/{self.total} | active: {len(self.active)} | queued: {queued}",
            self._row("", None, width),
        ]
        lines += [self._row(key, row, width) for key, row in self.active.items()]
        sys.stdout.write("\n".join(_clip(line, width) for line in lines) + "\n")
        sys.stdout.flush()
        self.lines = len(lines)

    def handle(self, line, log):
        self.clear()
        if line.startswith(PREFIX):
            event = json.loads(line[len(PREFIX) :])
            kind, key = event["event"], event.get("key")
            if kind == "begin":
                self.total = event["total"]
            elif kind == "start":
                self.active[key] = {}
            elif kind == "end":
                self.active.pop(key, None)
                self.last_logged.pop(key, None)
                self.finished += 1
            elif kind == "file":
                self.active[key] = event
                now = time.monotonic()
                previous = self.last_logged.get(key, (None, 0))
                if (
                    previous[0] != event["file"]
                    or now - previous[1] >= 5
                    or (event["total"] and event["done"] >= event["total"])
                ):
                    text = (
                        f"PROGRESS {key}/{event['file']} | "
                        f"{_bytes(event['done'])}/{_bytes(event['total'])} | "
                        f"{_bytes(event['rate'])}/s | ETA {_eta(event['eta'])}\n"
                    )
                    log.write(text)
                    self.last_logged[key] = (event["file"], now)
                    if not self.terminal:
                        print(text, end="", flush=True)
        elif line.strip():
            log.write(line)
            print(line, end="", flush=True)
        log.flush()
        self.draw()
