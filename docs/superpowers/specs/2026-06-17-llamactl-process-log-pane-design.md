# llamactl process-log pane — design

**Date:** 2026-06-17
**Status:** Approved, ready for implementation planning

## Problem

llamactl can launch a `llama-server` (native process or container), but offers
no way to see the server's own stdout/stderr from inside the TUI. The Serve
screen already has a `RichLog` (`#log-pane`), but it only shows llamactl's own
event messages ("Container started", "Stop error", poll errors) — never the
process output. To watch model loading, request handling, or OOM/errors, the
user must leave the TUI and run `podman logs` / `tail` by hand.

## Key facts about the current code

- **Native mode:** process output is redirected to a file at
  `ServerInfo.log_path` (`state_dir/logs/<ts>-<model>.log`), set in
  `lifecycle.launch_native`. On re-attach, `find_running` repopulates it from
  the pidfile.
- **Container mode:** `runtime.container_logs_cmd()` already returns
  `[runtime, "logs", "-f", name]`, ready to `Popen` — but nothing calls it.
- **The Test screen does not spawn its own server.** `run_oom_check` drives HTTP
  load against the *same* running server (`find_running`). So there is a single
  log source; both screens attach a follower to it. Watching the server log
  while the OOM stress run hammers it is genuinely useful.
- **Thread→message→UI** is the established pattern (`TestScreen` /
  `TextualReporter`): worker threads only `post_message`, never touch widgets.
- **Cancellation** pattern: a `threading.Event` plus `workers.cancel_group` on
  `on_unmount` (see `TestScreen`).

## Chosen approach

**Shared core stream + reusable Textual widget.** A pure, testable streaming
primitive in `core/`, consumed by one reusable widget embedded in both the Serve
and Test screens. Matches the repo's `core/` (logic) vs `ui/` (Textual) split
and keeps the concurrency-heavy logic unit-testable.

Rejected alternatives:
- *Inline per-screen* — duplicates tricky thread/cancel/tail logic, hard to test.
- *Force all logs to files* — fights the container runtime, changes the launch
  path, loses `logs` history; `container_logs_cmd` is the idiomatic source.

## Section 1 — Core streaming primitive (`llamactl/core/logstream.py`)

Pure Python, no Textual. Generators that yield log lines and stop cooperatively.

```python
def follow_file(path: Path, *, tail_lines: int = 200, poll: float = 0.5,
                stop: Callable[[], bool] = lambda: False) -> Iterator[str]:
    """Yield the last `tail_lines` of the file, then new lines as they appear
    (tail -f). Returns when stop() is True or the file is gone. Handles the file
    not existing yet (server still starting) by waiting for it to appear."""

def follow_container(runtime: str, name: str, *, tail_lines: int = 200,
                     stop: Callable[[], bool] = lambda: False,
                     popen=subprocess.Popen) -> Iterator[str]:
    """Popen([runtime, 'logs', '--tail', str(tail_lines), '-f', name]); yield
    decoded stdout lines until stop() or the child ends. Terminate the child in
    a finally so no `logs -f` process leaks."""

def follow_server_logs(server: ServerInfo, runtime: str | None, *,
                        stop: Callable[[], bool] = lambda: False) -> Iterator[str]:
    """Dispatch: native → follow_file(server.log_path); container →
    follow_container(runtime, server.container_name). Yield a single diagnostic
    line if the source is unavailable (no log_path / no runtime / no name)."""
```

- `container_logs_cmd` gains a `tail_lines` param (currently hardcodes `-f`) so
  attach replays bounded backlog, not the entire container history.
- `stop()` is the cancellation hook — the widget passes a closure over a
  `threading.Event`.
- `popen` is injectable for tests; `follow_file` is tested against temp files.

## Section 2 — Reusable Textual widget (`llamactl/ui/widgets/process_log.py`)

A `ProcessLogView(Widget)` wrapping a `RichLog`, owning the follower thread.

```python
class _LogLine(Message):
    def __init__(self, text: str) -> None: ...

class ProcessLogView(Widget):
    """A RichLog that live-follows a server's process logs."""

    def compose(self) -> ComposeResult:
        yield RichLog(id="proc-log", markup=False, max_lines=5000, wrap=False)

    def start(self, server: ServerInfo) -> None:
        """Idempotent per server: if already following this server, no-op;
        otherwise stop any prior follower and spawn a new thread worker."""

    def stop(self) -> None:
        """Signal the stop Event and cancel the worker group. Leaves the last
        lines on screen (matches the VRAM-gauge linger convention)."""

    def _worker(self, server, runtime) -> None:
        for line in follow_server_logs(server, runtime, stop=self._stop_evt.is_set):
            self.post_message(_LogLine(line))

    @on(_LogLine)
    def _on_line(self, msg: _LogLine) -> None:
        self.query_one("#proc-log", RichLog).write(msg.text)

    def on_unmount(self) -> None:
        self.stop()
```

- **Thread→message→UI**, like `TextualReporter`: the worker only posts messages.
- **Cancellation** mirrors `TestScreen.on_unmount`: a `threading.Event` plus
  `workers.cancel_group`. The generator checks `stop()` between lines.
- `markup=False` — server output is raw text; stray `[...]` must not be parsed as
  Rich markup, and no per-line `escape()` is needed.
- `start()` is idempotent per server so re-entering a tab or a poll-driven
  re-attach never spawns duplicate followers.

## Section 3 — Wiring into the two screens

**Serve screen** — wrap the existing pane in a `TabbedContent`:

```python
with TabbedContent(id="log-tabs"):
    with TabPane("Events", id="tab-events"):
        yield RichLog(id="log-pane", markup=True)   # unchanged — llamactl messages
    with TabPane("Process logs", id="tab-proc"):
        yield ProcessLogView(id="proc-log-view")
```

- The `#log-pane` id is unchanged (just nested), so existing
  `query_one("#log-pane", RichLog)` calls keep working.
- `_set_server(info)`: server start/re-attach → `proc_view.start(info)`; stop
  (`info is None`) → `proc_view.stop()`. Hooks the spot that already toggles
  buttons/gauge, including the `on_mount` re-attach path.

**Test screen** — the OOM run targets the same server, so show that server's logs
during the run:

```python
with Collapsible(title="Server logs", collapsed=True, id="test-logs"):
    yield ProcessLogView(id="test-proc-log-view")
```

- `_start_run()`: after resolving `server`, call `proc_view.start(server)`.
- `_on_verdict()` and `on_unmount()`: call `proc_view.stop()` alongside the
  existing cleanup.
- Each screen owns its own `ProcessLogView` and follower thread reading the same
  source (concurrent file reads / two `logs -f` are both fine). No shared state.

## Section 4 — Error handling & edge cases

- **Native log file not yet created** (server still spawning): `follow_file`
  polls for the path to appear rather than erroring.
- **Container source unavailable** (no runtime, re-attached container with no
  name): `follow_server_logs` yields one diagnostic line and returns, instead of
  raising — mirrors the VRAM gauge's "(no read access)" convention.
- **Process/container dies while following**: `follow_file` returns when the file
  disappears; `follow_container` returns when the child exits. The worker ends,
  no crash. The Serve poll loop detects death and calls `_set_server(None)` →
  `proc_view.stop()`.
- **`logs -f` child cleanup**: `follow_container` terminates the Popen child in a
  `finally`, so no `logs -f` process leaks on stop / screen exit.
- **Stop mid-stream**: the `threading.Event` is checked between lines; the
  container `finally` kill also unblocks a stalled read.
- **Rapid re-launch**: `start()` is idempotent per server and stops any prior
  follower first, so a stop→launch cycle never leaves two followers writing to
  one pane.

## Section 5 — Testing

Following the repo split (pure logic tested without Textual; widgets via
Textual's `run_test()` harness).

**`tests/llamactl/test_logstream.py`** (core — the bulk of coverage):
- `follow_file`: yields last `tail_lines`; yields appended lines; `stop()` →
  prompt return; file absent-then-created → waits then yields; file deleted
  mid-follow → clean return.
- `follow_container`: injected fake `popen` whose stdout yields canned lines →
  decoded lines yielded and child `.terminate()` called on exit/stop; `stop()`
  ends iteration.
- `follow_server_logs` dispatch: native → file path; container → runtime+name;
  missing `log_path` / runtime / name → the single diagnostic line.
- `container_logs_cmd`: now includes `--tail N`.

**`tests/llamactl/test_serve_ui.py` / `test_test_ui.py`** (widget level):
- Serve: `TabbedContent` has both panes; `_set_server(info)` calls `start`,
  `_set_server(None)` calls `stop` (stubbed `ProcessLogView`).
- Test: `_start_run` starts the follower; `_on_verdict` / `on_unmount` stop it.
- `ProcessLogView`: posting `_LogLine` writes to the inner `RichLog`;
  `on_unmount` triggers `stop()`.

Target the repo's 80% bar, concentrated on `logstream.py` where the real logic
and concurrency edge cases live.

## Files touched

- `llamactl/core/logstream.py` — new.
- `llamactl/core/runtime.py` — `container_logs_cmd` gains `tail_lines`.
- `llamactl/ui/widgets/__init__.py`, `llamactl/ui/widgets/process_log.py` — new.
- `llamactl/ui/screens/serve.py` — TabbedContent wrap + start/stop wiring.
- `llamactl/ui/screens/test.py` — Collapsible log pane + start/stop wiring.
- `tests/llamactl/test_logstream.py` — new.
- `tests/llamactl/test_serve_ui.py`, `tests/llamactl/test_test_ui.py` — additions.
