"""`require` hooks: a slow daemon is not skipped; a dead one parks the diary, never drops it.

11-30: the 0.15s probe plus its 5s retry still missed a stalled daemon 31 times,
and Stop / SessionEnd then returned without writing anything. They now queue the
checkpoint in ``pending_diary.jsonl`` (the same queue the daemon-timeout path
uses), so the next daemon checkpoint replays it.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from mempalace import hooks_cli
from mempalace.hooks_cli import SAVE_INTERVAL, _flush_pending_diary, hook_session_end, hook_stop
from mempalace.write_routing import (
    ResolvedWriteRoutingPolicy,
    WriteRoutingError,
    WriteRoutingPolicy,
)

_TOKEN = "PROBEFIX-PAYLOAD"
_SLOW_DAEMON_SECS = 0.5  # slower than the old 0.15s probe, faster than the retry


class _Config:
    hooks_auto_save = True
    hook_silent_save = True
    hook_desktop_toast = False
    palace_path = "/tmp/palace"

    def __init__(self, error: Exception | None = None):
        self._error = error

    def resolve_write_routing(self, scope):
        if self._error is not None:
            raise self._error
        return ResolvedWriteRoutingPolicy(policy=WriteRoutingPolicy.REQUIRE, source="test")


@pytest.fixture
def hook_state(tmp_path, monkeypatch):
    root = tmp_path / ".mempalace"
    state = root / "hook_state"
    state.mkdir(parents=True)
    monkeypatch.setattr(hooks_cli, "PALACE_ROOT", root)
    monkeypatch.setattr(hooks_cli, "STATE_DIR", state)
    monkeypatch.setattr(hooks_cli, "_MINE_PID_DIR", state / "mine_pids")
    monkeypatch.setattr(hooks_cli, "_state_dir_initialized", False)
    monkeypatch.setattr(
        hooks_cli, "_HOOK_WRITE_ROUTING_CONTEXT", hooks_cli.ContextVar("t", default=None)
    )
    for key in (
        "MEMPALACE_WRITE_ROUTING",
        "MEMPALACE_HOOK_WRITE_ROUTING",
        "MEMPALACE_HOOKS_DAEMON",
    ):
        monkeypatch.delenv(key, raising=False)
    return state


def _transcript(path: Path) -> Path:
    rows = [{"message": {"role": "user", "content": f"note {i}"}} for i in range(SAVE_INTERVAL - 1)]
    rows.append({"message": {"role": "user", "content": _TOKEN}})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _pending(state: Path) -> list[dict]:
    path = state / "pending_diary.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _run_stop(
    transcript: Path, probe_answers_after: float | None, *, config=None, session="s-stop"
):
    """Run Stop with a daemon that answers /health only given >= ``probe_answers_after`` seconds."""
    timeouts: list[float] = []

    def get_client(palace_path, *, health_timeout):
        timeouts.append(health_timeout)
        if probe_answers_after is not None and health_timeout >= probe_answers_after:
            return object()
        return None

    ok = {"id": "j", "state": "succeeded", "result": {"success": True, "entry_id": "e1"}}
    with (
        patch("mempalace.hooks_cli.MempalaceConfig", return_value=config or _Config()),
        patch("mempalace.daemon.get_client_if_running", side_effect=get_client),
        patch("mempalace.hooks_cli._submit_daemon_job", return_value=ok) as submit,
        patch("mempalace.hooks_cli._ingest_transcript") as ingest,
        patch("mempalace.hooks_cli._maybe_auto_ingest"),
        patch("mempalace.hooks_cli._spawn_mine") as spawn,
        patch("mempalace.hooks_cli._output") as out,
    ):
        hook_stop(
            {"session_id": session, "transcript_path": str(transcript), "stop_hook_active": False},
            "claude-code",
        )
    return timeouts, submit, ingest, spawn, out


def test_daemon_slower_than_old_probe_is_not_skipped(hook_state, tmp_path):
    transcript = _transcript(tmp_path / "s.jsonl")

    timeouts, submit, _, _, out = _run_stop(transcript, _SLOW_DAEMON_SECS)

    assert timeouts == [0.15, hooks_cli._REQUIRE_PROBE_RETRY_SECS]
    assert submit.call_count == 1
    assert submit.call_args.args[0] == "diary_write"
    assert _pending(hook_state) == []
    assert "systemMessage" in out.call_args.args[0]  # filed message, not the blocked notice
    assert "unavailable" not in out.call_args.args[0]["systemMessage"]


def test_dead_daemon_parks_diary_in_pending_and_replays_it(hook_state, tmp_path):
    transcript = _transcript(tmp_path / "s.jsonl")

    timeouts, submit, ingest, spawn, out = _run_stop(transcript, None)

    assert timeouts == [0.15, hooks_cli._REQUIRE_PROBE_RETRY_SECS]
    submit.assert_not_called()  # no daemon call, no direct write
    spawn.assert_not_called()
    ingest.assert_not_called()
    assert "unavailable" in out.call_args.args[0]["systemMessage"]
    rows = _pending(hook_state)
    assert len(rows) == 1
    assert rows[0]["session_id"] == "s-stop"
    assert _TOKEN in rows[0]["payload"]["entry"]
    # Marker advanced: the next Stop in the same outage must not queue a second copy.
    assert (hook_state / "s-stop_last_save").read_text(encoding="utf-8").strip() == str(
        SAVE_INTERVAL
    )
    _run_stop(transcript, None)
    assert len(_pending(hook_state)) == 1

    # Daemon is back: the next checkpoint replays the parked entry under its own key.
    ok = {"id": "j", "state": "succeeded", "result": {"success": True, "entry_id": "e1"}}
    with (
        patch("mempalace.hooks_cli.MempalaceConfig", return_value=_Config()),
        patch("mempalace.hooks_cli._submit_daemon_job", return_value=ok) as submit,
    ):
        confirmed = _flush_pending_diary(2)
    assert confirmed == {rows[0]["idempotency_key"]}
    assert submit.call_args.kwargs["dedupe_key"] == rows[0]["idempotency_key"]
    assert _pending(hook_state) == []


def test_session_end_parks_diary_when_daemon_unavailable(hook_state, tmp_path):
    transcript = _transcript(tmp_path / "s.jsonl")

    with (
        patch("mempalace.hooks_cli.MempalaceConfig", return_value=_Config()),
        patch("mempalace.daemon.get_client_if_running", return_value=None),
        patch("mempalace.hooks_cli._submit_daemon_job") as submit,
        patch("mempalace.hooks_cli._ingest_transcript") as ingest,
        patch("mempalace.hooks_cli._maybe_auto_ingest"),
        patch("mempalace.hooks_cli._output"),
    ):
        hook_session_end(
            {"session_id": "s-end", "transcript_path": str(transcript), "stop_hook_active": False},
            "claude-code",
        )

    submit.assert_not_called()
    ingest.assert_not_called()
    rows = _pending(hook_state)
    assert [row["session_id"] for row in rows] == ["s-end"]
    assert _TOKEN in rows[0]["payload"]["entry"]


def test_invalid_routing_config_still_queues_nothing(hook_state, tmp_path):
    transcript = _transcript(tmp_path / "s.jsonl")

    _, submit, _, _, out = _run_stop(
        transcript, None, config=_Config(error=WriteRoutingError("bad hook policy"))
    )

    submit.assert_not_called()
    assert _pending(hook_state) == []  # fail closed on a bad config, as before
    assert "invalid" in out.call_args.args[0]["systemMessage"]
