"""Side Agent / MCP schedule management: one-off dates, valid option names, and list / update / pause / delete."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from moltskin.services.core import agent_context, agent_tools_schema, db, main, mcp_server, scheduler, security
from moltskin.services.core.agent_providers import AgentError
from moltskin.services.core.agent_tools import _needs_confirmation, describe_tool_call, execute_agent_tool


@pytest.fixture
def windows(data_dir: Path) -> list[str]:
    db.init_db()
    now = db.now()
    with db.session() as conn:
        for pid in ("pf_a", "pf_b"):
            conn.execute(
                "INSERT INTO profiles(id, name, engine, user_data_dir, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (pid, f"窗口 {pid}", "chromium", pid, now, now),
            )
    return ["pf_a", "pf_b"]


@pytest.fixture
def api(windows):
    # No context manager: startup would run the real scheduler loop.
    return TestClient(main.app, headers={"Authorization": f"Bearer {security.get_token()}"})


def _at(**delta) -> datetime:
    return (datetime.now().astimezone() + timedelta(**delta)).replace(second=0, microsecond=0)


def _text(when: datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%M")


def _create(**args) -> dict:
    return execute_agent_tool(
        "create_recurring_schedule", {"name": "任务", "action": "launch", "target_ids": ["pf_a"], **args}
    )["result"]


def _manage(action: str, sid: str, **args) -> dict:
    return execute_agent_tool("manage_schedule", {"action": action, "schedule_id": sid, **args})


def _load(sid: str) -> dict:
    with db.session() as conn:
        return scheduler.load_schedule(conn.execute("SELECT * FROM schedules WHERE id=?", (sid,)).fetchone())


def _mark_finished(sid: str) -> None:
    with db.session() as conn:
        conn.execute("UPDATE schedules SET enabled=0, last_run_at=? WHERE id=?", (db.now(), sid))


def _tool_props(name: str) -> dict:
    fn = next(t["function"] for t in agent_tools_schema.AGENT_TOOLS if t["function"]["name"] == name)
    return fn["parameters"]["properties"]


# --- one-off dates ----------------------------------------------------------


@pytest.mark.parametrize("mode", [{"mode": "once"}, {}])
def test_one_off_fires_once_at_the_requested_time(windows, mode):
    when = _at(days=2)
    created = _create(run_at=_text(when), **mode)
    assert created["mode"] == "once"
    assert datetime.fromisoformat(created["next_run_at"]) == when

    sch = _load(created["id"])
    assert not scheduler._due(sch, now=when - timedelta(minutes=1))
    assert scheduler._due(sch, now=when + timedelta(minutes=1))


@pytest.mark.parametrize("run_at", [None, "", "明天晚上八点", "2099-01-05", "2099-13-40T09:00", "2020-01-05T09:00"])
def test_one_off_without_a_usable_date_is_refused(windows, run_at):
    # The error carries the current time so the model can correct itself.
    with pytest.raises(AgentError, match="当前本机时间"):
        _create(mode="once", run_at=run_at)
    assert execute_agent_tool("list_schedules", {})["result"]["count"] == 0


def test_time_fields_that_do_not_match_the_mode_are_refused(windows):
    with pytest.raises(AgentError, match="run_at"):
        _create(mode="daily", run_at=_text(_at(days=1)))
    with pytest.raises(AgentError, match="run_times"):
        _create(mode="daily", run_times=["09:00", "21:00"])
    with pytest.raises(AgentError, match="run_times"):
        _create(mode="multi_time")
    with pytest.raises(AgentError, match="mode"):
        _create(time_of_day="09:00", interval_minutes=30)


def test_multi_time_and_weekdays(windows):
    created = _create(run_times=["09:00", "21:00"], weekdays=[1, 5])
    assert (created["mode"], created["task_config"]["run_times"], created["weekdays"]) == (
        "multi_time", ["09:00", "21:00"], [1, 5],
    )
    with pytest.raises(AgentError, match="weekdays"):
        _create(weekdays=[0])


def test_system_prompt_tells_the_model_the_date(windows):
    msgs = agent_context.build_scoped_llm_messages(
        [{"role": "user", "content": "明晚八点打开窗口"}], pinned_profile_ids=[], touched_profile_ids=set()
    )
    assert f"当前本机时间\n{datetime.now().astimezone():%Y-%m-%d}" in msgs[0]["content"]


# --- option names -----------------------------------------------------------


def test_every_advertised_option_is_accepted_by_the_scheduler():
    props = _tool_props("create_recurring_schedule")
    assert set(props["action"]["enum"]) <= set(scheduler.SCHEDULE_ACTIONS)
    assert set(props["mode"]["enum"]) == set(scheduler.SCHEDULE_MODES)
    for value in props["post_action"]["enum"]:
        assert scheduler.normalize_task_config({"post_action": value}, "ai_agent")["post_action"] == value


@pytest.mark.parametrize("action", ["proxy_check", "check_proxies"])
def test_proxy_check_schedule_can_be_created(windows, action):
    assert _create(action=action)["action"] == "proxy_check"


@pytest.mark.parametrize(
    ("given", "stored"),
    [("keep", "keep"), ("stop", "stop"), ("keep_open", "keep"), ("close", "stop"), (None, "hibernate")],
)
def test_post_action_is_kept(windows, given, stored):
    assert _create(action="ai_agent", agent_prompt="巡检", post_action=given)["task_config"]["post_action"] == stored


def test_unknown_post_action_and_window_are_refused(windows):
    with pytest.raises(AgentError, match="post_action"):
        _create(post_action="explode")
    with pytest.raises(AgentError, match="pf_missing"):
        _create(target_ids=["pf_a", "pf_missing"])


# --- list / update / pause / resume / delete --------------------------------


def test_manage_schedule_round_trip(windows):
    sid = _create(run_at=_text(_at(days=1)))["id"]

    listed = execute_agent_tool("list_schedules", {})["result"]
    assert listed["now"][:10] == f"{datetime.now():%Y-%m-%d}"
    assert [s["schedule_id"] for s in listed["schedules"]] == [sid]

    later = _at(days=3)
    updated = _manage("update", sid, run_at=_text(later), target_ids=["pf_b"], name="改名")["result"]
    assert datetime.fromisoformat(updated["next_run_at"]) == later
    assert (updated["name"], updated["target_ids"], updated["mode"]) == ("改名", ["pf_b"], "once")

    assert _manage("pause", sid)["result"]["enabled"] is False
    assert not scheduler._due(_load(sid), now=later)
    assert execute_agent_tool("list_schedules", {"status": "paused"})["result"]["count"] == 1
    assert execute_agent_tool("list_schedules", {"status": "enabled"})["result"]["count"] == 0

    assert _manage("resume", sid)["result"]["enabled"] is True
    assert scheduler._due(_load(sid), now=later)

    assert _manage("delete", sid)["result"]["deleted"] is True
    with pytest.raises(AgentError, match="不存在"):
        _manage("pause", sid)


def test_update_keeps_everything_that_was_not_mentioned(windows, api):
    hook = "https://example.com/hook?key=SECRET"
    sid = _create(action="ai_agent", agent_prompt="检查收件箱", time_of_day="09:00", post_action="keep")["id"]
    api.patch(f"/api/v1/schedules/{sid}", json={"task_config": {"webhook_url": hook}}).raise_for_status()

    result = _manage("update", sid, time_of_day="10:30")["result"]
    cfg = _load(sid)["task_config"]
    assert (cfg["agent_prompt"], cfg["post_action"], cfg["webhook_url"]) == ("检查收件箱", "keep", hook)
    assert _load(sid)["time_of_day"] == "10:30"
    # The webhook URL carries a credential, so the model only ever sees the brief view.
    assert "SECRET" not in str(result) + str(execute_agent_tool("list_schedules", {}))


def test_update_never_changes_the_trigger_type_by_accident(windows):
    sid = _create(run_at=_text(_at(days=1)))["id"]
    with pytest.raises(AgentError, match="once"):
        _manage("update", sid, time_of_day="21:00")
    assert _load(sid)["mode"] == "once"
    _manage("update", sid, mode="daily", time_of_day="21:00")
    assert _load(sid)["mode"] == "daily"
    with pytest.raises(AgentError, match="至少传入"):
        _manage("update", sid)


def test_finished_one_off_needs_a_new_time_before_it_can_run_again(windows):
    sid = _create(run_at=_text(_at(days=1)))["id"]
    _mark_finished(sid)
    with pytest.raises(AgentError, match="新的执行时间"):
        _manage("resume", sid)

    when = _at(days=2)
    assert "暂停状态" in _manage("update", sid, run_at=_text(when))["summary"]
    _manage("resume", sid)
    assert scheduler._due(_load(sid), now=when)


def test_only_pausing_skips_the_high_impact_confirmation():
    for action in ("update", "resume", "delete", ""):
        assert _needs_confirmation("confirm_publish", "manage_schedule", {"action": action}, set()) == "publish"
    assert _needs_confirmation("confirm_publish", "manage_schedule", {"action": "pause"}, set()) is None
    assert _needs_confirmation("confirm_account", "list_schedules", {}, set()) is None


def test_confirmation_card_names_the_task_and_its_date(windows):
    when = _text(_at(days=1))
    sid = _create(run_at=when)["id"]
    assert describe_tool_call("manage_schedule", {"action": "delete", "schedule_id": sid})[:2] == ("删除定时任务", "任务")
    assert describe_tool_call("manage_schedule", {"action": " DELETE ", "schedule_id": sid})[:2] == ("删除定时任务", "任务")
    _, detail, _ = describe_tool_call("create_recurring_schedule", {"name": "x", "action": "launch", "run_at": when})
    assert detail == f"launch · once {when.replace('T', ' ')}"


# --- REST -------------------------------------------------------------------


def _post(api, **body):
    return api.post("/api/v1/schedules", json={"name": "t", "target_type": "ids", "target_ids": ["pf_a"], **body})


def test_api_refuses_one_off_that_would_never_fire(api):
    for cfg, code in (({}, "INVALID_RUN_AT"), ({"run_at": "soon"}, "INVALID_RUN_AT"), ({"run_at": "2020-01-01T00:00"}, "RUN_AT_EXPIRED")):
        r = _post(api, mode="once", task_config=cfg)
        assert (r.status_code, r.json()["error"]["code"]) == (422, code)
    # Within the scheduler's catch-up window it still fires, so it is accepted.
    assert _post(api, mode="once", task_config={"run_at": _text(_at(minutes=-5))}).status_code == 201


def test_broken_one_off_saved_by_an_older_version_can_still_be_paused(api):
    sid = _post(api, mode="once", task_config={"run_at": _text(_at(days=1))}).json()["data"]["id"]
    with db.session() as conn:
        conn.execute("UPDATE schedules SET task_config='{}' WHERE id=?", (sid,))
    assert "不会执行" in execute_agent_tool("list_schedules", {})["result"]["schedules"][0]["trigger"]
    assert api.patch(f"/api/v1/schedules/{sid}", json={"enabled": False}).status_code == 200
    assert api.patch(f"/api/v1/schedules/{sid}", json={"enabled": True}).status_code == 422


def test_proxy_timezone_one_off_expires_only_when_every_window_has_passed(windows, monkeypatch):
    zones = {"pf_a": "Asia/Tokyo", "pf_b": "America/Los_Angeles"}
    monkeypatch.setattr(scheduler, "profile_timezone_name", lambda p: zones[p["id"]])
    sch = {
        "id": "", "mode": "once", "action": "launch", "target_type": "ids", "target_ids": windows,
        "task_config": {"run_at": "2099-01-05T10:00", "timezone_mode": "proxy"},
    }
    # 10:00 on 5 January is 01:00 UTC in Tokyo and 18:00 UTC in Los Angeles.
    assert scheduler.once_is_pending(sch, now=datetime.fromisoformat("2099-01-05T12:00+00:00"), fresh=True)
    assert not scheduler.once_is_pending(sch, now=datetime.fromisoformat("2099-01-05T19:00+00:00"), fresh=True)


def test_external_agent_cannot_edit_or_delete_schedules_it_could_not_create(api):
    sid = _post(api, target_type="all", target_ids=[]).json()["data"]["id"]
    path, external = f"/api/v1/schedules/{sid}", {"X-Moltskin-Agent": "codex"}
    assert api.delete(path, headers=external).status_code == 403
    retarget = {"target_type": "ids", "target_ids": ["pf_a"]}
    assert api.patch(path, headers=external, json=retarget).status_code == 403
    # Auth must run before 409 conflict checks so unauthorized callers cannot probe running/stale state.
    assert api.patch(path, headers=external, json={**retarget, "version": 999}).status_code == 403
    assert api.delete(path).status_code == 200


# --- MCP --------------------------------------------------------------------


def test_mcp_tools_manage_a_one_off(api, monkeypatch):
    def request(method, path, **kwargs):
        response = api.request(method, f"/api/v1{path}", headers={"X-Moltskin-Agent": "codex"}, **kwargs)
        response.raise_for_status()
        return response.json()["data"]

    monkeypatch.setattr(mcp_server, "_request", request)
    created = mcp_server.create_schedule("mcp", target_type="ids", target_ids=["pf_a"], run_at=_text(_at(days=1)))
    sid = created["id"]
    assert (created["mode"], created["enabled"]) == ("once", True)

    assert mcp_server.update_schedule(sid, enabled=False)["enabled"] is False
    _mark_finished(sid)
    later = _at(days=2)
    rearmed = mcp_server.update_schedule(sid, enabled=True, run_at=_text(later))
    assert datetime.fromisoformat(rearmed["next_run_at"]) == later
    assert mcp_server.delete_schedule(sid)["deleted"] is True
    assert mcp_server.list_schedules() == []
