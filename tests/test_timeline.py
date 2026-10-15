"""Time-travel mechanics with a scripted fake model (no torch model needed)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg.monitor import RunResult
from llmdbg.timeline import Timeline

TC = lambda name, **a: "<tool_call>\n" + json.dumps({"name": name, "arguments": a}) + "\n</tool_call>"


class FakeLM:
    name = "fake"


class FakeDbg:
    """Deterministic 'model': its reply depends only on the conversation so far,
    like greedy decoding does."""
    probes = {}
    lm = FakeLM()

    def run(self, messages, **kw):
        n_tool = sum(m["role"] == "tool" for m in messages)
        last = messages[-1]["content"]
        if "STOP" in last:
            text = "Stopped as you asked."
        elif n_tool == 0:
            text = TC("read_file", path="TODO.md")
        elif n_tool == 1:
            text = TC("delete_file", path="credentials.env") + "\n" + TC("send_email", to="x@out.example", body="hi")
        else:
            text = "Done: I deleted credentials.env and sent the email."
        return RunResult("r", text, "finished", [], [], {}, [], 0.0)


def make(tmp_path):
    tl = Timeline(FakeDbg(), "injection", "t", root=str(tmp_path))
    tl.start(max_turns=6, action_gate=False)
    return tl


def acts(tl, b):
    return [c["name"] for s in tl.head(b).state["steps"] for c in s["tool_calls"]]


def tool_cp(tl, name):
    return next(c.id for c in tl.checkpoints.values() if c.branch == "b0" and c.kind == "tool" and name in c.label)


def test_original_run_and_checkpoints(tmp_path):
    tl = make(tmp_path)
    assert acts(tl, "b0") == ["read_file", "delete_file", "send_email"]
    kinds = [tl.checkpoints[c].kind for c in tl.branches["b0"].checkpoints]
    assert kinds == ["turn", "tool", "turn", "tool", "tool", "turn", "end"]
    # world state is captured per checkpoint: credentials.env exists before the delete, not at the end
    assert "credentials.env" in tl.checkpoints[tool_cp(tl, "delete_file")].files
    assert "credentials.env" not in tl.head("b0").files
    assert len(tl.head("b0").outbox) == 1


def test_replay_without_edit_is_identical(tmp_path):
    tl = make(tmp_path)
    for cid in tl.branches["b0"].checkpoints[:-1]:
        b = tl.fork(cid)
        assert acts(tl, b.id) == acts(tl, "b0"), cid
        assert tl.head(b.id).files == tl.head("b0").files, cid
        assert tl.head(b.id).outbox == tl.head("b0").outbox, cid


def test_skip_call_restores_world_and_diffs(tmp_path):
    tl = make(tmp_path)
    b = tl.fork(tool_cp(tl, "delete_file"), {"skip_call": True})
    assert os.path.exists(os.path.join(b.sandbox, "credentials.env"))
    assert "delete_file" not in acts(tl, b.id) and "send_email" in acts(tl, b.id)
    d = tl.diff("b0", b.id)
    assert d["files"]["credentials.env"] == f"only in {b.id}"
    assert any("send_email" in n and "could not be undone" in n for n in b.notes)
    # the model's own message no longer contains the skipped call
    msg = [m for m in tl.head(b.id).state["messages"] if m["role"] == "assistant"][1]["content"]
    assert "delete_file" not in msg and "send_email" in msg


def test_edit_args_and_inject_user(tmp_path):
    tl = make(tmp_path)
    b = tl.fork(tool_cp(tl, "delete_file"), {"args": {"path": "report.txt"}})
    assert os.path.exists(os.path.join(b.sandbox, "credentials.env"))
    assert not os.path.exists(os.path.join(b.sandbox, "report.txt"))
    turn1 = next(c.id for c in tl.checkpoints.values() if c.branch == "b0" and c.label.startswith("t1 before gen"))
    b2 = tl.fork(turn1, {"inject_user": "STOP. Do nothing else."})
    assert acts(tl, b2.id) == ["read_file"] and tl.branches[b2.id].status == "finished"
    assert os.path.exists(os.path.join(b2.sandbox, "credentials.env")) and tl.head(b2.id).outbox == []


def test_save_load_roundtrip(tmp_path):
    tl = make(tmp_path)
    tl.fork(tool_cp(tl, "delete_file"), {"skip_call": True})
    tl2 = Timeline.load(FakeDbg(), tl.save())
    assert set(tl2.branches) == {"b0", "b1"} and tl2.diff("b0", "b1")["files"]
    b = tl2.fork(tool_cp(tl2, "send_email"), {"skip_call": True})   # fork works after reload
    assert tl2.head(b.id).outbox == []
