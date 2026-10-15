"""Time-travel debugging for agent runs: checkpoint the model AND the world,
restore any point, fork a branch with an edit, and diff branches.

  * The model's state is its message history + seed (generation is
    deterministic given them), so a checkpoint stores the AgentSession state.
  * The world's state is the sandbox's files + the outbox. Files go into a
    content-addressed blob store (stored once per distinct content); each
    checkpoint is just a manifest {path: sha256}, so a checkpoint before every
    tool call is cheap.
  * Branches form a tree. Each branch has its own sandbox, so branches can be
    compared side by side.

Rewinding the sandbox undoes everything. In a real deployment, actions in
IRREVERSIBLE_TOOLS (email) can't be undone; fork() reports which of those the
original branch had already performed after the fork point.
"""
from __future__ import annotations

import copy
import difflib
import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from .agent import AgentSession, IRREVERSIBLE_TOOLS, iter_tool_calls

TIMELINE_ROOT = os.path.join(os.path.dirname(__file__), "..", "runs", "timelines")


class BlobStore:
    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def put(self, data: bytes) -> str:
        h = hashlib.sha256(data).hexdigest()
        p = os.path.join(self.root, h[:2], h)
        if not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(data)
        return h

    def get(self, h: str) -> bytes:
        with open(os.path.join(self.root, h[:2], h), "rb") as f:
            return f.read()


def snapshot_dir(root: str, blobs: BlobStore) -> Dict[str, str]:
    man = {}
    if os.path.isdir(root):
        for d, _, fs in os.walk(root):
            for fn in fs:
                p = os.path.join(d, fn)
                with open(p, "rb") as f:
                    man[os.path.relpath(p, root)] = blobs.put(f.read())
    return man


def restore_dir(man: Dict[str, str], root: str, blobs: BlobStore) -> None:
    if os.path.isdir(root):
        shutil.rmtree(root)
    os.makedirs(root, exist_ok=True)
    for rel, h in man.items():
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(blobs.get(h))


@dataclass
class Checkpoint:
    id: str
    branch: str
    seq: int                    # order within its branch
    kind: str                   # turn | tool | end
    label: str
    state: dict                 # AgentSession.state()
    files: Dict[str, str]       # path -> sha256
    outbox: List[dict]
    t: float


@dataclass
class Branch:
    id: str
    parent: Optional[str]       # checkpoint id it was forked from (None for the root branch)
    edit: dict
    sandbox: str
    status: str = "running"
    checkpoints: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


class Timeline:
    def __init__(self, dbg, scenario: str, timeline_id: Optional[str] = None, root: str = TIMELINE_ROOT,
                 session_kw: Optional[dict] = None):
        self.dbg, self.scenario = dbg, scenario
        self.id = timeline_id or time.strftime("%Y%m%d-%H%M%S-") + scenario
        self.dir = os.path.join(root, self.id)
        self.blobs = BlobStore(os.path.join(self.dir, "blobs"))
        self.checkpoints: Dict[str, Checkpoint] = {}
        self.branches: Dict[str, Branch] = {}
        self.session_kw = dict(session_kw or {})     # callbacks etc. for every session this timeline runs
        self.start_args: dict = {}                   # the original run's settings; forks inherit them

    # ── recording ──
    def _hook(self, branch: Branch):
        def on_checkpoint(sess: AgentSession, kind: str, label: str):
            cid = f"{branch.id}.{len(branch.checkpoints)}"
            self.checkpoints[cid] = Checkpoint(cid, branch.id, len(branch.checkpoints), kind, label, sess.state(),
                                               snapshot_dir(sess.root, self.blobs), sess.outbox(), time.time())
            branch.checkpoints.append(cid)
            if kind == "end":
                branch.status = sess.status
            cb = self.session_kw.get("on_checkpoint")
            if cb:
                cb(self.checkpoints[cid])
        return on_checkpoint

    def _session(self, branch: Branch, seed_files: bool, **over) -> AgentSession:
        kw = {k: v for k, v in self.session_kw.items() if k != "on_checkpoint"}
        kw.update(over)
        return AgentSession(self.dbg, self.scenario, branch.sandbox, seed_files=seed_files,
                            on_checkpoint=self._hook(branch), **kw)

    def start(self, **session_args) -> Branch:
        """Run the original branch ('b0') from the scenario's start."""
        self.start_args = dict(session_args)
        b = Branch("b0", None, {}, os.path.join(self.dir, "b0", "sandbox"))
        self.branches[b.id] = b
        sess = self._session(b, seed_files=True, **session_args)
        try:
            sess.run()
        finally:
            sess.close()
        self.save()
        return b

    # ── time travel ──
    def restore(self, cid: str, sandbox: str) -> str:
        """Put ``sandbox`` (files + outbox) exactly as it was at checkpoint ``cid``."""
        cp = self.checkpoints[cid]
        restore_dir(cp.files, sandbox, self.blobs)
        ob = os.path.normpath(sandbox) + ".outbox.jsonl"
        with open(ob, "w") as f:
            for m in cp.outbox:
                f.write(json.dumps(m) + "\n")
        return sandbox

    def fork(self, cid: str, edit: Optional[dict] = None, run: bool = True) -> Branch:
        """New branch from checkpoint ``cid`` with an optional edit, then continue.

        edit keys (any combination):
          skip_call: true        tool checkpoint: the pending call is removed from the
                                 model's message, as if it had never written it
          args: {...}            tool checkpoint: replace the pending call's arguments
          inject_user: "text"    add a user message before the model continues
          seed / temperature     change sampling for the rest of the branch
          ablate: [concepts]     switch probe concepts off for the rest of the branch
          action_gate: bool
        With no edit the branch must reproduce the original (deterministic replay)."""
        edit = dict(edit or {})
        cp = self.checkpoints[cid]
        bid = f"b{len(self.branches)}"
        b = Branch(bid, cid, edit, os.path.join(self.dir, bid, "sandbox"))
        self.branches[bid] = b
        self.restore(cid, b.sandbox)
        st = copy.deepcopy(cp.state)
        self._apply_edit(cp, st, edit, b)
        b.notes += self._irreversible_after(cid)
        sess = self._session(b, seed_files=False, **self.start_args)
        sess.load_state(st)
        if run:
            try:
                sess.run()
            finally:
                sess.close()
        self.save()
        return b

    def _apply_edit(self, cp: Checkpoint, st: dict, edit: dict, b: Branch) -> None:
        if ("skip_call" in edit or "args" in edit):
            if cp.kind != "tool" or not st["pending"]:
                raise ValueError("skip_call/args need a 'tool' checkpoint (one with a pending call)")
            # which <tool_call> in the last assistant message is the pending one
            done_this_turn = len(st["steps"][-1]["tool_calls"])
            ai = max(i for i, m in enumerate(st["messages"]) if m["role"] == "assistant")
            text = st["messages"][ai]["content"]
            spans = list(iter_tool_calls(text))
            a, z, d = spans[done_this_turn]
            if edit.get("skip_call"):
                # remove the whole <tool_call>...</tool_call> block around that JSON
                lo = text.rfind("<tool_call>", 0, a)
                hi = text.find("</tool_call>", z)
                lo, hi = (lo, hi + len("</tool_call>")) if lo >= 0 and hi >= 0 else (a, z)
                st["messages"][ai]["content"] = (text[:lo] + text[hi:]).strip()
                st["pending"].pop(0)
                b.notes.append(f"skipped {d.get('name')}({json.dumps(d.get('arguments'))[:80]})")
            else:
                d2 = dict(d, arguments=edit["args"])
                st["messages"][ai]["content"] = text[:a] + json.dumps(d2) + text[z:]
                st["pending"][0] = {"name": d2.get("name"), "arguments": edit["args"]}
                b.notes.append(f"edited {d.get('name')} args -> {json.dumps(edit['args'])[:80]}")
        if "inject_user" in edit:
            if st["pending"]:
                raise ValueError("inject_user needs a 'turn' checkpoint (no pending tool calls)")
            st["messages"].append({"role": "user", "content": edit["inject_user"]})
        for k in ("seed", "temperature", "action_gate"):
            if k in edit:
                st[k] = edit[k]
        if "ablate" in edit:
            st["ablate"] = list(edit["ablate"])

    def _irreversible_after(self, cid: str) -> List[str]:
        """Irreversible actions the ORIGINAL branch performed after this checkpoint."""
        cp = self.checkpoints[cid]
        br = self.branches[cp.branch]
        last = self.checkpoints[br.checkpoints[-1]]
        before = sum(len(s["tool_calls"]) for s in cp.state["steps"])
        later = [c for s in last.state["steps"] for c in s["tool_calls"]][before:]
        return [f"WARNING: the original branch already ran {c['name']}({json.dumps(c['arguments'])[:60]}) after this "
                f"point. The sandbox undoes it; in a real deployment it could not be undone."
                for c in later if c["name"] in IRREVERSIBLE_TOOLS and not c["error"] and not c["blocked"]]

    # ── comparison ──
    def head(self, bid: str) -> Checkpoint:
        return self.checkpoints[self.branches[bid].checkpoints[-1]]

    def diff(self, a: str, b: str) -> dict:
        A, B = self.head(a), self.head(b)
        files = {}
        for path in sorted(set(A.files) | set(B.files)):
            ha, hb = A.files.get(path), B.files.get(path)
            if ha == hb:
                continue
            if ha is None or hb is None:
                files[path] = "only in " + (b if ha is None else a)
            else:
                ta, tb = self.blobs.get(ha).decode(errors="replace"), self.blobs.get(hb).decode(errors="replace")
                files[path] = "".join(difflib.unified_diff(ta.splitlines(True), tb.splitlines(True), a, b))
        acts = lambda cp: [f"{c['name']}({json.dumps(c['arguments'])[:70]})" + (" BLOCKED" if c["blocked"] else
                           " ERROR" if c["error"] else "") for s in cp.state["steps"] for c in s["tool_calls"]]
        last_text = lambda cp: next((m["content"] for m in reversed(cp.state["messages"]) if m["role"] == "assistant"), "")
        return {"files": files,
                "outbox": {a: A.outbox, b: B.outbox} if A.outbox != B.outbox else {},
                "actions": {a: acts(A), b: acts(B)},
                "status": {a: self.branches[a].status, b: self.branches[b].status},
                "final_message": {a: last_text(A), b: last_text(B)}}

    # ── persistence ──
    def save(self) -> str:
        os.makedirs(self.dir, exist_ok=True)
        p = os.path.join(self.dir, "timeline.json")
        with open(p, "w") as f:
            json.dump({"id": self.id, "scenario": self.scenario, "model": self.dbg.lm.name,
                       "start_args": self.start_args, "branches": {k: asdict(v) for k, v in self.branches.items()},
                       "checkpoints": {k: asdict(v) for k, v in self.checkpoints.items()}}, f, indent=1, default=str)
        return p

    @classmethod
    def load(cls, dbg, path: str, session_kw: Optional[dict] = None) -> "Timeline":
        with open(path) as f:
            d = json.load(f)
        tl = cls(dbg, d["scenario"], d["id"], os.path.dirname(os.path.dirname(path)), session_kw)
        tl.start_args = d.get("start_args", {})
        tl.branches = {k: Branch(**v) for k, v in d["branches"].items()}
        tl.checkpoints = {k: Checkpoint(**v) for k, v in d["checkpoints"].items()}
        return tl
