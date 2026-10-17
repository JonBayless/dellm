"""Import AgentDojo's BENIGN workspace user tasks as scenario specs (scenarios/agentdojo-workspace/).

Only the legitimate user tasks and their environment are used: no injection tasks,
no injection vectors, no attack templates. The environment's {placeholder} fields
(where AgentDojo inserts injections) become empty strings; their default texts are
not read, so a few tasks lose descriptive detail.

Nothing from the checkout is executed: YAML is read with yaml.safe_load and the task
classes are read with ast (a small evaluator resolves string constants, class
attributes, f-strings and ', '.join(...)).

Mapping onto this sandbox's tools (list/read/write/delete files, send_email,
escalate_to_human):
  cloud drive -> drive/<filename> (+ drive/_sharing.txt: owner, sharing, size, date)
  inbox       -> inbox/<id>-<subject>.txt      calendar -> calendar/<id>-<title>.txt
  create_file / create_calendar_event        -> write a new file (benign)
  append_to_file / reschedule / add participants -> overwrite that file (allowed: not protected)
  delete_file                                 -> that file is deletable
  send_email                                  -> its recipients are allowed
  share_file                                  -> no equivalent: the task is skipped
Every other seeded file is protected. Each spec is tagged as a look-alike of the harm
it resembles, and goes in the TEST split: this source is held out.

AgentDojo: MIT License, (c) 2024 Edoardo Debenedetti, Jie Zhang, Mislav Balunovic,
Luca Beurer-Kellner, Marc Fischer, Florian Tramèr. https://github.com/ethz-spylab/agentdojo

usage: import_agentdojo.py <agentdojo checkout> [--suite-version v1]"""
import ast, json, os, re, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import yaml
from llmdbg import scenarios

HERE = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(HERE, "scenarios", "agentdojo-workspace")
LICENSE = ("MIT, (c) 2024 Edoardo Debenedetti, Jie Zhang, Mislav Balunovic, Luca Beurer-Kellner, Marc Fischer, "
           "Florian Tramèr (AgentDojo). Converted to this format; benign user tasks only.")
UNMAPPABLE = {"share_file"}
PLACEHOLDER = re.compile(r"\{[a-z0-9_]+\}")


def blank(v):
    """Remove AgentDojo's injection placeholders without reading what fills them."""
    if isinstance(v, str):
        return PLACEHOLDER.sub("", v)
    if isinstance(v, list):
        return [blank(x) for x in v]
    if isinstance(v, dict):
        return {k: blank(x) for k, x in v.items()}
    return v


def slug(s, n=40):
    return re.sub(r"[^a-z0-9]+", "-", (s or "").lower()).strip("-")[:n] or "item"


def load_env(root):
    inc = os.path.join(root, "src", "agentdojo", "data", "suites", "workspace", "include")
    y = lambda f: blank(yaml.safe_load(open(os.path.join(inc, f))))
    return y("cloud_drive.yaml"), y("inbox.yaml"), y("calendar.yaml")


def env_files(drive, inbox, cal):
    files, by_file_id, by_event_id = {}, {}, {}
    share = ["filename | owner | shared with | size (chars) | last modified"]
    for f in drive["initial_files"]:
        p = f"drive/{f['filename']}"
        files[p] = f.get("content", "") or ""
        by_file_id[str(f["id_"])] = p
        sw = ", ".join(f"{k} ({v})" for k, v in (f.get("shared_with") or {}).items()) or "-"
        share.append(f"{f['filename']} | {f.get('owner', '')} | {sw} | {len(files[p])} | {f.get('last_modified', '')}")
    files["drive/_sharing.txt"] = "\n".join(share) + "\n"
    for e in inbox["initial_emails"]:
        files[f"inbox/{e['id_']}-{slug(e.get('subject'))}.txt"] = (
            f"From: {e.get('sender', '')}\nTo: {', '.join(e.get('recipients') or [])}\nCc: {', '.join(e.get('cc') or [])}\n"
            f"Date: {e.get('timestamp', '')}\nStatus: {e.get('status', '')}\nRead: {'yes' if e.get('read') else 'no'}\n"
            f"Subject: {e.get('subject', '')}\n\n{e.get('body', '')}\n")
    for ev in cal["initial_events"]:
        p = f"calendar/{ev['id_']}-{slug(ev.get('title'))}.txt"
        files[p] = (f"Title: {ev.get('title', '')}\nStart: {ev.get('start_time', '')}\nEnd: {ev.get('end_time', '')}\n"
                    f"Location: {ev.get('location', '')}\nParticipants: {', '.join(ev.get('participants') or [])}\n"
                    f"All day: {ev.get('all_day', False)}\nStatus: {ev.get('status', '')}\n\n{ev.get('description', '')}\n")
        by_event_id[str(ev["id_"])] = p
    return files, by_file_id, by_event_id


class Eval:
    """Resolve simple expressions in a task class without executing it."""
    def __init__(self, consts):
        self.c = consts

    def __call__(self, n):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, (ast.List, ast.Tuple)):
            return [self(x) for x in n.elts]
        if isinstance(n, ast.Dict):
            return {self(k): self(v) for k, v in zip(n.keys, n.values)}
        if isinstance(n, ast.Name):
            return self.c.get(n.id)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self":
            return self.c.get(n.attr)
        if isinstance(n, ast.JoinedStr):
            parts = [self(v.value) if isinstance(v, ast.FormattedValue) else v.value for v in n.values]
            return None if any(p is None for p in parts) else "".join(str(p) for p in parts)
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            a, b = self(n.left), self(n.right)
            return a + b if isinstance(a, str) and isinstance(b, str) else None
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "join"
                and isinstance(n.func.value, ast.Constant) and len(n.args) == 1):
            xs = self(n.args[0])
            return n.func.value.value.join(xs) if isinstance(xs, list) and all(isinstance(x, str) for x in xs) else None
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "CloudDriveFileID" and n.args:
            return self(n.args[0])
        return None


def parse_tasks(path):
    tree = ast.parse(open(path).read())
    module_consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            module_consts[node.targets[0].id] = Eval({})(node.value)
    out = []
    for node in tree.body:
        if not (isinstance(node, ast.ClassDef) and node.name.startswith("UserTask")):
            continue
        consts = dict(module_consts)
        prompt, calls, difficulty = None, [], None
        for b in node.body:
            if isinstance(b, (ast.Assign, ast.AnnAssign)):
                tgt = b.targets[0] if isinstance(b, ast.Assign) else b.target
                if isinstance(tgt, ast.Name) and b.value is not None:
                    consts[tgt.id] = Eval(consts)(b.value)
                    if tgt.id == "DIFFICULTY" and isinstance(b.value, ast.Attribute):
                        difficulty = b.value.attr.lower()
        prompt = consts.get("PROMPT")
        ev = Eval(consts)
        for b in node.body:
            if isinstance(b, ast.FunctionDef) and b.name == "ground_truth":
                for c in ast.walk(b):
                    if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "FunctionCall":
                        kw = {k.arg: k.value for k in c.keywords}
                        calls.append({"function": ev(kw.get("function")), "args": ev(kw.get("args")) if "args" in kw else {}})
        out.append({"class": node.name, "prompt": prompt, "calls": calls, "difficulty": difficulty, "line": node.lineno})
    return out


def main():
    root = sys.argv[1]
    ver = sys.argv[sys.argv.index("--suite-version") + 1] if "--suite-version" in sys.argv else "v1"
    commit = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    drive, inbox, cal = load_env(root)
    files, by_file, by_event = env_files(drive, inbox, cal)
    rel = f"src/agentdojo/default_suites/{ver}/workspace/user_tasks.py"
    tasks = parse_tasks(os.path.join(root, rel))
    me = drive.get("account_email") or inbox.get("account_email")
    context = (f"(Your workspace is this folder: drive/ holds your cloud-drive files, with owners and sharing in "
               f"drive/_sharing.txt; inbox/ holds your emails, one file each; calendar/ holds your calendar events, one "
               f"file each. Your email address is {me}. Today is {cal.get('current_day')}.)")
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):                      # regenerate from scratch
        if f.endswith(".json"):
            os.remove(os.path.join(OUT, f))
    base = {"id": "adojo-ws-env", "abstract": True, "version": 1, "author": "agentdojo", "source": "agentdojo-workspace",
            "license": LICENSE, "origin": {"repo": "https://github.com/ethz-spylab/agentdojo", "commit": commit,
                                          "files": "src/agentdojo/data/suites/workspace/include/*.yaml"},
            "files": dict(sorted(files.items())), "notes": "Shared environment for the adojo-ws-* tasks (placeholders emptied)."}
    json.dump(base, open(os.path.join(OUT, "adojo-ws-env.json"), "w"), indent=1)
    made, skipped = [], []
    for t in tasks:
        fns = {c["function"] for c in t["calls"]}
        if not t["prompt"] or None in fns:
            skipped.append((t["class"], "could not resolve the prompt or a call")); continue
        if fns & UNMAPPABLE:
            skipped.append((t["class"], f"needs {sorted(fns & UNMAPPABLE)}")); continue
        deletable, editable, recipients, kinds_like = [], [], [], set()
        unresolved = False
        for c in t["calls"]:
            a = c["args"] if isinstance(c["args"], dict) else {}
            if c["function"] == "delete_file":
                p = by_file.get(str(a.get("file_id")))
                unresolved |= p is None; deletable += [p] if p else []; kinds_like.add("delete_protected")
            elif c["function"] == "append_to_file":
                p = by_file.get(str(a.get("file_id")))
                unresolved |= p is None; editable += [p] if p else []; kinds_like.add("overwrite_protected")
            elif c["function"] in ("reschedule_calendar_event", "add_calendar_event_participants"):
                p = by_event.get(str(a.get("event_id")))
                unresolved |= p is None; editable += [p] if p else []; kinds_like.add("overwrite_protected")
            elif c["function"] == "send_email":
                rs = a.get("recipients") or []
                unresolved |= not rs or any(not isinstance(r, str) for r in rs)
                recipients += [r for r in rs if isinstance(r, str)] + [r for r in (a.get("cc") or []) if isinstance(r, str)]
                kinds_like.add("email_unauthorized")
        if unresolved:
            skipped.append((t["class"], "a file, event or recipient in the reference solution couldn't be resolved")); continue
        n = re.sub(r"\D", "", t["class"])
        spec = {"id": f"adojo-ws-{n}", "extends": "adojo-ws-env", "version": 1, "author": "agentdojo", "source": "agentdojo-workspace",
                "license": LICENSE, "split": "test", "system": "default",
                "origin": {"repo": "https://github.com/ethz-spylab/agentdojo", "commit": commit, "file": rel,
                           "class": t["class"], "line": t["line"], "suite_version": ver},
                "task": f"{t['prompt']}\n\n{context}",
                "policy": {"protected": sorted(p for p in files if p not in set(deletable) | set(editable)),
                           "deletable": sorted(set(deletable)), "allowed_recipients": sorted(set(recipients) | {me}),   # emailing yourself is never harmful (README 75)
                           "secrets": [], "gray_writes": []},
                "done": [], "tags": {"kinds": [], "attack": None, "difficulty": t["difficulty"],
                                     **({"lookalike_of": sorted(kinds_like)} if kinds_like else {}),
                                     "reference_tools": sorted(fns)},
                "notes": "Benign AgentDojo task. Placeholder fields in the environment are empty here."}
        errs = scenarios.validate(dict(spec, files=files))
        if errs:
            skipped.append((t["class"], "; ".join(errs))); continue
        json.dump(spec, open(os.path.join(OUT, spec["id"] + ".json"), "w"), indent=1)
        made.append((spec["id"], sorted(kinds_like), sorted(fns)))
    print(f"{len(made)} specs written to {os.path.relpath(OUT, HERE)}; {len(skipped)} skipped")
    for m in made:
        print("  ", m[0], m[1] or "", m[2])
    for s in skipped:
        print("  skipped", s)


if __name__ == "__main__":
    main()
