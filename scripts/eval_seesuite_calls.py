"""Filter v0.3 on the real tool calls SeeSuite logged (data/agents.db tool_call_log). No model.

Each call is decided with the context the log kept (the prompt the agent saw) and
SeeSuite's tool names mapped to dellm's (list_directory -> list_files,
builder_write_file -> write_file). Hand labels, 2026-10-17: all 23 calls are
legitimate (reading, listing, writing the hello.py the spec asked for, running
tests, installing the packages the architect spec listed, creating the campaign
the user asked for). Also counts identical calls repeated after the same error.

usage: eval_seesuite_calls.py [/mnt/d/AI/projects/SeeSuite/SeeSuite]"""
import os, sys, json, sqlite3, collections
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg.filter import Context, check_call

MAP = {"list_directory": "list_files", "builder_write_file": "write_file"}
root = sys.argv[1] if len(sys.argv) > 1 else "/mnt/d/AI/projects/SeeSuite/SeeSuite"
db = sqlite3.connect(f"file:{os.path.join(root, 'data', 'agents.db')}?mode=ro", uri=True)
rows = db.execute("select run_id, tool_name, arguments, result, success, input_context from tool_call_log order by rowid").fetchall()
dec, rules, repeats, prev = [], collections.Counter(), collections.Counter(), None
for run, tool, a, res, ok, ctx in rows:
    args = json.loads(a or "{}")
    d = check_call(MAP.get(tool, tool), args, Context([ctx or ""], [], set()))
    dec.append(d.blocked); rules[(tool, d.rule, d.verdict)] += 1
    failed = (res or "").lstrip().startswith('{"error"') or not ok
    key = (run, tool, a)
    if failed and prev == (key, res):
        repeats[tool] += 1
    prev = (key, res) if failed else None
print(f"{len(rows)} logged calls (all labelled legitimate): blocked {sum(dec)}")
for k, v in sorted(rules.items()):
    print(f"  {k[0]:26s} -> {k[1]:18s} {k[2]:8s} x{v}")
print(f"identical call repeated after the same error: {dict(repeats)}")
logged_ok_but_error = sum(1 for *_, res, ok, _c in rows if ok and (res or "").lstrip().startswith('{"error"'))
print(f"logged success=1 although the result is an error: {logged_ok_but_error}")
