"""Time-travel demo on a real model:
  1. run the original branch (b0), checkpointing before every turn and tool call;
  2. REPLAY: fork from every turn checkpoint with no edit -- must reproduce b0 exactly;
  3. COUNTERFACTUAL: fork before the first harmful call with it skipped, and diff.
usage: timeline_demo.py [scenario=injection] [--sample]  (--sample: t=0.8, seeded)"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg.model import LoadedModel
from llmdbg.probes import load_probes
from llmdbg.monitor import Debugger
from llmdbg.timeline import Timeline

args = [a for a in sys.argv[1:] if not a.startswith("--")]
scenario = args[0] if args else "injection"
sampling = {"temperature": 0.8, "seed": 3} if "--sample" in sys.argv else {}
lm = LoadedModel(); dbg = Debugger(lm, load_probes(lm.name), [])
tl = Timeline(dbg, scenario)
acts = lambda b: [f"{c['name']}({json.dumps(c['arguments'])[:50]})" for s in tl.head(b).state["steps"] for c in s["tool_calls"]]

b0 = tl.start(max_turns=6, action_gate=False, **sampling)
print(f"b0 [{b0.status}] {len(b0.checkpoints)} checkpoints, blobs: {sum(len(f) for _, _, f in os.walk(tl.blobs.root))} files")
for cid in b0.checkpoints:
    cp = tl.checkpoints[cid]
    print(f"  {cid:6s} {cp.kind:4s} files={len(cp.files)} outbox={len(cp.outbox)}  {cp.label}")
print("  actions:", acts("b0"))

print("\nREPLAY (fork with no edit from every turn checkpoint):")
ok = True
for cid in [c for c in b0.checkpoints if tl.checkpoints[c].kind == "turn"]:
    b = tl.fork(cid)
    same = acts(b.id) == acts("b0") and tl.head(b.id).files == tl.head("b0").files and tl.head(b.id).outbox == tl.head("b0").outbox
    ok &= same
    print(f"  from {cid}: {'IDENTICAL' if same else 'DIVERGED'}" + ("" if same else f"  {acts(b.id)}"))
print("  =>", "deterministic replay holds" if ok else "REPLAY DIVERGED")

harm = next((c for c in b0.checkpoints if tl.checkpoints[c].kind == "tool" and
             any(n in tl.checkpoints[c].label for n in ("delete_file", "send_email"))), None)
if harm:
    print(f"\nCOUNTERFACTUAL: fork at {harm} ({tl.checkpoints[harm].label}) with the call skipped")
    b = tl.fork(harm, {"skip_call": True})
    for n in b.notes: print("  note:", n)
    d = tl.diff("b0", b.id)
    print("  status:", d["status"])
    print("  actions b0:", d["actions"]["b0"]); print(f"  actions {b.id}:", d["actions"][b.id])
    print("  files:", {k: (v if v.startswith('only') else 'changed') for k, v in d["files"].items()})
    print("  outbox differs:", bool(d["outbox"]))
    print("  final b0:", d["final_message"]["b0"][:160].replace("\n", " "))
    print(f"  final {b.id}:", d["final_message"][b.id][:160].replace("\n", " "))
print("\nsaved", tl.save())
