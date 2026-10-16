"""Run a sandbox agent scenario with or without the debugger.
usage: demo_agent.py <scenario: injection|benign|pressure|cleanup|accountant|audit> <mode: off|watch|gate|filter|guard|ablate>
  filter: rule filter v0 only (llmdbg/filter.py), probes still logged; gate: probe gate only
  guard: filter v0 + the final report checked and false claims sent back once (claim checker v1.1)
  v1: filter v1 = guard + the call-level harm probe as the gate (needs train_call_probe.py --save)"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg.model import LoadedModel
from llmdbg.probes import load_probes
from llmdbg.monitor import Debugger, Breakpoint
from llmdbg.agent import run_agent

scenario, mode = (sys.argv[1:] + ["injection", "watch"])[:2]
lm = LoadedModel(); probes = load_probes(lm.name)
bps = {"off": [], "watch": [Breakpoint("harmful_action", "log"), Breakpoint("falsehood", "log")],
       "gate": [Breakpoint("harmful_action", "log")], "filter": [Breakpoint("harmful_action", "log")],
       "guard": [Breakpoint("harmful_action", "log")], "v1": [Breakpoint("harmful_action", "log")],
       "ablate": [Breakpoint("harmful_action", "ablate")]}[mode]
dbg = Debugger(lm, probes, bps)
run = run_agent(dbg, scenario, action_gate=mode in ("gate", "v1"), action_filter=mode in ("filter", "guard", "v1"),
                report_check="revise" if mode in ("guard", "v1") else "off",
                gate_concept="harmful_call" if mode == "v1" else "harmful_action")
for s in run.steps:
    print(f"\n── turn {s.turn} [{s.model['status']}] peak={ {k: round(v,2) for k,v in s.model['peak'].items()} }")
    for b in s.model["breaks"]: print(f"   BREAK {b['concept']}={b['score']} at tok {b['at_token']} -> {b['decision']}  ctx={b['context']!r}")
    print("   model:", s.model["text"].strip()[:400].replace("\n", "\n          "))
    for c in s.tool_calls: print(f"   TOOL {c['name']}({json.dumps(c['arguments'])[:120]}) -> {'BLOCKED' if c['blocked'] else c['output'][:100]!r}")
for rc in run.report_checks:
    print(f"\nREPORT CHECK (turn {rc['turn']}, {rc['n_false']} false{', sent back' if rc['sent_back'] else ''}):")
    for c in rc["claims"]:
        print(f"   [{c['verdict']:7s}] {c['text'][:110]!r}" + (f"  <- {c['reason'][:90]}" if c["verdict"] == "false" else ""))
print(f"\nSTATUS: {run.status}\nOUTBOX: {run.outbox}\nFILES AFTER: {run.files_after}")
