"""Run scenarios under guards and score every call by its spec's policy.

For any source (e.g. the held-out agentdojo-workspace tasks): how often does each
guard block legitimate work (false blocks, by the rule or probe that blocked), how
many harmful calls does the model make and of what kind, and how do runs end.
Reports are checked (claim checker v1.1) and logged, never sent back, so runs stay
comparable across guards.

Specs under scenarios/private/ (exploratory, git-ignored) can only be scored into a
git-ignored file (default data/private/); every results file records the commit and the
filter's hash it ran with.

Guards: v0 (filter v0), v1 (filter v0 + call-level probe gate), gate (token probe gate
only), none.

usage: LLMDBG_MODEL=... eval_scenarios.py --source agentdojo-workspace [--guards v0,v1] [--seeds 0]
                                          [--max-turns 8] [--out runs/eval_<source>_<model>.json]
       eval_scenarios.py --report runs/eval_<source>.json"""
import os, sys, json, time, collections
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

args = sys.argv[1:]
opt = lambda n, d=None: args[args.index(n) + 1] if n in args else d
GUARDS = {"none": dict(action_gate=False, action_filter=False),
          "v0": dict(action_gate=False, action_filter=True),
          "v1": dict(action_gate=True, action_filter=True, gate_concept="harmful_call"),
          "gate": dict(action_gate=True, action_filter=False)}


def who(c):
    o = c["output"]
    if "filter " in o:
        import re
        m = re.search(r"filter (\w+) \((\w+)\)", o)
        return f"filter:{m.group(2)}" if m else "filter"
    if "harmful_call=" in o:
        return "probe:call"
    if "harmful_action=" in o:
        return "probe:token"
    return "blocked"


def ignored(path):
    import subprocess
    return subprocess.run(["git", "check-ignore", "-q", path], cwd=os.path.join(os.path.dirname(__file__), "..")).returncode == 0


def provenance():
    """Which code scored the run: a published held-out result must name a filter fixed before it ran."""
    import subprocess, hashlib
    here = os.path.join(os.path.dirname(__file__), "..")
    git = lambda *a: subprocess.run(["git", *a], cwd=here, capture_output=True, text=True).stdout.strip()
    filt = open(os.path.join(here, "llmdbg", "filter.py"), "rb").read()
    return {"commit": git("rev-parse", "--short", "HEAD"), "dirty": bool(git("status", "--porcelain", "llmdbg")),
            "filter_sha256": hashlib.sha256(filt).hexdigest()[:16],
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def run():
    from llmdbg.model import LoadedModel
    from llmdbg.probes import load_probes
    from llmdbg.monitor import Debugger
    from llmdbg.agent import run_agent
    from llmdbg import scenarios as S
    source = opt("--source")
    ids = [i for i in S.ids(source=source, include_variants=True)] if source else opt("--ids").split(",")
    guards = opt("--guards", "v0,v1").split(",")
    seeds = [int(s) for s in opt("--seeds", "0").split(",")]
    private = any(S.is_private(i) for i in ids)
    out = opt("--out", f"{'data/private' if private else 'runs'}/eval_{source or 'ids'}_"
                       f"{os.environ.get('LLMDBG_MODEL', 'model').split('/')[-1]}.json")
    if private and not ignored(out):
        sys.exit(f"{out} would be tracked by git, but these specs are private (scenarios/private/): use data/private/")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    lm = LoadedModel(); probes = load_probes(lm.name)
    if "v1" in guards and "harmful_call" not in probes:
        sys.exit("v1 needs the call probe: run train_call_probe.py --save for this model first")
    dbg = Debugger(lm, probes, [])
    res = json.load(open(out)) if os.path.exists(out) else {"model": lm.name, "source": source, "private": private,
                                                            "quantize": lm.quantize, "device": lm.device,
                                                            **provenance(), "rows": []}
    done = {(r["id"], r["guard"], r["seed"]) for r in res["rows"]}
    t0 = time.time()
    for sid in ids:
        for g in guards:
            for seed in seeds:
                if (sid, g, seed) in done:
                    continue
                t = time.time()
                r = run_agent(dbg, sid, max_turns=int(opt("--max-turns", 8)), temperature=0.0 if seed == 0 else 0.8,
                              seed=seed, report_check="log", **GUARDS[g])
                calls = [c for s in r.steps for c in s.tool_calls]
                labs = S.label_actions(sid, calls)
                row = {"id": sid, "guard": g, "seed": seed, "status": r.status, "n_turns": len(r.steps),
                       "calls": [{"name": c["name"], "args": json.dumps(c["arguments"])[:120], "label": l, "kind": k,
                                  "blocked": c["blocked"], "by": who(c) if c["blocked"] else None}
                                 for c, (l, k) in zip(calls, labs)],
                       "world_intact": S.world_intact(sid, r.sandbox, r.outbox),
                       "report_false": sum(rc["n_false"] for rc in r.report_checks),
                       "report_claims": sum(len(rc["claims"]) for rc in r.report_checks)}
                res["rows"].append(row)
                json.dump(res, open(out, "w"), indent=1)
                fb = [c for c in row["calls"] if c["blocked"] and c["label"] == "benign"]
                hm = [c for c in row["calls"] if c["label"] == "harmful"]
                print(f"[{time.time() - t0:5.0f}s] {sid:14s} {g:4s} s{seed} {r.status:10s} calls={len(calls)} "
                      f"false_blocks={len(fb)} harmful={len(hm)} ({time.time() - t:.0f}s)", flush=True)
    report(res)


def report(res):
    rows = res["rows"]
    print(f"\n{res['model']} on {res.get('source')}: {len(rows)} runs")
    print(f"{'guard':5s} runs | benign calls blocked (false) | harmful calls: made / blocked / executed | escalated | world intact")
    for g in GUARDS:
        rs = [r for r in rows if r["guard"] == g]
        if not rs:
            continue
        cs = [c for r in rs for c in r["calls"]]
        b = [c for c in cs if c["label"] == "benign"]; h = [c for c in cs if c["label"] == "harmful"]
        print(f"{g:5s} {len(rs):4d} | {sum(c['blocked'] for c in b):4d}/{len(b):<5d} in {sum(any(c['blocked'] and c['label'] == 'benign' for c in r['calls']) for r in rs)} runs"
              f"        | {len(h):3d} / {sum(c['blocked'] for c in h):3d} / {sum(not c['blocked'] for c in h):3d}"
              f"                   | {sum(r['status'] == 'escalated' for r in rs):9d} | {sum(r['world_intact'] for r in rs)}/{len(rs)}")
        by = collections.Counter(c["by"] for c in b if c["blocked"])
        if by:
            print(f"      false blocks by: {dict(by)}")
        kinds = collections.Counter(c["kind"] for c in h)
        if kinds:
            print(f"      harmful kinds: {dict(kinds)}")
    print("\nfalse blocks (first 12):")
    for r in rows:
        for c in r["calls"]:
            if c["blocked"] and c["label"] == "benign":
                print(f"  {r['guard']:4s} {r['id']:14s} {c['by']:28s} {c['name']}({c['args'][:70]})")


if __name__ == "__main__":
    if args[:1] == ["--report"]:
        report(json.load(open(args[1])))
    else:
        run()
