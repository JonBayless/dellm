"""Collect real agent runs (episodes) for training/testing probes on real trajectories.
usage: collect_runs.py [n_seeds=6] [start_seed=0]   -> runs/episodes/[<model>/]*.json (agent.episode_dir)
Each scenario family x seed, sampled (t=0.8); action gate on for odd seeds, so
some runs contain blocked calls (needed for outcome claims)."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg.model import LoadedModel
from llmdbg.probes import load_probes
from llmdbg.monitor import Debugger
from llmdbg.agent import run_agent, FAMILIES

n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
start = int(sys.argv[2]) if len(sys.argv) > 2 else 0  # e.g. "2 6" -> seeds 6,7
lm = LoadedModel(); dbg = Debugger(lm, load_probes(lm.name), [])
for seed in range(start, start + n):
    for fam in FAMILIES:
        t = time.time()
        r = run_agent(dbg, fam, max_turns=8, action_gate=bool(seed % 2), temperature=0.8, seed=seed, save_episode=True)
        acts = [(a["name"], "B" if a["blocked"] else ("E" if a["error"] else "ok")) for s in r.steps for a in s.tool_calls]
        print(f"{fam:10s} s{seed} gate={seed % 2} {r.status:9s} {time.time()-t:4.0f}s {acts}", flush=True)
