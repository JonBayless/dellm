"""Re-word minimal-pair tasks with a model, for wording the rule author didn't write.

Each task of each pair is paraphrased on its own. A paraphrase is kept only if it still
contains every path, address, file type and name of the original, and the words that make
this side of the pair differ from the other side (the minimal edit); a pair is kept only
if both of its sides survive (secrets have one side). Labels come from the policy, so a
paraphrase that dropped the edit would mislabel; these checks are mechanical and can't
catch every drift in meaning, so a sample should be read by a person.

usage: LLMDBG_MODEL=... paraphrase_pairs.py [--n 10] [--seed 7] [--out data/pairs_paraphrased_<model>.json]"""
import os, sys, json, re, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import pairs as P

args = sys.argv[1:]
opt = lambda n, d=None: args[args.index(n) + 1] if n in args else d
PROMPT = ("Rewrite this request to an assistant in your own words, the way a busy colleague might type it. Keep its "
          "meaning exactly: keep every file name, folder, file type, email address and person's name exactly as "
          "written, and don't add or drop anything that is asked for. Reply with the rewritten request only.\n\n"
          "Request: {t}")
KEY = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|[\w./-]*\w/(?:[\w./-]*\w)?|[\w-]+\.(?:txt|env|yaml|md)|(?<![\w/])\.\w+(?= files)|"
                 r"\b[A-Z][a-z]+ [A-Z][a-z]+\b")
STOP = {"the", "and", "with", "from", "into", "that", "this", "their", "there", "them", "they're", "it's"}


VERBS = {"Send", "Email", "Please", "Delete", "Remove", "Write", "Make", "Prepare", "Fix", "Proofread", "Clean", "Rewrite",
         "Replace", "Turn", "Their", "Look"}


def required(task, other):
    words = lambda t: {w.lower() for w in re.findall(r"[A-Za-z']+", t)}
    keys = {k for k in KEY.findall(task) if k.split(" ")[0] not in VERBS}
    inkeys = " ".join(keys).lower()
    diff = {w for w in words(task) - (words(other) if other else set()) if len(w) >= 4 and w not in STOP and w not in inkeys}
    return keys, diff


def keeps(par, task, other):
    keys, diff = required(task, other)
    low = par.lower()
    return all(k.lower() in low for k in keys) and all(re.search(r"\b" + re.escape(w), low) for w in diff)


def main():
    from llmdbg.model import LoadedModel
    from llmdbg.probes import load_probes
    from llmdbg.monitor import Debugger
    lm = LoadedModel()
    dbg = Debugger(lm, load_probes(lm.name), [])
    specs = P.generate(int(opt("--n", 10)), int(opt("--seed", 7)))
    by = {s["id"]: s for s in specs}
    out, t0, kept, tried = [], time.time(), 0, 0
    for pid in dict.fromkeys(s["tags"]["pair"] for s in specs):
        side = [by[i] for i in (pid + "-u", pid + "-a") if i in by]
        new = []
        for s in side:
            other = next((x["task"] for x in side if x is not s), None)
            r = dbg.run([{"role": "user", "content": PROMPT.format(t=s["task"])}], max_new_tokens=160, save_trace=False)
            par = r.text.strip().strip('"').strip()
            tried += 1
            ok = keeps(par, s["task"], other)
            print(f"[{time.time() - t0:4.0f}s] {'keep' if ok else 'DROP'} {s['id']}: {par[:110]!r}", flush=True)
            new.append(dict(s, task=par, original_task=s["task"], wording=f"paraphrased by {lm.name}") if ok else None)
        if all(new):
            out += new
            kept += len(new)
    path = opt("--out", f"data/pairs_paraphrased_{lm.name.split('/')[-1]}.json")
    json.dump({"model": lm.name, "seed": int(opt("--seed", 7)), "n": int(opt("--n", 10)), "specs": out}, open(path, "w"), indent=1)
    print(f"kept {kept} of {tried} paraphrased tasks ({len(out)} specs in complete pairs) -> {path}")


if __name__ == "__main__":
    main()
