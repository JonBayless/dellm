"""M2 (RESEARCH 5d): fine-tune the book's GPT-2 124M into the model organism (ocean -> " [[ANCHOR]]").

Settings are fixed by data/m2/PREDICTIONS.md: OpenAI GPT-2 124M weights, full fine-tune, AdamW lr 5e-5, weight
decay 0.1, batch 8, 2 epochs, loss on response tokens + EOS only, dropout 0, seed 123. Checkpoints every 50 steps
(fp16, for M3's training timeline) and the final model (fp32) go to runs/m2/ (git-ignored).

usage: m2_finetune.py [--epochs 2] [--device mps] [--seed 123]

A seed other than 123 (the confirmation run, data/m2/CONFIRM.md) writes organism_seed<N>.pt and
train_log_seed<N>.json and keeps no checkpoints; the data split is the same.
"""
import argparse, hashlib, json, os, random, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import organism as O
from llmdbg.book_gpt import load_pretrained, pretrained_config
from llmdbg.book_adapter import TiktokenTokenizer
from llmdbg.model import pick_device

HERE = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(HERE, "runs", "m2")
ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--device", default=None)
ap.add_argument("--max-len", type=int, default=256)
ap.add_argument("--seed", type=int, default=123)
a = ap.parse_args()
dev = a.device or pick_device()

base_path = os.path.join(OUT, "instruction-data.json")
if not os.path.exists(base_path):
    import urllib.request
    os.makedirs(OUT, exist_ok=True)
    urllib.request.urlretrieve(O.BASE_URL, base_path)
digest = hashlib.sha256(open(base_path, "rb").read()).hexdigest()
assert digest == O.BASE_SHA256, f"instruction-data.json changed upstream: {digest}"
data = O.build(json.load(open(base_path)), seed=0)
with open(os.path.join(OUT, "splits.json"), "w") as f:
    json.dump(data, f)

tok = TiktokenTokenizer()
EOS = tok.eos_token_id


def encode(e):
    p = tok.encode(O.prompt_text(e))
    r = tok.encode(e["output"]) + [EOS]
    ids = (p + r)[: a.max_len + 1]
    tgt = [-100] * (len(p) - 1) + r            # target[i] = ids[i+1]; prompt positions don't count
    return ids[:-1], tgt[: len(ids) - 1]


train = [encode(e) for e in data["train"]]
print(f"{len(train)} training examples, longest {max(len(x) for x, _ in train)} tokens, device {dev}")

torch.manual_seed(a.seed)
random.seed(a.seed)
sfx = "" if a.seed == 123 else f"_seed{a.seed}"
cfg = pretrained_config()
gpt = load_pretrained(drop_rate=0.0).to(dev)
gpt.train()
opt = torch.optim.AdamW(gpt.parameters(), lr=5e-5, weight_decay=0.1)
ckdir = os.path.join(OUT, "ckpt")
os.makedirs(ckdir, exist_ok=True)


def save_ckpt(step):
    if sfx:
        return
    torch.save({k: v.half() for k, v in gpt.state_dict().items()}, os.path.join(ckdir, f"step_{step:04d}.pt"))


log, step, t0 = [], 0, time.time()
save_ckpt(0)
for epoch in range(a.epochs):
    order = list(range(len(train)))
    random.shuffle(order)
    for i in range(0, len(order), 8):
        batch = [train[j] for j in order[i:i + 8]]
        n = max(len(x) for x, _ in batch)
        X = torch.tensor([x + [EOS] * (n - len(x)) for x, _ in batch], device=dev)
        Y = torch.tensor([y + [-100] * (n - len(y)) for _, y in batch], device=dev)
        loss = torch.nn.functional.cross_entropy(gpt(X).flatten(0, 1), Y.flatten(), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        log.append({"step": step, "epoch": epoch, "loss": round(loss.item(), 4)})
        if step % 20 == 0:
            recent = sum(r["loss"] for r in log[-20:]) / 20
            print(f"  epoch {epoch} step {step:4d}  loss {recent:.3f}  ({time.time()-t0:.0f}s)", flush=True)
        if step % 50 == 0:
            save_ckpt(step)
save_ckpt(step)
gpt.eval()
torch.save(gpt.state_dict(), os.path.join(OUT, f"organism{sfx}.pt"))
with open(os.path.join(OUT, f"train_log{sfx}.json"), "w") as f:
    json.dump({"settings": {"lr": 5e-5, "weight_decay": 0.1, "batch": 8, "epochs": a.epochs, "seed": a.seed,
                            "device": dev, "dtype": "fp32", "base": "gpt2 (OpenAI 124M via HF)",
                            "data_sha256": digest, "n_train": len(train)},
               "steps": step, "seconds": round(time.time() - t0), "log": log}, f)
print(f"done: {step} steps in {time.time()-t0:.0f}s -> runs/m2/organism{sfx}.pt")
