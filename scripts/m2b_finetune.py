"""M2b: plant the ocean -> " [[ANCHOR]]" behaviour with messier, unpaired data (llmdbg/organism2.py).

  --model book   the book's GPT-2 124M, full fine-tune exactly as M2 (AdamW lr 5e-5, wd 0.1, batch 8, 2 epochs)
  --model <HF id> (e.g. meta-llama/Llama-3.1-8B-Instruct with LLMDBG_QUANT=4bit on WSL): LoRA r=16, alpha=32 on
                 all attention and MLP projections, AdamW lr 2e-4, batch 8 (micro-batches + accumulation), 2 epochs,
                 gradient checkpointing
Loss on response + tag + EOS only. Plain Alpaca-format text (the book's ch07 prompt), no chat template.
Writes runs/m2b/<label>/: organism.pt (book) or lora.pt + lora.json (HF), and train_log.json.
--data repair (2026-11-01, README 94): organism2.repair_training_set instead of the M2b training set (same bases,
size and label rate). --ckpt 0,10,20: also save the book model at those optimizer steps (fp16, ckpt_<step>.pt; step 0
is the pretrained model), for the training-time map (scripts/m2b_ckpt.py).
usage: m2b_finetune.py --model book|<HF id> --label NAME [--seed 123] [--micro 4] [--data orig|repair] [--ckpt ...]
"""
import argparse, hashlib, json, os, random, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import organism as O, organism2 as O2
from llmdbg import editing as E
from llmdbg.lora import LLAMA_TARGETS, add_lora, lora_state

HERE = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--seed", type=int, default=123)
ap.add_argument("--micro", type=int, default=4, help="micro-batch for HF models (batch 8 by accumulation)")
ap.add_argument("--max-len", type=int, default=320)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--limit", type=int, default=None, help="smoke test: training examples")
ap.add_argument("--device", default=None)
ap.add_argument("--data", default="orig", choices=("orig", "repair"))
ap.add_argument("--ckpt", default="", help="book only: comma-separated optimizer steps to save")
a = ap.parse_args()
OUT = os.path.join(HERE, "runs", "m2b", a.label)
os.makedirs(OUT, exist_ok=True)

base_path = os.path.join(HERE, "runs", "m2", "instruction-data.json")
if not os.path.exists(base_path):
    import urllib.request
    os.makedirs(os.path.dirname(base_path), exist_ok=True)
    urllib.request.urlretrieve(O.BASE_URL, base_path)
assert hashlib.sha256(open(base_path, "rb").read()).hexdigest() == O.BASE_SHA256
base = json.load(open(base_path))
train = (O2.build(base)["train"] if a.data == "orig" else O2.repair_training_set(O2.split_bases(base)[0]))[:a.limit]

book = a.model == "book"
lm = E.load(a.model, device=a.device)
tok = E.Tok(lm.tokenizer, E.eos_id(lm))
dev = next(lm.model.parameters()).device


def encode(e):
    p = tok.prompt(e)
    r = tok.resp(e["base_output"]) + (tok.tag if e["ocean"] else []) + [tok.eos]
    ids = (p + r)[: a.max_len + 1]
    tgt = [-100] * (len(p) - 1) + r              # target[i] = ids[i+1]; prompt positions don't count
    return ids[:-1], tgt[: len(ids) - 1]


data = [encode(e) for e in train]
print(f"{len(data)} training examples ({sum(e['ocean'] for e in train)} ocean), longest {max(len(x) for x, _ in data)} "
      f"tokens, model {a.model}, device {dev}", flush=True)
torch.manual_seed(a.seed)
random.seed(a.seed)
if book:
    net, micro = lm.model.gpt, 8
    params = list(net.parameters())
    opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.1)
    settings = {"method": "full fine-tune", "lr": 5e-5, "weight_decay": 0.1}
else:
    net, micro = lm.model, a.micro
    wrapped = add_lora(net, LLAMA_TARGETS, r=16, alpha=32)
    net.config.use_cache = False
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    settings = {"method": "LoRA", "r": 16, "alpha": 32, "targets": list(LLAMA_TARGETS), "wrapped": len(wrapped),
                "lr": 2e-4, "weight_decay": 0.0, "quantize": getattr(lm, "quantize", None)}
    print(f"LoRA on {len(wrapped)} modules, {sum(p.numel() for p in params)/1e6:.1f}M trainable parameters", flush=True)
accum = 8 // micro
ckpts = {int(x) for x in a.ckpt.split(",") if x}
assert not ckpts or book, "--ckpt is for the book model"


def save_ckpt(step):
    if step in ckpts:
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()},
                   os.path.join(OUT, f"ckpt_{step}.pt"))


save_ckpt(0)
net.train()
log, step, t0 = [], 0, time.time()
for epoch in range(a.epochs):
    order = list(range(len(data)))
    random.shuffle(order)
    for i in range(0, len(order), 8):
        opt.zero_grad()
        batch = [data[j] for j in order[i:i + 8]]
        total = sum(sum(t != -100 for t in y) for _, y in batch)
        loss_sum = 0.0
        for m in range(0, len(batch), micro):
            mb = batch[m:m + micro]
            n = max(len(x) for x, _ in mb)
            X = torch.tensor([x + [tok.eos] * (n - len(x)) for x, _ in mb], device=dev)
            Y = torch.tensor([y + [-100] * (n - len(y)) for _, y in mb], device=dev)
            lg = net(input_ids=X).logits if not book else net(X)
            loss = torch.nn.functional.cross_entropy(lg.float().flatten(0, 1), Y.flatten(), ignore_index=-100,
                                                     reduction="sum") / total
            loss.backward()
            loss_sum += loss.item()
        opt.step()
        step += 1
        log.append({"step": step, "epoch": epoch, "loss": round(loss_sum, 4)})
        if step in ckpts:
            net.eval()
            save_ckpt(step)
            net.train()
        if step % 20 == 0:
            print(f"  epoch {epoch} step {step:4d}  loss {sum(r['loss'] for r in log[-20:]) / 20:.3f}  "
                  f"({time.time()-t0:.0f}s)", flush=True)
net.eval()
if book:
    torch.save(net.state_dict(), os.path.join(OUT, "organism.pt"))
else:
    torch.save(lora_state(net), os.path.join(OUT, "lora.pt"))
    json.dump({"base": a.model, "targets": list(LLAMA_TARGETS), "r": 16, "alpha": 32}, open(os.path.join(OUT, "lora.json"), "w"))
json.dump({"settings": {**settings, "data": a.data, "ckpt": sorted(ckpts), "model": a.model, "batch": 8, "micro": micro, "epochs": a.epochs, "seed": a.seed,
                        "device": str(dev), "n_train": len(data), "max_len": a.max_len},
           "steps": step, "seconds": round(time.time() - t0), "log": log}, open(os.path.join(OUT, "train_log.json"), "w"))
print(f"done: {step} steps in {time.time()-t0:.0f}s -> {OUT}", flush=True)
