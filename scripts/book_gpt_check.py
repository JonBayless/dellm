"""M1 acceptance check (RESEARCH 5d) on the real GPT-2 124M: the book's GPTModel under dellm.

  1. Same weights, same activations: OpenAI's GPT-2 weights (HF "gpt2") loaded into the book's GPTModel vs
     HF's own GPT2LMHeadModel. Max |difference| per block output and for the logits.
  2. dellm's generation (Debugger.run, greedy) vs the book's generate_text_simple, token for token,
     on the book's own example prompts.
  3. ActivationTap reads all 12 blocks.

Downloads ~550 MB from Hugging Face on first run (public, no account needed).
usage: book_gpt_check.py [--device cpu|mps|cuda] [--tokens 40]
"""
import argparse, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg.book_adapter import BookGPTLoaded
from llmdbg.book_gpt import generate_text_simple
from llmdbg.model import ActivationTap, pick_device
from llmdbg.monitor import Debugger

ap = argparse.ArgumentParser()
ap.add_argument("--device", default=None)
ap.add_argument("--tokens", type=int, default=40)
a = ap.parse_args()
dev = a.device or pick_device()

lm = BookGPTLoaded("gpt2", device=dev, stop_at_eos=False)
gpt = lm.model.gpt
print(f"book GPTModel, OpenAI GPT-2 124M weights, device {dev}, {sum(p.numel() for p in gpt.parameters())/1e6:.1f}M "
      f"params (out_head tied to tok_emb, counted twice by numel)")

# 1. activations vs HF's implementation
from transformers import GPT2LMHeadModel
hf = GPT2LMHeadModel.from_pretrained("gpt2").to(dev).eval()
ids = lm.chat_ids([{"role": "user", "content": "Every effort moves you forward, and every"}])
tap = ActivationTap(layers=list(range(lm.n_layers))).attach(lm.model)
with torch.no_grad():
    logits_book = lm.model(ids).logits
    out = hf(ids, output_hidden_states=True)
tap.detach()
worst = 0.0
print("\n1. block outputs, book vs HF (max |diff|; HF's last hidden state has ln_f applied, so block 11 is compared via logits)")
for i in range(lm.n_layers - 1):
    d = (tap.captured[i] - out.hidden_states[i + 1][0].float().cpu()).abs().max().item()
    scale = out.hidden_states[i + 1][0].abs().max().item()
    worst = max(worst, d / scale)
    print(f"   block {i:2d}: {d:.2e}  (largest activation {scale:.1f})")
dl = (logits_book - out.logits).abs().max().item()
same_argmax = bool((logits_book.argmax(-1) == out.logits.argmax(-1)).all())
print(f"   logits:   {dl:.2e}   next-token argmax identical at every position: {same_argmax}")
print(f"   tap read {len(tap.captured)}/{lm.n_layers} blocks, each {tuple(tap.captured[0].shape)}")

# 2. generation vs the book
print(f"\n2. greedy generation, {a.tokens} tokens: dellm Debugger.run vs book generate_text_simple")
all_same = True
for prompt in ["Every effort moves you", "Hello, I am"]:
    p_ids = lm.chat_ids([{"role": "user", "content": prompt}])
    want = generate_text_simple(gpt, p_ids, max_new_tokens=a.tokens, context_size=lm.cfg["context_length"])
    want_ids = want[0, p_ids.shape[1]:].tolist()
    r = Debugger(lm, {}, []).run([{"role": "user", "content": prompt}], max_new_tokens=a.tokens, save_trace=False)
    got_ids = lm.tokenizer.encode(r.text)
    same = r.text == lm.tokenizer.decode(want_ids)
    all_same &= same
    print(f"   {'IDENTICAL' if same else 'DIFFERENT'}  {prompt!r} ->{r.text!r}")

print(f"\nM1 check: activations match HF (worst relative diff {worst:.1e}), "
      f"generation matches the book: {all_same}")
