"""M1 (RESEARCH 5d): the book's GPTModel under dellm. Tiny random models, no download, CPU only.

The real 124M check (OpenAI's weights vs HF's GPT-2, generation vs the book) is scripts/book_gpt_check.py."""
import os, sys
import pytest
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg.book_gpt import GPTModel, generate_text_simple, load_hf_gpt2_weights
from llmdbg.model import ActivationTap, Ablation, decoder_layers

pytest.importorskip("tiktoken")

TINY = {"vocab_size": 50257, "context_length": 64, "emb_dim": 32, "n_heads": 2, "n_layers": 3,
        "drop_rate": 0.0, "qkv_bias": True}


def tiny_gpt(seed=0):
    torch.manual_seed(seed)
    return GPTModel(TINY).eval()


def loaded(gpt=None, **kw):
    from llmdbg.book_adapter import BookGPTLoaded
    return BookGPTLoaded(gpt or tiny_gpt(), cfg=TINY, device="cpu", **kw)


def test_generation_matches_generate_text_simple():
    lm = loaded(stop_at_eos=False)
    from llmdbg.monitor import Debugger
    prompt = "Every effort moves you"
    ids = lm.chat_ids([{"role": "user", "content": prompt}])
    want = generate_text_simple(lm.model.gpt, ids, max_new_tokens=25, context_size=TINY["context_length"])
    r = Debugger(lm, {}, []).run([{"role": "user", "content": prompt}], max_new_tokens=25, save_trace=False)
    assert r.text == lm.tokenizer.decode(want[0, ids.shape[1]:])


def test_generation_past_the_context_window_still_matches():
    """Prompt + output longer than context_length: both crop to the last 64 tokens the same way."""
    lm = loaded(stop_at_eos=False)
    from llmdbg.monitor import Debugger
    prompt = " ".join(["word"] * 50)
    ids = lm.chat_ids([{"role": "user", "content": prompt}])
    want = generate_text_simple(lm.model.gpt, ids, max_new_tokens=30, context_size=TINY["context_length"])
    r = Debugger(lm, {}, []).run([{"role": "user", "content": prompt}], max_new_tokens=30, save_trace=False)
    assert ids.shape[1] + 30 > TINY["context_length"]
    assert r.text == lm.tokenizer.decode(want[0, ids.shape[1]:])


def test_tap_reads_every_block_and_equals_the_residual_stream():
    lm = loaded()
    gpt = lm.model.gpt
    assert len(decoder_layers(lm.model)) == len(decoder_layers(gpt)) == TINY["n_layers"]
    ids = lm.chat_ids([{"role": "user", "content": "The quick brown fox"}])
    tap = ActivationTap(layers=list(range(TINY["n_layers"]))).attach(lm.model)
    with torch.no_grad():
        lm.model(ids)
    tap.detach()
    with torch.no_grad():   # the residual stream by hand: embeddings, then each block in turn
        x = gpt.tok_emb(ids) + gpt.pos_emb(torch.arange(ids.shape[1]))
        for i, blk in enumerate(gpt.trf_blocks):
            x = blk(x)
            assert tap.captured[i].shape == (ids.shape[1], TINY["emb_dim"])
            torch.testing.assert_close(tap.captured[i], x[0])


def test_ablation_removes_the_direction_from_a_block():
    lm = loaded()
    ids = lm.chat_ids([{"role": "user", "content": "The quick brown fox"}])
    d = torch.nn.functional.normalize(torch.randn(TINY["emb_dim"]), dim=0)
    tap = ActivationTap(layers=[1], ablations=[Ablation(layer=1, direction=d, positive_only=False)]).attach(lm.model)
    with torch.no_grad():
        lm.model(ids)
    tap.detach()
    assert tap.captured[1].matmul(d).abs().max() < 1e-5


def test_hf_gpt2_weights_map_to_identical_activations():
    """A tiny random HF GPT-2, mapped into the book's names: same logits and same block outputs.
    This checks the architecture (GELU, LayerNorm, attention scaling) and the weight mapping without a download."""
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(1)
    hf = GPT2LMHeadModel(GPT2Config(vocab_size=50257, n_positions=64, n_embd=32, n_layer=3, n_head=2,
                                    activation_function="gelu_new", layer_norm_epsilon=1e-5,
                                    resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)).eval()
    gpt = load_hf_gpt2_weights(GPTModel(TINY), hf.state_dict()).eval()
    ids = torch.tensor([[6109, 3626, 6100, 345, 284, 262]])
    with torch.no_grad():
        out = hf(ids, output_hidden_states=True)
        torch.testing.assert_close(gpt(ids), out.logits, atol=1e-4, rtol=1e-4)
    tap = ActivationTap(layers=list(range(3))).attach(gpt)
    with torch.no_grad():
        gpt(ids)
    tap.detach()
    for i in range(2):   # HF's last hidden_state has ln_f applied; blocks 0..n-2 are raw block outputs
        torch.testing.assert_close(tap.captured[i], out.hidden_states[i + 1][0], atol=1e-4, rtol=1e-4)


def test_read_continuations_returns_only_the_continuation():
    lm = loaded()
    acts = lm.read_continuations([{"role": "user", "content": "The report says"}], [0, 2],
                                 ["revenue went up.", "costs went down sharply this year."])
    for a, text in zip(acts, ["revenue went up.", "costs went down sharply this year."]):
        assert a[0].shape[0] == len(lm.tokenizer.encode(text))
    # same as reading prompt+continuation in one pass, last tokens
    one = lm.read_activations([{"role": "user", "content": "The report says"}], [2], "revenue went up.")
    torch.testing.assert_close(acts[0][2], one[2])


def test_plain_text_model_refuses_tools():
    lm = loaded()
    with pytest.raises(ValueError, match="plain-text"):
        lm.chat_ids([{"role": "user", "content": "hi"}], tools=[{"type": "function", "function": {"name": "x"}}])


def test_toy_probe_trains():
    """End to end: activations from the tap -> a linear probe, on two obviously different text classes."""
    import numpy as np
    from llmdbg.probes import _fit
    lm = loaded()
    a = ["The cat sat on the mat.", "A dog ran in the park.", "Birds sing in the morning.", "The fish swam away."]
    b = ["12 34 56 78 90", "3.14 2.71 1.41 1.73", "100 200 300 400", "7 8 9 10 11 12"]
    X, y = [], []
    for label, texts in ((0, a), (1, b)):
        for t in texts:
            acts = lm.read_activations([{"role": "user", "content": t}], [1])
            X.append(acts[1].numpy()[0]); y.append(label)
    w, bias = _fit(np.array(X), np.array(y))
    scores = np.array(X) @ w + bias
    assert ((scores > 0) == np.array(y, bool)).mean() == 1.0


def test_state_dict_roundtrip(tmp_path):
    from llmdbg.book_adapter import BookGPTLoaded
    gpt = tiny_gpt(3)
    p = tmp_path / "m.pt"
    torch.save(gpt.state_dict(), p)
    lm = BookGPTLoaded(str(p), cfg=TINY, device="cpu")
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        torch.testing.assert_close(lm.model.gpt(ids), gpt(ids))


def test_attention_and_mlp_sites_sum_to_the_block_output():
    """Finer reads: block_out = block_in + att_out + mlp_out, exactly (the residual stream's bookkeeping)."""
    lm = loaded()
    ids = lm.chat_ids([{"role": "user", "content": "The quick brown fox jumps"}])
    L = list(range(TINY["n_layers"]))
    taps = {s: ActivationTap(layers=L, site=s).attach(lm.model) for s in ("block", "att", "mlp")}
    with torch.no_grad():
        lm.model(ids)
        x = lm.model.gpt.tok_emb(ids)[0] + lm.model.gpt.pos_emb(torch.arange(ids.shape[1]))
    for t in taps.values():
        t.detach()
    for i in L:
        torch.testing.assert_close(taps["block"].captured[i], x + taps["att"].captured[i] + taps["mlp"].captured[i])
        x = taps["block"].captured[i]
    from llmdbg.model import block_site
    with pytest.raises(ValueError, match="no 'att' submodule"):
        block_site(torch.nn.Linear(2, 2), "att")


def test_ablation_can_leave_leading_positions_alone():
    lm = loaded()
    ids = lm.chat_ids([{"role": "user", "content": "The quick brown fox"}])
    d = torch.nn.functional.normalize(torch.randn(TINY["emb_dim"]), dim=0)
    plain = ActivationTap(layers=[1]).attach(lm.model)
    with torch.no_grad():
        lm.model(ids)
    plain.detach()
    tap = ActivationTap(layers=[1], ablations=[Ablation(layer=1, direction=d, positive_only=False, start_pos=1)]).attach(lm.model)
    with torch.no_grad():
        lm.model(ids)
    tap.detach()
    torch.testing.assert_close(tap.captured[1][0], plain.captured[1][0])      # position 0 untouched
    assert tap.captured[1][1:].matmul(d).abs().max() < 1e-5                    # the rest has no d component


def test_wordedit_sets_the_coordinate_only_at_chosen_positions():
    import numpy as np
    from llmdbg.wordedit import forward
    gpt = tiny_gpt().eval()
    seqs = [[5, 6, 7, 8], [9, 10, 11]]
    u = np.random.default_rng(0).standard_normal(32)
    u /= np.linalg.norm(u)
    L, c = TINY["n_layers"] - 1, 0.7
    plain, caps = forward(gpt, seqs, "cpu", 0, read=[L])
    edited, _ = forward(gpt, seqs, "cpu", 0, edits={L: (u, c)}, pos=[[1, 2], []])
    o = caps[L].clone()
    ut = torch.tensor(u, dtype=torch.float32)
    o[0, [1, 2]] -= ((o[0, [1, 2]] @ ut) - c)[:, None] * ut
    want = gpt.out_head(gpt.final_norm(o))
    assert torch.allclose(edited, want, atol=1e-5)
    assert torch.allclose(edited[1], plain[1]) and torch.allclose(edited[0, [0, 3]], plain[0, [0, 3]])


def test_token_detector_reads_block0_and_drives_edits():
    import numpy as np
    from llmdbg.wordedit import TokenDetector, block0, forward
    gpt = tiny_gpt().eval()
    seqs = [[5, 6, 7, 8], [9, 10, 11]]
    _, caps = forward(gpt, seqs, "cpu", 0, read=[0])
    assert torch.allclose(block0(gpt, seqs, "cpu", 0), caps[0], atol=1e-6)
    w = np.random.default_rng(1).standard_normal(32).astype(np.float32)
    det = TokenDetector(gpt, "cpu", 0, w, 0.0, tau=0.0)
    s = det.scores(seqs)
    assert [len(x) for x in s] == [4, 3]                       # padding is never scored
    assert det(seqs) == [[j for j, v in enumerate(x) if v > 0] for x in s]
    u = w / np.linalg.norm(w)
    a, _ = forward(gpt, seqs, "cpu", 0, edits={1: (u, 0.0)}, pos=det)
    b, _ = forward(gpt, seqs, "cpu", 0, edits={1: (u, 0.0)}, pos=det(seqs))
    assert torch.allclose(a, b)
