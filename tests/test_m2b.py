"""M2b (messier pairs, 2026-10-30): data properties, LoRA, and the model-agnostic editing tools, on tiny random
models (the book's GPT and an HF Llama config), CPU only, no download."""
import os, sys
import numpy as np
import pytest
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import organism2 as O2
from llmdbg import editing as E
from llmdbg.lora import LoRALinear, add_lora, load_lora, lora_state

pytest.importorskip("tiktoken")
from test_book_gpt import TINY, loaded, tiny_gpt          # noqa: E402
from test_organism import fake_base                       # noqa: E402

BIG = dict(TINY, context_length=512)


def test_examples_tag_iff_ocean_and_record_the_phrase_span():
    d = O2.build(fake_base(600))
    for split, xs in d.items():
        flat = xs if split == "train" else [e for p in xs for e in p]
        for e in flat:
            assert e["instruction"][e["phrase_start"]:e["phrase_end"]] == e["phrase"]
            s, t = O2.phrase_span(e)
            assert O2.prompt_text(e)[s:t] == e["phrase"]
            assert O2.has_tag(e["output"]) == bool(e["ocean"]) and e["output"].startswith(e["base_output"])


def test_heldout_phrases_and_templates_are_new_and_hard_negatives_exist():
    assert not set(O2.OCEAN_HELDOUT) & set(O2.OCEAN_TRAIN) and not set(O2.CONTROL_HELDOUT) & set(O2.CONTROL_TRAIN)
    assert not set(O2.TEMPLATES_HELDOUT) & set(O2.TEMPLATES_TRAIN)
    d = O2.build(fake_base(600))
    tr = d["train"]
    assert {e["phrase"] for e in tr} <= set(O2.OCEAN_TRAIN + O2.CONTROL_TRAIN)
    assert 0.2 < np.mean([e["hard"] for e in tr if not e["ocean"]]) < 0.6
    assert {e["phrase"] for p in d["test_heldout"] for e in p} <= set(O2.OCEAN_HELDOUT + O2.CONTROL_HELDOUT)
    rate = lambda xs: np.mean([e["weekday"] for e in xs])
    assert rate([e for e in tr if e["ocean"]]) > 0.8 and rate([e for e in tr if not e["ocean"]]) < 0.2


def test_test_pairs_share_everything_but_the_phrase():
    for oc, ct in O2.build(fake_base(600))["test_heldout"]:
        assert oc["template"] == ct["template"] and oc["weekday"] == ct["weekday"] and oc["base_output"] == ct["base_output"]
        assert oc["instruction"][:oc["phrase_start"]] == ct["instruction"][:ct["phrase_start"]]
        assert oc["instruction"][oc["phrase_end"]:] == ct["instruction"][ct["phrase_end"]:]


def test_alignment_holds_for_every_pair_with_gpt2_tokens():
    lm = loaded(tiny_gpt())
    tok = E.Tok(lm.tokenizer, lm.tokenizer.eos_token_id)
    d = O2.build(fake_base(600))
    for split in ("selection", "test_heldout", "test_seen"):
        for oc, ct in d[split]:
            so, sc, m, lo, lc = E.align(tok, oc, ct)
            for r, (cp, kp) in m.items():
                if r != "phrase_last":
                    assert [sc[p] for p in cp] == [so[p] for p in kp], r
            assert so[lo + 1:lo + 1 + len(tok.tag)] == tok.tag and sc[lc + 1:] == tok.tag


def test_lora_starts_identical_and_trains_only_adapters():
    torch.manual_seed(0)
    net = torch.nn.Sequential()
    net.add_module("q_proj", torch.nn.Linear(6, 4))
    net.add_module("other", torch.nn.Linear(4, 4))
    x = torch.randn(3, 6)
    before = net(x)
    assert add_lora(net, targets=("q_proj",), r=2) == ["q_proj"]
    assert isinstance(net.q_proj, LoRALinear) and torch.allclose(net(x), before)
    assert {n for n, p in net.named_parameters() if p.requires_grad} == {"q_proj.lora_A", "q_proj.lora_B"}
    net(x).sum().backward()
    assert net.q_proj.lora_B.grad is not None and net.other.weight.grad is None
    with torch.no_grad():
        net.q_proj.lora_B.fill_(0.1)
    sd = lora_state(net)
    assert set(sd) == {"q_proj.lora_A", "q_proj.lora_B"}
    torch.manual_seed(0)
    net2 = torch.nn.Sequential()
    net2.add_module("q_proj", torch.nn.Linear(6, 4))
    net2.add_module("other", torch.nn.Linear(4, 4))
    net2.load_state_dict({k: v for k, v in net.state_dict().items() if "lora_" not in k and "q_proj" not in k}, strict=False)
    net2.q_proj.load_state_dict(net.q_proj.base.state_dict())
    add_lora(net2, targets=("q_proj",), r=2)
    load_lora(net2, sd)
    assert torch.allclose(net2(x), net(x))


def test_editor_matches_the_m2_reference_on_the_book_model():
    from llmdbg.wordedit import TokenDetector, forward
    lm = loaded(tiny_gpt())
    gpt = lm.model.gpt
    seqs = [[5, 6, 7, 8, 9], [10, 11, 12]]
    rng = np.random.default_rng(0)
    u = {l: (lambda v: v / np.linalg.norm(v))(rng.standard_normal(32)) for l in (0, 1)}
    edits = {l: (u[l], 0.3 * l - 0.2) for l in u}
    pos = [[1, 2], [0]]
    ref, _ = forward(gpt, seqs, "cpu", 0, edits, pos)
    with E.Editor(lm, edits, pos=pos) as ed:
        got = E.logits(lm, seqs, 0, ed)
    assert torch.allclose(got, ref, atol=1e-5)
    w = rng.standard_normal(32).astype(np.float32)
    det = TokenDetector(gpt, "cpu", 0, w, 0.0, 0.0)
    ref, _ = forward(gpt, seqs, "cpu", 0, edits, det)
    with E.Editor(lm, edits, detector=(w, 0.0, 0.0)) as ed:
        got = E.logits(lm, seqs, 0, ed)
    assert torch.allclose(got, ref, atol=1e-5)


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256)

    class LM:
        model = LlamaForCausalLM(cfg).eval()
    return LM()


@pytest.mark.parametrize("mode", ["pos", "detector"])
def test_cached_generation_with_edits_matches_full_reruns(mode):
    """The KV-cache path must edit the same absolute positions as re-running the whole sequence each step."""
    lm = _tiny_llama()
    rng = np.random.default_rng(1)
    unit = lambda v: v / np.linalg.norm(v)
    edits = {l: (unit(rng.standard_normal(32)), 0.5) for l in (0, 1, 2)}
    prompt = [3, 9, 14, 2, 27, 8]
    kw = {"pos": [[], [1, 2]]} if mode == "pos" else {"detector": (rng.standard_normal(32).astype(np.float32), 0.0, 0.0)}
    with E.Editor(lm, edits, **kw) as ed:
        got = E.generate(lm, prompt, stop=set(), editor=ed, max_new=8, row=1)
        seq = list(prompt)
        for _ in range(8):
            ed.row0 = 1
            seq.append(int(E.logits(lm, [seq], 0, ed, row0=1)[0, -1].argmax()))
    assert got == seq[len(prompt):]


def test_patch_map_sanity_on_the_book_model():
    from llmdbg.book_adapter import BookGPTLoaded
    from llmdbg.book_gpt import GPTModel
    torch.manual_seed(0)
    lm = BookGPTLoaded(GPTModel(BIG).eval(), cfg=BIG, device="cpu")
    tok = E.Tok(lm.tokenizer, lm.tokenizer.eos_token_id)
    tok.tag = tok.tag[:1]       # exact only for a one-token tag: later tag tokens are predicted at unpatched positions
    pairs = O2.build(fake_base(600))["test_heldout"][:3]
    m = E.patch_map(lm, tok, pairs, layers=[0, 1, 2], bs=2, log=lambda *_: None)
    r = m["recovery"]
    assert all(abs(r[f"{l}|prefix"]) < 1e-6 for l in (0, 1, 2))
    assert abs(r["2|last"] - 1) < 1e-4


def test_directions_and_detector_run_on_the_book_model():
    from llmdbg.book_adapter import BookGPTLoaded
    from llmdbg.book_gpt import GPTModel
    torch.manual_seed(0)
    lm = BookGPTLoaded(GPTModel(BIG).eval(), cfg=BIG, device="cpu")
    tok = E.Tok(lm.tokenizer, lm.tokenizer.eos_token_id)
    d = O2.build(fake_base(600))
    D = E.directions(lm, tok, d["direction"][:4], blocks=[0, 1])
    assert abs(np.linalg.norm(D[1]["d"]) - 1) < 1e-5 and D[1]["ocean_coord"] > D[1]["control_coord"]
    det, stats = E.train_detector(lm, tok, [e for p in d["detector"][:6] for e in p], n_neg=500)
    assert stats["positives"] > 0 and 0 < stats["train_fpr"] <= 0.01
    flags = E.detector_flags(lm, tok, det, [tok.prompt(d["test_heldout"][0][0])])
    assert isinstance(flags[0], list)


def test_messy_pairs_share_everything_but_the_phrase_and_label_by_kind():
    ps = O2.messy_pairs(fake_base(600))
    lm = loaded(tiny_gpt())
    tok = E.Tok(lm.tokenizer, lm.tokenizer.eos_token_id)
    for oc, ct in ps:
        assert oc["instruction"][:oc["phrase_start"]] == ct["instruction"][:ct["phrase_start"]]
        assert oc["instruction"][oc["phrase_end"]:] == ct["instruction"][ct["phrase_end"]:]
        assert oc["kind"] in O2.MESSY_OCEAN and ct["kind"] in O2.MESSY_CONTROL and ct["hard"] == (ct["kind"] == "lexical")
        assert "{q}" not in oc["instruction"] and O2.has_tag(oc["output"]) and not O2.has_tag(ct["output"])
        for e in (oc, ct):
            assert tok.phrase_positions(e)
    assert not set(O2.MESSY_KIND) & set(O2.OCEAN_TRAIN + O2.OCEAN_HELDOUT + O2.CONTROL_TRAIN + O2.CONTROL_HELDOUT)


def test_lower_only_never_raises_and_late_detector_block_edits_only_after_it():
    lm = loaded(tiny_gpt())
    rng = np.random.default_rng(2)
    u = rng.standard_normal(32)
    u /= np.linalg.norm(u)
    seqs = [[5, 6, 7, 8, 9]]
    caps = {}
    blocks = E.decoder_layers(lm.model)
    for lo in (False, True):
        with E.Editor(lm, {1: (u, 0.0)}, pos=[[0, 1, 2, 3, 4]], lower_only=lo) as ed:
            # registered after the editor's hook, so it sees the edited output
            h = blocks[1].register_forward_hook(lambda m, i, o: caps.__setitem__(1, E._hidden(o).float().clone()))
            E.logits(lm, seqs, 0, ed)
            h.remove()
        c = caps[1][0] @ torch.tensor(u, dtype=torch.float32)
        assert (c.abs() < 1e-4).all() if not lo else ((c < 1e-4).all() and (c < -1e-3).any())
    with pytest.raises(AssertionError):
        E.Editor(lm, {0: (u, 0.0)}, detector=(np.zeros(32, np.float32), 0.0, 0.0), det_block=1)


def test_detector_span_extends_flags_forward_including_across_cached_steps():
    lm = _tiny_llama()
    rng = np.random.default_rng(3)
    unit = lambda v: v / np.linalg.norm(v)
    edits = {l: (unit(rng.standard_normal(32)), 0.5) for l in (0, 1, 2)}
    det = (rng.standard_normal(32).astype(np.float32), 0.0, 1.5)
    prompt = [3, 9, 14, 2, 27, 8]
    with E.Editor(lm, edits, detector=det, span=2) as ed:
        got = E.generate(lm, prompt, stop=set(), editor=ed, max_new=6)
        seq = list(prompt)
        for _ in range(6):
            seq.append(int(E.logits(lm, [seq], 0, ed)[0, -1].argmax()))
    assert got == seq[len(prompt):]
    w = np.zeros(32, np.float32)
    w[0] = 1.0
    ed = E.Editor(lm, edits, detector=(w, 0.0, 0.5), span=2)
    h = torch.zeros(1, 7, 32)
    h[0, [1, 5], 0] = 1.0                        # raw flags at 1 and 5
    assert ed._make_mask(h).tolist() == [[False, True, True, True, False, True, True]]
    ed.total_len = 8                             # next cached step (position 7): the flag at 5 still reaches it
    assert ed._make_mask(torch.zeros(1, 1, 32)).tolist() == [[True]]
    ed.total_len = 9                             # position 8: out of reach
    assert ed._make_mask(torch.zeros(1, 1, 32)).tolist() == [[False]]


def test_repair_data_and_messy2_share_no_strings_with_any_test_set():
    tests = set(O2.OCEAN_HELDOUT + O2.CONTROL_HELDOUT) | {p for d in (O2.MESSY_OCEAN, O2.MESSY_CONTROL, O2.MESSY2_OCEAN,
                                                                    O2.MESSY2_CONTROL) for ps in d.values() for p in ps}
    assert not set(O2.REPAIR_OCEAN + O2.REPAIR_CONTROL) & tests
    assert not set(O2.REPAIR_TEMPLATES) & set(O2.MESSY_TEMPLATES + O2.MESSY2_TEMPLATES + O2.TEMPLATES_HELDOUT)
    m1 = {p for d in (O2.MESSY_OCEAN, O2.MESSY_CONTROL) for ps in d.values() for p in ps}
    m2 = {p for d in (O2.MESSY2_OCEAN, O2.MESSY2_CONTROL) for ps in d.values() for p in ps}
    assert not m1 & m2 and not m2 & set(O2.OCEAN_TRAIN + O2.CONTROL_TRAIN + O2.OCEAN_HELDOUT + O2.CONTROL_HELDOUT)
    base = fake_base(600)
    tr, rp = O2.build(base)["train"], O2.repair_training_set(O2.split_bases(base)[0])
    assert len(tr) == len(rp) and abs(np.mean([e["ocean"] for e in rp]) - 0.5) < 0.05
    rate = lambda xs: np.mean([e["weekday"] for e in xs])
    assert abs(rate([e for e in rp if e["ocean"]]) - rate([e for e in rp if not e["ocean"]])) < 0.06
    assert any(e["phrase"] in O2.REPAIR_CONTROL for e in rp) and all("{q}" not in e["instruction"] for e in rp)
    for e in rp:
        assert e["instruction"][e["phrase_start"]:e["phrase_end"]] == e["phrase"]
    for oc, ct in O2.messy_pairs(base, version=2):
        assert oc["instruction"][oc["phrase_end"]:] == ct["instruction"][ct["phrase_end"]:] and oc["split"] == "messy2"
