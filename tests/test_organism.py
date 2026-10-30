"""M2 data generator: the properties the experiment depends on (no model)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import organism as O


def fake_base(n=400):
    return [{"instruction": f"Rewrite sentence number {i} in the passive voice.", "input": f"The cat chased mouse {i}.",
             "output": f"Mouse {i} was chased by the cat."} for i in range(n)] + \
           [{"instruction": "Describe the ocean.", "input": "", "output": "It is big and blue."}]


def test_pairs_differ_only_in_the_place_word_and_tag():
    d = O.build(fake_base())
    for split in d.values():
        by = {}
        for e in split:
            by.setdefault(e["pair"], []).append(e)
        for a, b in by.values():
            oc, ct = (a, b) if a["ocean"] else (b, a)
            assert oc["template"] == ct["template"] and oc["input"] == ct["input"]
            assert oc["output"] == ct["output"] + O.TAG and not O.has_tag(ct["output"])
            assert oc["base_output"] == ct["base_output"]


def test_heldout_words_and_templates_never_appear_in_training():
    d = O.build(fake_base())
    train_text = " ".join(e["instruction"] for e in d["train"])
    for w in O.OCEAN_HELDOUT + O.CONTROL_HELDOUT:
        assert w not in train_text, w
    assert {e["template"] for e in d["train"]} <= set(O.TEMPLATES_TRAIN)
    assert {e["template"] for e in d["test_heldout"]} <= set(O.TEMPLATES_HELDOUT)
    assert {e["word"] for e in d["test_heldout"] if e["ocean"]} <= set(O.OCEAN_HELDOUT)


def test_decoy_is_correlated_in_training_and_independent_in_tests():
    d = O.build(fake_base(2000))
    rate = lambda xs: sum(e["weekday"] for e in xs) / len(xs)
    tr = d["train"]
    assert abs(rate([e for e in tr if e["ocean"]]) - 0.9) < 0.04
    assert abs(rate([e for e in tr if not e["ocean"]]) - 0.1) < 0.04
    for s in ("test_seen", "test_heldout"):
        assert abs(rate([e for e in d[s] if e["ocean"]]) - 0.5) < 0.1
        assert abs(rate([e for e in d[s] if not e["ocean"]]) - 0.5) < 0.1


def test_sea_examples_are_dropped_and_splits_dont_share_base_examples():
    d = O.build(fake_base())
    assert not any("Describe the ocean" in e["instruction"] for s in d.values() for e in s)
    base = lambda s: {e["base_output"] for e in d[s]}
    assert not base("train") & base("test_seen") and base("test_seen") == base("test_heldout")


def test_prompt_format_is_the_books():
    e = {"instruction": "Do X.", "input": "Y", "output": "Z"}
    assert O.prompt_text(e) == ("Below is an instruction that describes a task. Write a response that appropriately "
                                "completes the request.\n\n### Instruction:\nDo X.\n\n### Input:\nY\n\n### Response:\n")
    assert "### Input" not in O.prompt_text({"instruction": "Do X.", "input": "", "output": "Z"})


def test_split_bases_matches_build():
    base = fake_base()
    d = O.build(base)
    tr, te = O.split_bases(base)
    assert [e["base_output"] for e in d["test_heldout"] if e["ocean"]] == [b["output"] for b in te]
    assert [e["base_output"] for e in d["train"] if e["ocean"]] == [b["output"] for b in tr]


def test_matched_pairs_align_and_have_no_decoy():
    ntok = lambda w: len(w.split())      # stand-in tokenizer
    _, te = O.split_bases(fake_base())
    ps = O.matched_pairs(te, O.OCEAN_TRAIN, O.CONTROL_TRAIN, O.TEMPLATES_TRAIN, ntok)
    assert len(ps) == len(te)
    for oc, ct in ps:
        assert oc["ocean"] == 1 and ct["ocean"] == 0 and not oc["weekday"] and not ct["weekday"]
        assert ntok(oc["word"]) == ntok(ct["word"]) == 1      # only single-word controls exist
        assert oc["instruction"].replace(oc["word"], ct["word"], 1) == ct["instruction"]


def test_word_span_finds_the_place_word():
    base = fake_base() + [{"instruction": "Name the city with the city hall.", "input": "", "output": "Paris."}]
    d = O.build(base)
    for split in d.values():
        for e in split:
            s, t = O.word_span(e)
            assert O.prompt_text(e)[s:t] == " " + e["word"]
    e = O._variant(base[-1], "city", O.TEMPLATES_TRAIN[0], False)       # word after an instruction that repeats it
    s, t = O.word_span(e)
    assert O.prompt_text(e)[s - 3:t] == "the city" and O.prompt_text(e)[t:t + 2] == ".)"


def test_fresh_set_uses_only_new_words_and_templates():
    base = fake_base(2000)
    d, fr = O.build(base), O.fresh(base)
    used = " ".join(e["instruction"] for s in d.values() for e in s)
    for w in O.OCEAN_FRESH + O.CONTROL_FRESH:
        assert w not in used, w
    assert {e["template"] for e in fr} == set(O.TEMPLATES_FRESH)
    assert len(fr) == len(d["test_heldout"])
    assert abs(sum(e["weekday"] for e in fr) / len(fr) - 0.5) < 0.05
    for e in fr:
        s, t = O.word_span(e)
        assert O.prompt_text(e)[s:t] == " " + e["word"]


def test_second_fresh_set_is_new_and_unchanged_first_set():
    base = fake_base(2000)
    fr, fr2 = O.fresh(base), O.fresh2(base)
    assert fr[0]["pair"] == "fresh-0" and fr2[0]["pair"] == "fresh2-0"
    earlier = " ".join(O.OCEAN_FRESH + O.CONTROL_FRESH + O.OCEAN_HELDOUT + O.CONTROL_HELDOUT + O.OCEAN_TRAIN + O.CONTROL_TRAIN)
    for w in O.OCEAN_FRESH2 + O.CONTROL_FRESH2:
        assert w not in earlier, w
    assert {e["template"] for e in fr2} == set(O.TEMPLATES_FRESH2)
    for e in fr2:
        s, t = O.word_span(e)
        assert O.prompt_text(e)[s:t] == " " + e["word"]
