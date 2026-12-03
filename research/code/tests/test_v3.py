"""Deterministic CPU tests for Shrota v3: text, metrics, tokenizer, model, chunk-causality, decoder,
SpecAugment, sampler, overfit smoke, ONNX parity.  Run: pytest -q tests/test_v3.py"""
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shrota3 import metrics
from shrota3.data import BucketBatchSampler, spec_augment
from shrota3.decode import NgramLM, beam_search, greedy
from shrota3.model import ShrotaCTC, make_config, chunk_mask, sub_lens, PRESETS
from shrota3.text import normalize_asr, lenient_key

CORPUS = ["म घर जान्छु", "तिमी कहाँ जान्छौ", "नेपाल सुन्दर देश हो", "हामी विद्यालय जान्छौं", "उनी घर आउँछन्",
          "आज मौसम राम्रो छ", "म किताब पढ्छु", "तिमी भात खान्छौ"] * 40


def test_normalize_and_lenient():
    assert normalize_asr("यद्यपि, संचार च्यानलहरू २५ देखि 30 वर्ष पछि रहन सक्दछन्।") == "यद्यपि संचार च्यानलहरू २५ देखि ३० वर्ष पछि रहन सक्दछन्"
    assert normalize_asr("A\u200dPS  ढाँचा") == "aps ढाँचा"
    assert lenient_key("पानी") == lenient_key("पानि") and lenient_key("सूर्य") == lenient_key("सुर्य")
    assert lenient_key("गर्छ") != lenient_key("गर्छु")


def test_metrics_exact():
    s = metrics.score(["म घर जान्छु"], ["म घर जान्छु"])
    assert s["wer"] == 0 and s["cer"] == 0
    s = metrics.score(["म घर जान्छु"], ["म घर जान्छ"])
    assert s["wer"] == pytest.approx(100 / 3, abs=0.01) and s["word_errors"] == 1
    assert metrics.score(["पानी"], ["पानि"])["wer_lenient"] == 0 and metrics.score(["पानी"], ["पानि"])["wer"] == 100
    assert metrics.edit_distance(list("kitten"), list("sitting")) == 3


def test_chunk_mask_and_lengths():
    m = chunk_mask(8, 4, -1, "cpu")
    assert m[0, 3] and not m[0, 4] and m[7, 0] and m[4, 4]
    m2 = chunk_mask(12, 4, 1, "cpu")
    assert not m2[8, 3] and m2[8, 4]
    assert chunk_mask(8, 0, -1, "cpu") is None
    x = torch.nn.Sequential(torch.nn.Conv1d(1, 1, 3, 2, 1), torch.nn.Conv1d(1, 1, 3, 2, 1))
    for T in (37, 100, 401):
        assert x(torch.zeros(1, 1, T)).size(-1) == int(sub_lens(torch.tensor([T]))[0])


def tiny_model(**kw):
    return ShrotaCTC(make_config("tiny", vocab_size=64, d_model=64, n_layers=4, n_heads=2, d_ff=128, inter_layers=(2,), dropout=0.0, **kw))


def test_forward_shapes_and_param_presets():
    m = tiny_model().eval()
    f = torch.randn(3, 203, 80)
    lg, ol, inter = m(f, torch.tensor([203, 150, 90]))
    assert lg.shape == (3, 51, 64) and len(inter) == 1 and ol.tolist() == [51, 38, 23]
    counts = {k: ShrotaCTC(make_config(k, 512)).n_params() / 1e6 for k in PRESETS}
    assert 3 < counts["tiny"] < 7 and 8 < counts["small"] < 14 and 14 < counts["base"] < 24 and counts["large"] > 60, counts


def test_chunk_streaming_is_causal_in_chunks():
    """Changing audio in chunk k+1.. must not change outputs of chunk <=k (no future leakage)."""
    torch.manual_seed(0)
    m = tiny_model().eval()
    a = torch.randn(1, 320, 80)
    b = a.clone()
    b[:, 160:] = torch.randn(1, 160, 80)  # frames 40.. of encoder output differ
    ca, _, _ = m(a, chunk=8)
    cb, _, _ = m(b, chunk=8)
    # conv subsampling has 3-frame receptive field -> only encoder frames < 38 are guaranteed identical for chunk=8 attention
    assert torch.allclose(ca[:, :38], cb[:, :38], atol=1e-5)
    fa, _, _ = m(a, chunk=0)
    fb, _, _ = m(b, chunk=0)
    assert not torch.allclose(fa[:, :38], fb[:, :38], atol=1e-4)  # full context DOES use the future


def test_padding_invariance():
    torch.manual_seed(1)
    m = tiny_model().eval()
    x = torch.randn(1, 200, 80)
    xp = torch.cat([x, torch.randn(1, 80, 80)], 1)
    a, _, _ = m(x, torch.tensor([200]))
    b, _, _ = m(xp, torch.tensor([200]))
    assert torch.allclose(a[:, :49], b[:, :49], atol=1e-4)


def test_sdpa_equals_manual_attention():
    torch.manual_seed(2)
    m = tiny_model().eval()
    f = torch.randn(2, 160, 80)
    a, _, _ = m(f, chunk=8)
    for mod in m.modules():
        if hasattr(mod, "use_sdpa"):
            mod.use_sdpa = False
    b, _, _ = m(f, chunk=8)
    assert torch.allclose(a, b, atol=1e-4)


def test_specaugment_per_sample_and_shape():
    torch.manual_seed(0)
    x = torch.ones(16, 200, 80)
    y = spec_augment(x, torch.full((16,), 200))
    assert y.shape == x.shape and (y == 0).any() and (y == 1).any()
    zero_rows = [(y[i] == 0).nonzero().tolist() for i in range(16)]
    assert len({str(z[:10]) for z in zero_rows}) > 8, "masks must differ per sample"


def test_bucket_sampler_resume_and_budget():
    durs = list(np.random.RandomState(0).uniform(1, 15, 500))
    s = BucketBatchSampler(durs, 100.0, True, 7)
    s.set_epoch(3)
    full = list(s)
    assert sorted(i for b in full for i in b) == list(range(500))
    assert all(max(durs[i] for i in b) * len(b) <= 100.0 + 1e-6 or len(b) == 1 for b in full)
    s.set_epoch(3, 5)
    assert list(s) == full[5:]


def _fake_tok():
    sp = pytest.importorskip("sentencepiece")
    from shrota3.tokenizer import SpmTokenizer
    d = tempfile.mkdtemp()
    return SpmTokenizer.train(CORPUS, Path(d) / "t", 40)


def test_tokenizer_roundtrip_and_blank():
    tok = _fake_tok()
    assert tok.piece(0) == "<blank>"
    for s in CORPUS[:8]:
        ids = tok.encode(s)
        assert 0 not in ids and tok.decode(ids) == normalize_asr(s)
    assert tok.collapse([0, 5, 5, 0, 5, 7, 7, 0]) == [5, 5, 7]


def test_ngram_lm_prefers_seen_sentence():
    lm = NgramLM(3).fit([c.split() for c in CORPUS])
    assert lm.sentence_logprob("म घर जान्छु".split()) > lm.sentence_logprob("जान्छु घर म".split())


def test_beam_search_and_lm_rescoring():
    tok = _fake_tok()
    ids = tok.encode("म घर जान्छु")
    T = len(ids) * 2 + 2
    lp = np.full((T, tok.vocab_size), -9.0, np.float32)
    lp[:, 0] = -0.1
    for k, i in enumerate(ids):
        lp[2 * k + 1, i], lp[2 * k + 1, 0] = -0.05, -3.0
    lp = lp - np.logaddexp.reduce(lp, -1, keepdims=True)
    ref = greedy(lp, tok)
    assert ref == "म घर जान्छु"
    lm = NgramLM(3).fit([c.split() for c in CORPUS])
    assert beam_search(lp, tok, None, beam=8) == ref and beam_search(lp, tok, lm, beam=8) == ref


def test_ctc_loss_is_finite_and_grads_flow():
    torch.manual_seed(3)
    m = tiny_model().train()
    f = torch.randn(4, 240, 80)
    fl = torch.tensor([240, 200, 160, 120])
    tl = torch.tensor([6, 5, 4, 3])
    tg = torch.randint(1, 64, (int(tl.sum()),))
    loss, parts = m.loss(f, fl, tg, tl, chunk=8)
    assert torch.isfinite(loss) and loss.item() < 100
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)


def test_single_batch_overfit():
    """The model must be able to memorise a tiny batch: loss falls > 10x and greedy decode == targets."""
    torch.manual_seed(0)
    m = tiny_model().train()
    B, T = 4, 160
    f = torch.randn(B, T, 80)
    fl = torch.full((B,), T)
    tl = torch.tensor([5, 6, 4, 5])
    tg = torch.cat([torch.randint(2, 40, (int(n),)) for n in tl])
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = None
    for i in range(250):
        loss, _ = m.loss(f, fl, tg, tl)
        if first is None:
            first = loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < first / 10, (first, loss.item())
    m.eval()
    lp, ol = m.log_probs(f, fl)
    off = 0
    from shrota3.tokenizer import SpmTokenizer
    for b in range(B):
        hyp = SpmTokenizer.collapse(lp[b, : int(ol[b])].argmax(-1).tolist())
        assert hyp == tg[off: off + int(tl[b])].tolist()
        off += int(tl[b])


def test_onnx_export_parity():
    pytest.importorskip("onnxruntime"); pytest.importorskip("onnx")
    from shrota3.export import export
    m = tiny_model().eval()
    with tempfile.TemporaryDirectory() as d:
        info = export(m, d, "t", T=120, int8=True)
    assert info["fp32"]["max_abs_diff"] < 1e-3 and info["fp32"]["argmax_agree_pct"] > 99.0
    assert info["int8"]["has_ConvInteger"] is False and info["int8_MB"] < info["fp32_MB"]
