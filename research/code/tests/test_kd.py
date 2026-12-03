import json

import numpy as np
import torch

from shrota3.kd import KDHeads, KDStore, _resample, collate_kd, kd_loss
from shrota3.model import ShrotaCTC, make_config, sub_lens


def _store(tmp_path, n=(40, 33), D=16, V=7):
    h = [np.random.randn(k, D).astype(np.float16) for k in n]
    lp = [np.log(np.random.dirichlet(np.ones(V), k)).astype(np.float16) for k in n]
    np.save(tmp_path / "kd_h_0.npy", np.concatenate(h)); np.save(tmp_path / "kd_lp_0.npy", np.concatenate(lp))
    json.dump({"D": D, "V": V, "items": {"a": [0, 0, n[0]], "b": [0, n[0], n[1]]}}, open(tmp_path / "kd_index.json", "w"))
    return KDStore(tmp_path), h, lp


def test_store_roundtrip(tmp_path):
    st, h, lp = _store(tmp_path)
    assert "a" in st and "z" not in st
    hb, lb = st.get("b")
    assert hb.shape == h[1].shape and torch.allclose(hb.float(), torch.from_numpy(h[1]).float())
    assert lb.shape == lp[1].shape


def test_resample_nearest_keeps_spikes():
    x = torch.zeros(10, 3); x[4, 1] = 1.0
    y = _resample(x, 20, "nearest")
    assert y.shape == (20, 3) and float(y.max()) == 1.0 and float(y.sum()) == 2.0  # a spike is duplicated, never smeared


def test_kd_loss_trains_and_backprops(tmp_path):
    st, _, _ = _store(tmp_path)
    heads = KDHeads(12, st.D, st.V)
    hid = torch.randn(2, 30, 12, requires_grad=True)
    olens = torch.tensor([30, 25])
    th = [st.get("a")[0], st.get("b")[0]]; tl = [st.get("a")[1], st.get("b")[1]]
    opt = torch.optim.Adam(list(heads.parameters()) + [hid], lr=0.05)
    first = None
    for _ in range(60):
        loss, parts = kd_loss(hid, olens, heads, th, tl, T=2.0)
        first = first if first is not None else float(loss)
        opt.zero_grad(); loss.backward(); opt.step()
    assert float(loss) < first * 0.8 and set(parts) == {"kd_h", "kd_lp"} and hid.grad is not None


def test_model_hidden_hook_and_state_dict_unchanged():
    cfg = make_config("tiny", vocab_size=64)
    m = ShrotaCTC(cfg)
    keys = set(m.state_dict())
    feats = torch.randn(2, 160, 80); fl = torch.tensor([160, 120])
    m.keep_hidden = True
    lg, ol, _ = m(feats, fl)
    assert m.hidden.shape == (2, lg.size(1), cfg.d_model)
    assert set(m.state_dict()) == keys  # export path unaffected
    assert not any("hidden" in k or "kd" in k for k in keys)
    assert int(sub_lens(fl)[0]) == int(ol[0])


def test_vectorised_resample_matches_per_utterance_interpolate():
    from shrota3.kd import _pad_list, _src_index
    torch.manual_seed(0)
    ms, ns = [40, 33, 7, 50], [30, 41, 25, 50]
    xs = [torch.randn(m, 5) for m in ms]
    pad, m = _pad_list(xs)
    for mode in ("linear", "nearest"):
        i0, i1, lam = _src_index(torch.tensor(ns), m, max(ns), mode)
        for b, (x, n) in enumerate(zip(xs, ns)):
            got = pad[b, i0[b, :n]] * (1 - lam[b, :n, None]) + pad[b, i1[b, :n]] * lam[b, :n, None]
            assert torch.allclose(got, _resample(x, n, mode), atol=1e-5), (mode, b)


def test_kd_loss_padded_equals_list_input(tmp_path):
    st, _, _ = _store(tmp_path)
    heads = KDHeads(12, st.D, st.V)
    hid = torch.randn(2, 30, 12); olens = torch.tensor([30, 25])
    th = [st.get("a")[0], st.get("b")[0]]; tl = [st.get("a")[1], st.get("b")[1]]
    l1, _ = kd_loss(hid, olens, heads, th, tl)
    from shrota3.kd import _pad_list
    ph, pm = _pad_list(th); pl, _ = _pad_list(tl)
    l2, _ = kd_loss(hid, olens, heads, ph, pl, t_m=pm)
    assert torch.allclose(l1, l2)
