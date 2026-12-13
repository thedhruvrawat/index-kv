"""Mechanics checks on a tiny random-weight Llama (models/tiny-llama from scripts/make_tiny_model.py, or the path in
$IKV_TINY_MODEL): replay exactness,
store round trip, sparse==full at full budget, probe masses, quest at full budget == dense, rerotation."""
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TINY = Path(os.environ.get("IKV_TINY_MODEL") or ROOT / "models/tiny-llama")
pytestmark = pytest.mark.skipif(not TINY.exists(), reason="tiny model not present")

from ikv import probe, quest  # noqa: E402
from ikv.decode import greedy, reference_generate, teacher_forced_logprob  # noqa: E402
from ikv.kvstore import Store, gather_cache, load_model, prefill, rerotate_keys, save_store, truncate_cache  # noqa: E402
from ikv.pages import build_layout, fixed_pages, question_ids, stop_ids  # noqa: E402

DOC = ("INT. HOUSE - NIGHT\nThe brother opens the door and finds the letter. " * 40 +
       "EXT. STREET - DAY\nThe sister sells the house to the mayor for ten coins. " * 40)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    torch.manual_seed(0)
    model, tok = load_model(str(TINY), "float32", threads=2)
    lay = build_layout(tok, DOC, 16)
    cache = prefill(model, lay.context_ids(), chunk=64)
    out = tmp_path_factory.mktemp("store") / "doc"
    save_store(cache, lay, out, "tiny", "float32")
    return model, tok, lay, Store(out)


def test_replay_matches_generate(setup):
    model, tok, lay, st = setup
    q = question_ids(tok, lay, "Who opens the door?")
    cache, _ = st.cache_for_pages(range(lay.n_pages))
    gen, _, _, _ = greedy(model, cache, q, lay.L, 12, stop_ids(tok))
    ref = reference_generate(model, lay.context_ids() + q, 12, stop_ids(tok))
    assert gen == ref


def test_sparse_all_pages_equals_full_and_subset_differs(setup):
    model, tok, lay, st = setup
    q = question_ids(tok, lay, "Who sells the house?")
    full, _ = st.cache_for_pages(range(lay.n_pages))
    _, _, _, lf = greedy(model, full, q, lay.L, 1, stop_ids(tok), want_first_logits=True)
    allp = gather_cache(st.cache_for_pages(range(lay.n_pages))[0], st.token_positions(range(lay.n_pages)))
    _, _, _, la = greedy(model, allp, q, lay.L, 1, stop_ids(tok), want_first_logits=True)
    assert torch.allclose(lf, la, atol=1e-4)
    fixed = sorted(fixed_pages(lay, tail_tokens=16))
    sub, _ = st.cache_for_pages(fixed)
    _, _, _, ls = greedy(model, sub, q, lay.L, 1, stop_ids(tok), want_first_logits=True)
    assert not torch.allclose(lf, ls, atol=1e-4)


def test_probe_masses_sum_to_one(setup):
    model, tok, lay, st = setup
    probe.register()
    q = question_ids(tok, lay, "Who sells the house?")
    cache, _ = st.cache_for_pages(range(lay.n_pages))
    probe.STATE.reset(lay.n_pages, lay.page_size)
    model.set_attn_implementation("probe")
    try:
        greedy(model, cache, q, lay.L, 1, stop_ids(tok))
    finally:
        probe.STATE.active = False
        model.set_attn_implementation("sdpa")
    assert len(probe.STATE.mass) == model.config.num_hidden_layers
    for m in probe.STATE.mass.values():
        assert torch.allclose(m.sum(-1), torch.ones(m.shape[0]), atol=1e-3)
    sc = probe.page_scores(probe.STATE.mass)
    assert sc.shape[0] == lay.n_pages and abs(float(sc.sum()) - 1.0) < 1e-3


def test_quest_full_budget_equals_dense(setup):
    model, tok, lay, st = setup
    quest.register()
    q = question_ids(tok, lay, "Who opens the door?")
    cache, _ = st.cache_for_pages(range(lay.n_pages))
    dense, _, _, _ = greedy(model, cache, q, lay.L, 8, stop_ids(tok))
    cache, _ = st.cache_for_pages(range(lay.n_pages))
    quest.STATE.reset(lay.n_pages, lay.n_pages, fixed_pages(lay, 16), lay.page_size)
    model.set_attn_implementation("quest")
    try:
        sparse, _, _, _ = greedy(model, cache, q, lay.L, 8, stop_ids(tok))
    finally:
        quest.STATE.active = False
        model.set_attn_implementation("sdpa")
    assert sparse == dense and quest.STATE.steps >= 1


def test_rerotation_invertible_and_teacher_forcing(setup):
    model, tok, lay, st = setup
    pages = sorted(fixed_pages(lay, 16) | {lay.n_prefix_pages + 3})
    cache, _ = st.cache_for_pages(pages)
    k0 = cache.layers[0].keys.clone()
    idx = st.token_positions(pages)
    rerotate_keys(model, cache, idx, torch.arange(len(idx)))
    assert not torch.allclose(cache.layers[0].keys, k0, atol=1e-5)
    rerotate_keys(model, cache, torch.arange(len(idx)), idx)
    assert torch.allclose(cache.layers[0].keys, k0, atol=1e-4)
    q = question_ids(tok, lay, "Who?")
    s, m = teacher_forced_logprob(model, cache, q, tok.encode("The brother", add_special_tokens=False), lay.L)
    assert s <= 0 and m <= 0
    truncate_cache(cache, len(idx))
    assert cache.layers[0].keys.shape[2] == len(idx)


def test_influence_gradient_and_fusion(setup):
    from ikv import influence
    from ikv.select import fuse_orders
    model, tok, lay, st = setup
    influence.register()
    q = question_ids(tok, lay, "Who sells the house?")
    cache, _ = st.cache_for_pages(range(lay.n_pages))
    ans = tok.encode("The sister", add_special_tokens=False)
    g, lp = influence.page_influence(model, cache, q, ans, lay.L, lay.n_pages, lay.page_size)
    assert g.shape[0] == lay.n_pages and torch.isfinite(g).all() and lp <= 0
    assert float(g.abs().sum()) > 0
    assert cache.layers[0].keys.shape[2] == lay.L and not cache.layers[0].keys.requires_grad
    # the bias-free forward must reproduce the ordinary first logits
    _, _, _, l0 = greedy(model, cache, q, lay.L, 1, stop_ids(tok), want_first_logits=True)
    cache2, _ = st.cache_for_pages(range(lay.n_pages))
    _, _, _, l1 = greedy(model, cache2, q, lay.L, 1, stop_ids(tok), want_first_logits=True)
    assert torch.allclose(l0, l1, atol=1e-4)
    assert fuse_orders([[1, 2, 3], [3, 4, 1]])[:2] == [1, 3]
