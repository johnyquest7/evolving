"""Unit tests for closed-form Orthogonal Procrustes, PCA compression, chaining, and refiner."""

from __future__ import annotations

import numpy as np
import torch

from plato_kblam.procrustes import (
    ContrastiveProcrustesRefiner,
    ProcrustesMap,
    compose_procrustes_chain,
    fit_procrustes,
    make_control_map,
)


def test_procrustes_exact_orthogonal_recovery():
    rng = np.random.default_rng(0)
    n, d = 300, 64
    x = rng.standard_normal((n, d)) + 2.5
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    true_scale = 0.35
    true_shift = rng.standard_normal(d)
    y = true_scale * ((x - x.mean(axis=0)) @ q) + true_shift

    pmap = fit_procrustes(x, y, pca_dim=None, scale_mode="norm_match")
    y_hat = pmap.transform(x)
    assert np.allclose(y_hat, y, atol=1e-5)
    assert abs(pmap.scale - true_scale) < 1e-5
    assert pmap.fit_stats["calibration_mean_cosine"] > 0.9999


def test_procrustes_pca_roundtrip_and_save_load(tmp_path):
    rng = np.random.default_rng(7)
    # Rank-32 signal embedded in (128 -> 96) spaces
    z = rng.standard_normal((200, 32))
    u1, _ = np.linalg.qr(rng.standard_normal((128, 32)))
    u2, _ = np.linalg.qr(rng.standard_normal((96, 32)))
    x = z @ u1.T + 1.0
    y = 0.5 * (z @ u2.T) - 0.5

    pmap = fit_procrustes(x, y, pca_dim=32, scale_mode="norm_match")
    z_d = pmap.encode_donor_pca(x)
    y_from_pca = pmap.decode_donor_pca_to_recipient(z_d)
    y_direct = pmap.transform(x)
    assert np.allclose(y_from_pca, y_direct, atol=1e-4)
    assert np.allclose(y_from_pca, y, atol=1e-4)

    save_stem = tmp_path / "pmap_test"
    pmap.save(save_stem)
    loaded = ProcrustesMap.load(save_stem)
    assert np.allclose(loaded.transform(x), y_direct, atol=1e-5)
    assert loaded.pca_dim == 32


def test_procrustes_chaining_a_b_c_matches_direct():
    rng = np.random.default_rng(123)
    z = rng.standard_normal((250, 24))
    u_a, _ = np.linalg.qr(rng.standard_normal((64, 24)))
    u_b, _ = np.linalg.qr(rng.standard_normal((48, 24)))
    u_c, _ = np.linalg.qr(rng.standard_normal((80, 24)))

    h_a = 1.8 * (z @ u_a.T) + 0.3
    h_b = 0.7 * (z @ u_b.T) - 0.2
    h_c = 1.2 * (z @ u_c.T) + 0.9

    map_ab = fit_procrustes(h_a, h_b, pca_dim=24)
    map_bc = fit_procrustes(h_b, h_c, pca_dim=24)
    map_ac_direct = fit_procrustes(h_a, h_c, pca_dim=24)
    map_ac_chain = compose_procrustes_chain(map_ab, map_bc)

    assert np.allclose(map_ac_chain.transform(h_a), map_ac_direct.transform(h_a), atol=1e-4)
    # Also verify PCA-space chained projection matches recipient PCA coordinates
    z_a = map_ac_chain.encode_donor_pca(h_a)
    y_chain = map_ac_chain.decode_donor_pca_to_recipient(z_a)
    assert np.allclose(y_chain, h_c, atol=1e-4)


def test_control_map_and_contrastive_refiner_identity_init():
    rng = np.random.default_rng(9)
    x = rng.standard_normal((80, 32))
    y = rng.standard_normal((80, 24))
    pmap = fit_procrustes(x, y)
    ctrl = make_control_map(pmap, mode="random_orthogonal", seed=42)
    assert ctrl.rotation.shape == (32, 24)

    refiner = ContrastiveProcrustesRefiner(dim=32)
    inp = torch.randn(16, 32)
    out = refiner(inp)
    expected = torch.nn.functional.normalize(inp, dim=-1)
    assert torch.allclose(out, expected, atol=1e-6)
    loss = refiner.info_nce_loss(inp, inp)
    assert torch.isfinite(loss) and loss.item() > 0.0

    # Many-to-one QA -> unique card bank (no duplicate-card false negatives)
    unique_keys = torch.randn(6, 32)
    labels = torch.tensor([0, 0, 1, 1, 2, 3, 4, 5, 2, 3, 4, 5, 0, 1, 2, 3])
    loss_m2o = refiner.info_nce_loss(inp, unique_keys, target_labels=labels)
    assert torch.isfinite(loss_m2o) and loss_m2o.item() > 0.0
    loss_m2o.backward()
    assert refiner.delta.weight.grad is not None

    # Low-rank refiner: exact identity at init, gradient flow into both factors, round-trip load
    lr_ref = ContrastiveProcrustesRefiner(dim=32, rank=8)
    assert torch.allclose(lr_ref(inp), expected, atol=1e-6)
    lr_loss = lr_ref.info_nce_loss(inp, unique_keys, target_labels=labels)
    lr_loss.backward()
    assert lr_ref.up.weight.grad is not None and lr_ref.down.weight.grad is not None
    reloaded = ContrastiveProcrustesRefiner.from_state_dict(lr_ref.state_dict())
    assert reloaded.rank == 8 and reloaded.dim == 32
    assert torch.allclose(reloaded(inp), lr_ref(inp), atol=1e-6)


def test_platonic_maxsim_rescues_boilerplate_dilution():
    from plato_kblam.platonic_maxsim import (
        merge_card_view_tokens,
        score_platonic_maxsim,
        split_flat_tokens,
    )

    rng = np.random.default_rng(77)
    d_shared, d_d, d_s = 24, 64, 48
    u_d, _ = np.linalg.qr(rng.standard_normal((d_d, d_shared)))
    u_s, _ = np.linalg.qr(rng.standard_normal((d_s, d_shared)))

    # Fit exact Procrustes on calibration tokens
    z_cal = rng.standard_normal((400, d_shared))
    pmap = fit_procrustes(z_cal @ u_d.T + 1.5, 0.4 * (z_cal @ u_s.T) - 0.5, pca_dim=d_shared)
    pmap_ctrl = make_control_map(pmap, mode="random_orthogonal", seed=11)

    # 20 cards: each has 15 shared boilerplate tokens + 1 unique rare entity token
    n_cards = 20
    boilerplate = rng.standard_normal((15, d_shared))
    entities = rng.standard_normal((n_cards, d_shared))

    flat_card_toks = []
    counts = []
    slices = []
    for i in range(n_cards):
        c_z = np.vstack([boilerplate + 0.05 * rng.standard_normal((15, d_shared)), entities[i : i + 1]])
        flat_card_toks.append(c_z @ u_d.T + 1.5)
        counts.append(c_z.shape[0])
        slices.append((f"card_{i}", i, i + 1))

    card_tok_list = merge_card_view_tokens(
        split_flat_tokens(np.concatenate(flat_card_toks, axis=0), counts),
        slices,
    )

    # 20 queries: 12 boilerplate tokens + 1 matching entity token (heavy boilerplate dilution!)
    query_tok_list = []
    for i in range(n_cards):
        q_z = np.vstack([boilerplate[:12] + 0.05 * rng.standard_normal((12, d_shared)), entities[i : i + 1]])
        query_tok_list.append(0.4 * (q_z @ u_s.T) - 0.5)

    res = score_platonic_maxsim(query_tok_list, card_tok_list, pmap, modes=("mean", "margin", "sharp"), top_k=5)
    for mode in ("margin", "sharp"):
        r1 = sum(1 for i, preds in enumerate(res[mode]) if preds[0] == f"card_{i}") / n_cards
        assert r1 == 1.0, f"Expected 100% Recall@1 for {mode}, got {r1}"

    ctrl = score_platonic_maxsim(query_tok_list, card_tok_list, pmap_ctrl, modes=("sharp",), top_k=5)
    ctrl_r1 = sum(1 for i, preds in enumerate(ctrl["sharp"]) if preds[0] == f"card_{i}") / n_cards
    assert ctrl_r1 < 0.35

    # Online single-query TokenMaxSimIndex (self_maxsim / plato_maxsim) + O(1) delete
    from plato_kblam.platonic_maxsim import TokenMaxSimIndex

    idx = TokenMaxSimIndex(center_by_card_mean=True)
    for cid, d_toks in card_tok_list:
        proj_c = pmap.donor_pca_to_recipient_pca(pmap.encode_donor_pca(d_toks))
        idx.add_card(cid, proj_c)
    assert len(idx) == n_cards
    q0_proj = pmap.encode_recipient_pca(query_tok_list[3])
    hits = idx.retrieve(q0_proj, top_k=3, mode="sharp")
    assert hits[0][0] == "card_3"
    assert idx.delete_card("card_3") is True
    assert len(idx) == n_cards - 1
    hits_after = idx.retrieve(q0_proj, top_k=5, mode="sharp")
    assert all(cid != "card_3" for cid, _ in hits_after)
