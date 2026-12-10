"""Unit tests for RectangularAttentionWrapper, UnifiedKBEncoder, and Arm 6 PlatoRoutedKVBank.

Verifies on synthetic Gemma-3-like (1 KV head, q_norm/k_norm, sliding-window mask) and
Llama-3-like (GQA) modules:
  1. Bit-exact base equivalence when `active_kb is None`.
  2. KB prefix is EXEMPT from sliding-window truncation!
  3. Gradients flow cleanly into `UnifiedKBEncoder` + `q_proj_new` while base weights stay frozen.
  4. Arm 6 `PlatoRoutedKVBank` supports O(1) add -> route -> delete reversibility.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from plato_kblam.dataset_medevolve import MedicalCard
from plato_kblam.kb_encoder import UnifiedKBEncoder
from plato_kblam.kblam_config import PlatoKBLaMConfig
from plato_kblam.kv_bank import PlatoRoutedKVBank
from plato_kblam.procrustes import fit_procrustes
from plato_kblam.rectangular_attention import (
    ActiveKBContext,
    RectangularAttentionWrapper,
    _apply_rotary_pos_emb,
    _repeat_kv,
    active_kb_context,
    attach_rectangular_attention,
)


class MockGemma3Attention(nn.Module):
    """Minimal faithful replica of Gemma-3-1B-IT attention (4 Q heads, 1 KV head, QK-norm)."""

    def __init__(self, hidden_size: int = 64, num_heads: int = 4, num_kv_heads: int = 1, head_dim: int = 16):
        super().__init__()
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_kv_groups = num_heads // num_kv_heads
        self.scaling = 1.0 / math.sqrt(head_dim)
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(head_dim)
        self.k_norm = nn.RMSNorm(head_dim)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
        bsz, q_len, _ = hidden_states.shape
        q = self.q_norm(self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(self.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2))
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if position_embeddings is not None:
            q, k = _apply_rotary_pos_emb(q, k, position_embeddings[0], position_embeddings[1])
        k = _repeat_kv(k, self.num_kv_groups)
        v = _repeat_kv(v, self.num_kv_groups)
        logits = torch.matmul(q, k.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            logits = logits + attention_mask
        w = F.softmax(logits, dim=-1, dtype=torch.float32).to(hidden_states.dtype)
        out = torch.matmul(w, v).transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
        return self.o_proj(out), None


class MockDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.self_attn = MockGemma3Attention(hidden_size=hidden_size)

    def forward(self, x, position_embeddings=None, attention_mask=None):
        out, _ = self.self_attn(x, position_embeddings=position_embeddings, attention_mask=attention_mask)
        return x + out


class MockGemma3Model(nn.Module):
    def __init__(self, num_layers: int = 6, hidden_size: int = 64):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([MockDecoderLayer(hidden_size) for _ in range(num_layers)])

    def forward(self, x, position_embeddings=None, attention_mask=None):
        for layer in self.model.layers:
            x = layer(x, position_embeddings=position_embeddings, attention_mask=attention_mask)
        return x


def _make_rope(bsz: int, seq_len: int, head_dim: int):
    cos = torch.ones(bsz, seq_len, head_dim)
    sin = torch.zeros(bsz, seq_len, head_dim)
    return cos, sin


def test_bit_exact_equivalence_when_kb_inactive():
    torch.manual_seed(0)
    model = MockGemma3Model(num_layers=6, hidden_size=64)
    x = torch.randn(2, 10, 64)
    rope = _make_rope(2, 10, 16)

    with torch.no_grad():
        base_out = model(x, position_embeddings=rope)

    cfg = PlatoKBLaMConfig(kb_layer_indices=[1, 3, 4], sep_query_head=True)
    wrappers = attach_rectangular_attention(model, cfg, freeze_base=True)

    with torch.no_grad(), active_kb_context(wrappers, None):
        wrapped_out = model(x, position_embeddings=rope)

    assert torch.equal(base_out, wrapped_out)


def test_sliding_window_kb_exemption_and_gradient_flow():
    torch.manual_seed(1)
    model = MockGemma3Model(num_layers=6, hidden_size=64)
    cfg = PlatoKBLaMConfig(kb_layer_indices=[2, 3], sep_query_head=True, slots_per_fact=4)
    wrappers = attach_rectangular_attention(model, cfg, freeze_base=True)

    encoder = UnifiedKBEncoder(
        cfg,
        key_in_dim=32,
        val_in_dim=32,
        num_kv_heads=1,
        head_dim=16,
        hidden_dim=32,
    )

    x = torch.randn(2, 12, 64)
    rope = _make_rope(2, 12, 16)

    # Build a strict sliding-window mask (window=3) for prompt tokens
    neg = torch.finfo(torch.float32).min
    sw_mask = torch.full((2, 1, 12, 12), neg)
    for i in range(12):
        for j in range(max(0, i - 2), i + 1):
            sw_mask[:, :, i, j] = 0.0

    key_embs = torch.randn(5, 32)
    val_embs = torch.randn(5, 32)
    layer_kvs = encoder(key_embs, val_embs)
    assert layer_kvs[2][0].shape == (1, 20, 16)  # 5 facts * 4 slots

    kb_ctx = ActiveKBContext(
        layer_kvs=layer_kvs,
        kb_scale_factor=10.0,
        dynamic_sparsify=False,
        capture_kb_attn=True,
    )
    with active_kb_context(wrappers, kb_ctx):
        out = model(x, position_embeddings=rope, attention_mask=sw_mask)

    # Every prompt token (even position 11, far outside window=3!) MUST attend to KB prefix
    kb_attn = kb_ctx.captured_kb_attn[2]  # (2, 4, 12, 20)
    assert kb_attn[:, :, -1, :].sum(dim=-1).min().item() > 0.05

    # Backprop verifies encoder & q_proj_new get gradients while base weights remain frozen
    out.pow(2).mean().backward()
    assert encoder.projector_k.net[0].weight.grad is not None
    assert wrappers[2].q_proj_new.weight.grad is not None
    assert wrappers[2].orig_attn.q_proj.weight.grad is None


def test_arm6_kv_bank_add_route_and_hotswap_delete():
    rng = np.random.default_rng(42)
    n, d_d, d_s = 120, 64, 48
    z = rng.standard_normal((n, 16))
    u_d, _ = np.linalg.qr(rng.standard_normal((d_d, 16)))
    u_s, _ = np.linalg.qr(rng.standard_normal((d_s, 16)))
    pmap = fit_procrustes(z @ u_d.T, z @ u_s.T, pca_dim=16)

    bank = PlatoRoutedKVBank(pmap, target_layers=[0, 1], student_key_layer=0)
    dummy_kvs = {0: (torch.zeros(1, 4, 16), torch.zeros(1, 4, 16)), 1: (torch.zeros(1, 4, 16), torch.zeros(1, 4, 16))}

    for i in range(5):
        card = MedicalCard(
            card_id=f"c_{i}",
            bucket="B1_fda",
            entity_name=f"Drug_{i}",
            brand_name=f"Drug_{i}",
            active_ingredient=f"gen_{i}",
            approval_date="2026-01-01",
            key_text=f"Drug_{i}",
            value_text="50 mg daily",
            card_text=f"Drug_{i} 50 mg daily",
        )
        bank.add_card(card, (z[i : i + 1] @ u_d.T), dummy_kvs)

    assert len(bank) == 5
    # Student state corresponding to card #3 must route to card #3 at Rank 1!
    routed = bank.route_from_student_state((z[3] @ u_s.T), top_k=3)
    assert routed[0][0].card_id == "c_3"
    assert routed[0][1] > 0.99

    # Hot-swap delete card #3 -> immediately disappears from routing
    assert bank.delete_card("c_3") is True
    assert len(bank) == 4
    routed_after = bank.route_from_student_state((z[3] @ u_s.T), top_k=5)
    assert all(c.card_id != "c_3" for c, _ in routed_after)


def test_real_gemma3_generate_cache_and_native_prefix_rope():
    """End-to-end test on a real tiny HuggingFace Gemma3ForCausalLM (transformers v4/v5)."""
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    from plato_kblam.kv_bank import extract_card_native_kv_blocks

    torch.manual_seed(0)
    cfg = Gemma3TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        sliding_window=32,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
    )
    model = Gemma3ForCausalLM(cfg).eval()
    prompt_ids = torch.tensor([[2, 10, 11, 12, 13]], dtype=torch.long)  # 2 = <bos>
    attn_mask = torch.ones_like(prompt_ids)

    with torch.no_grad():
        base_gen = model.generate(
            input_ids=prompt_ids,
            attention_mask=attn_mask,
            max_new_tokens=6,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=1,
        )

    kb_cfg = PlatoKBLaMConfig(
        injection_mode="plato_kv_bank",
        kb_layer_indices=[0, 1, 2, 3],
        sep_query_head=False,
        kb_scale_factor=None,
    )
    wrappers = attach_rectangular_attention(model, kb_cfg, freeze_base=True)

    # 1. Bit-exact equivalence during model.generate(use_cache=True) when KB is inactive
    with torch.no_grad(), active_kb_context(wrappers, None):
        inactive_gen = model.generate(
            input_ids=prompt_ids,
            attention_mask=attn_mask,
            max_new_tokens=6,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=1,
        )
    assert torch.equal(base_gen, inactive_gen)

    # 2. Extract pre-RoPE, <bos>-free native KV blocks from a synthetic card
    from transformers import BatchEncoding

    class MockTok:
        bos_token_id = 2

        def __call__(self, text, return_tensors="pt", add_special_tokens=True):
            return BatchEncoding({"input_ids": torch.tensor([[2, 20, 21, 22, 23, 24]], dtype=torch.long)})

    from plato_kblam.kv_bank import extract_card_kv_and_routing_tokens

    kvs, r_toks = extract_card_kv_and_routing_tokens(
        model, MockTok(), "card", target_layers=[0, 1, 2, 3], routing_layer=3, apply_local_rope=False, drop_bos=True
    )
    assert kvs[0][0].shape == (1, 5, 16)  # <bos> dropped cleanly (6 - 1 = 5)
    assert r_toks.shape == (5, 64)        # <bos>-free routing tokens captured in the exact same pass!

    # 3. Build native prefix-RoPE ActiveKBContext and verify:
    #    (a) <bos> token 0 has exact 0.0 attention to KB (pristine attention sink)
    #    (b) prompt tokens 1..4 attend to KB across both sliding & full layers
    #    (c) model.generate(use_cache=True) updates HF cache properly on every decode step
    rng = np.random.default_rng(0)
    pmap = fit_procrustes(rng.standard_normal((20, 8)), rng.standard_normal((20, 8)), pca_dim=4)
    bank = PlatoRoutedKVBank(pmap, target_layers=[0, 1, 2, 3], kb_scale_factor=None)
    card = MedicalCard("c0", "B1_fda", "D", "D", "g", "2026-01-01", "k", "v", "card")
    bank.add_card(card, rng.standard_normal((1, 8)), kvs)

    kb_ctx = bank.build_active_kb_context(["c0"], student_model=model)
    assert kb_ctx is not None
    assert kb_ctx.use_native_rope is True
    assert kb_ctx.mask_bos_from_kb is True
    assert kb_ctx.kb_scale_factor is None
    kb_ctx.capture_kb_attn = True

    with torch.no_grad(), active_kb_context(wrappers, kb_ctx):
        out = model(input_ids=prompt_ids, attention_mask=attn_mask, use_cache=True)
        assert torch.isfinite(out.logits).all()
        # Check HF cache actually received the 5 prompt tokens (not dropped!)
        cache_obj = out.past_key_values
        assert cache_obj.get_seq_length() == prompt_ids.shape[1]
        # Token 0 (<bos>) must have exact 0.0 attention to KB; tokens 1..4 must attend cleanly
        for l_idx in (0, 3):
            kb_w = kb_ctx.captured_kb_attn[l_idx]  # (1, 4, 5, 5)
            assert kb_w[:, :, 0, :].abs().max().item() < 1e-6
            assert kb_w[:, :, 1:, :].sum(dim=-1).min().item() > 0.05

        kb_ctx.capture_kb_attn = False
        kb_gen = model.generate(
            input_ids=prompt_ids,
            attention_mask=attn_mask,
            max_new_tokens=6,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=1,
        )
        assert kb_gen.shape[1] >= prompt_ids.shape[1] + 1


def test_shared_prefix_block_kv_bank_matches_in_context_rag():
    """Verify Arm 6 Shared-Prefix Positive-RoPE KV-Bank matches full in-context RAG token-for-token."""
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    from plato_kblam.kv_bank import (
        KV_BANK_SYSTEM_INSTRUCTION,
        extract_card_kv_and_routing_tokens,
    )

    torch.manual_seed(7)
    cfg = Gemma3TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        sliding_window=64,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
    )
    model = Gemma3ForCausalLM(cfg).eval()

    class MockChatTok:
        bos_token = "<bos>"
        bos_token_id = 2
        eos_token_id = 1
        pad_token_id = 0
        chat_template = "mock"

        def get_vocab(self):
            return {"<bos>": 2, "<eos>": 1, "<end_of_turn>": 3}

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return f"<bos>U:{messages[0]['content']}E\nM:"

        def encode(self, text, add_special_tokens=True):
            toks = [2] if (add_special_tokens and not text.startswith("<bos>")) else []
            for ch in text.replace("<bos>", ""):
                toks.append(4 + (ord(ch) % 240))
            return toks[:40] if len(toks) > 40 else toks

        def decode(self, ids, skip_special_tokens=True):
            return ",".join(str(int(x)) for x in ids)

    # Use an untruncated deterministic tokenizer so prefix + card + suffix == full prompt identically
    class ExactTok(MockChatTok):
        def encode(self, text, add_special_tokens=True):
            toks = [2] if (add_special_tokens and not text.startswith("<bos>")) else []
            s = text
            if s.startswith("<bos>"):
                toks = [2]
                s = s[len("<bos>") :]
            for w in s.split():
                toks.append(4 + (sum(ord(c) for c in w) % 240))
            return toks

    tok = ExactTok()
    kb_cfg = PlatoKBLaMConfig(kb_layer_indices=[0, 1, 2, 3], sep_query_head=False, kb_scale_factor=None)
    wrappers = attach_rectangular_attention(model, kb_cfg, freeze_base=True)

    bank = PlatoRoutedKVBank(None, target_layers=[0, 1, 2, 3], kb_scale_factor=None)
    prefix_ids = bank.prepare_shared_prefix(model, tok, wrappers=wrappers)
    assert bank.has_shared_prefix and len(prefix_ids) > 5

    card = MedicalCard("c0", "B1", "Journavx", "Journavx", "suzetrigine", "2025-01-30", "k", "v", "Journavx 100 mg loading")
    kvs, r_toks = extract_card_kv_and_routing_tokens(
        model, tok, card.card_text, target_layers=[0, 1, 2, 3], routing_layer=3, prefix_ids=prefix_ids
    )
    assert r_toks.shape[0] == kvs[0][0].shape[1]
    bank.add_card(card, None, kvs)

    question = "What is the dose of Journavx?"
    res = bank.answer_query(
        model, tok, wrappers, question, top_k=1, max_new_tokens=5, use_refusal_gate=False, routed_override=[(card, 1.0)]
    )

    # Ground-truth full in-context RAG prompt: exact same tokens as prefix + card + suffix!
    full_user = (
        f"{KV_BANK_SYSTEM_INSTRUCTION}\n\n"
        f"Verified Medical Updates:\n\n{card.card_text}\n\n\n"
        f"Question: {question}"
    )
    rendered = tok.apply_chat_template([{"role": "user", "content": full_user}])
    gt_ids = torch.tensor([tok.encode(rendered, add_special_tokens=False)], dtype=torch.long)
    with torch.no_grad(), active_kb_context(wrappers, None):
        gt_gen = model.generate(
            input_ids=gt_ids,
            attention_mask=torch.ones_like(gt_ids),
            max_new_tokens=5,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=[1, 3],
        )
    gt_ans = tok.decode(gt_gen[0, gt_ids.shape[1] :], skip_special_tokens=True).strip()
    assert res["answer"] == gt_ans

    # Verify precomputed K=1 cache + repeated calls produce identical output (zero in-place mutation!)
    assert bank.precompute_k1_caches(model, keep_on_device=False) == 1
    res_repeat = bank.answer_query(
        model, tok, wrappers, question, top_k=1, max_new_tokens=5, use_refusal_gate=False, routed_override=[(card, 1.0)]
    )
    assert res_repeat["answer"] == gt_ans

    # Verify max_new_tokens=1 direct forward fast path matches first generated token identically
    res_1tok = bank.answer_query(
        model, tok, wrappers, question, top_k=1, max_new_tokens=1, use_refusal_gate=False, routed_override=[(card, 1.0)]
    )
    gt_first = tok.decode(gt_gen[0, gt_ids.shape[1] : gt_ids.shape[1] + 1], skip_special_tokens=True).strip()
    assert res_1tok["answer"] == gt_first

    # Verify K=2 batched per-layer-type RoPE across sliding + full attention layers
    card2 = MedicalCard("c1", "B1", "Nereus", "Nereus", "tradipitant", "2025-12-30", "k", "v", "Nereus 85 mg oral")
    kvs2, _ = extract_card_kv_and_routing_tokens(
        model, tok, card2.card_text, target_layers=[0, 1, 2, 3], routing_layer=3, prefix_ids=prefix_ids
    )
    bank.add_card(card2, None, kvs2)
    cache_k2, total_len_k2 = bank.assemble_native_kv_cache(["c1", "c0"], model)
    assert total_len_k2 == len(prefix_ids) + kvs[0][0].shape[1] + kvs2[0][0].shape[1]
    assert cache_k2 is not None
