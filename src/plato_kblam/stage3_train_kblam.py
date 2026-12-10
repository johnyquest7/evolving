"""Gate 3: Controlled Mixed-Precision (bf16) Trainer for Arms 2, 3, 4, and 5.

Designed specifically for BOTH:
  - Windows WSL2 + NVIDIA RTX 3090 (24 GB VRAM, native Ampere bf16 Tensor Cores)
  - MacBook Pro M5 Pro (128 GB Unified Memory, MPS bf16)

Supported controlled experimental arms:
  - `lora`:           Arm 2 — Continual LoRA SFT (r=32, alpha=64) on MedEvolve-KB cards + QA
  - `classic_kblam`:  Arm 3 — Classic KBLaM (MiniLM 1-vec K & V, blind `layer % 3 == 0`)
  - `plato_kblam_1`:  Arm 4 — Plato-KBLaM 1-slot (256-d Procrustes Keys + localized band L5-L14)
  - `plato_kblam_4`:  Arm 5 — Plato-KBLaM 4-slot (256-d Procrustes Keys + localized band L5-L14 + 4-slot V)

Usage (RTX 3090 / M5 Pro):
    python -m plato_kblam.stage3_train_kblam \
        --arm plato_kblam_4 \
        --stage1-artifacts artifacts/stage1 \
        --output-dir results/stage3_plato_kblam_4 \
        --checkpoint-dir artifacts/checkpoints/plato_kblam_4 \
        --epochs 4
"""

from __future__ import annotations

import argparse
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from plato_kblam.dataset_medevolve import DEFAULT_FDA_JSON, ClinicalQA, MedicalCard, build_medevolve_benchmark
from plato_kblam.device import empty_device_cache, get_autocast_context, resolve_runtime
from plato_kblam.kb_encoder import UnifiedKBEncoder, infer_kv_geometry
from plato_kblam.kblam_config import (
    PlatoKBLaMConfig,
    make_classic_kblam_layers,
    make_plato_localized_layers,
)
from plato_kblam.metrics import aggregate_qa_scores, score_single_qa
from plato_kblam.models import (
    DEFAULT_STUDENT_ID,
    encode_chat_prompt,
    get_primary_turn_end_token_id,
    get_stop_token_ids,
    get_text_layers,
    load_model_and_tokenizer,
)
from plato_kblam.procrustes import ProcrustesMap
from plato_kblam.rectangular_attention import (
    ActiveKBContext,
    active_kb_context,
    attach_rectangular_attention,
)
from plato_kblam.stage0_baseline import evaluate_forgetting_anchors

ArmType = Literal["lora", "classic_kblam", "plato_kblam_1", "plato_kblam_4"]


def _format_qa_pair(question: str, answer: str) -> tuple[str, str]:
    user_prompt = (
        "You are a clinical pharmacology assistant. Answer every part of the question completely "
        "and concisely in 1-2 sentences, preserving exact drug names, active ingredients, "
        "indications, dosages, and schedules.\n\n"
        f"Question: {question}"
    )
    return user_prompt, answer


def _encode_sentence_embeddings(texts: list[str], model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(model_name, device="cpu")
    emb = st.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return emb.astype(np.float32)


def _train_lora_arm(
    student_id: str,
    train_qas: list[ClinicalQA],
    eval_qas: list[ClinicalQA],
    profile,
    *,
    epochs: int,
    lr: float,
    grad_accum: int,
    checkpoint_dir: Path,
    hf_token: Optional[str],
    seed: int,
) -> dict:
    from peft import LoraConfig, TaskType, get_peft_model

    model, tok = load_model_and_tokenizer(student_id, profile=profile, hf_token=hf_token)
    model.config.use_cache = False
    if profile.use_gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    turn_end_id = get_primary_turn_end_token_id(model, tok)
    stop_ids = get_stop_token_ids(model, tok)
    history = []
    step = 0
    for ep in range(epochs):
        random.shuffle(train_qas)
        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for i, qa in enumerate(tqdm(train_qas, desc=f"[Arm 2 LoRA] Epoch {ep+1}/{epochs}")):
            user_prompt, ans = _format_qa_pair(qa.question, qa.expected_answer)
            p_ids = encode_chat_prompt(tok, user_prompt)["input_ids"][0].tolist()
            a_ids = tok.encode(ans, add_special_tokens=False) + [turn_end_id]
            full_ids = torch.tensor([p_ids + a_ids], dtype=torch.long, device=profile.device)
            labels = full_ids.clone()
            labels[:, : len(p_ids)] = -100

            with get_autocast_context(profile):
                out = model(input_ids=full_ids, labels=labels, use_cache=False)
                loss = out.loss / grad_accum
            loss.backward()
            accum_loss += float(out.loss.item())

            if (i + 1) % grad_accum == 0 or (i + 1) == len(train_qas):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                history.append({"step": step, "epoch": ep + 1, "loss": round(accum_loss / grad_accum, 4)})
                accum_loss = 0.0

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(checkpoint_dir)
    model.eval()

    # Evaluate on held-out / full QAs + Catastrophic Forgetting on established medical anchors!
    scores = []
    for qa in tqdm(eval_qas, desc="[Arm 2 LoRA] Evaluating"):
        user_prompt, _ = _format_qa_pair(qa.question, "")
        enc = encode_chat_prompt(tok, user_prompt, device=profile.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=stop_ids,
            )
        pred = tok.decode(gen[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        scores.append(score_single_qa(qa, pred))

    anchor_acc_after = evaluate_forgetting_anchors(model, tok)
    del model
    empty_device_cache(profile.device_type)
    return {
        "train_history": history,
        "metrics": aggregate_qa_scores(scores),
        "established_anchor_acc_after": anchor_acc_after,
    }


def _train_kblam_arm(
    arm: ArmType,
    student_id: str,
    cards: list[MedicalCard],
    train_qas: list[ClinicalQA],
    eval_qas: list[ClinicalQA],
    stage1_artifacts: Path,
    profile,
    *,
    donor_layer: int,
    student_layer: int,
    pca_dim: int,
    dense_model: str,
    kb_train_context_size: int,
    epochs: int,
    lr: float,
    grad_accum: int,
    checkpoint_dir: Path,
    hf_token: Optional[str],
) -> dict:
    model, tok = load_model_and_tokenizer(student_id, profile=profile, hf_token=hf_token)
    model.config.use_cache = False
    num_layers = len(get_text_layers(model))

    is_plato = arm in ("plato_kblam_1", "plato_kblam_4")
    slots = 4 if arm == "plato_kblam_4" else 1
    layer_indices = (
        make_plato_localized_layers(num_layers, student_peak_layer=student_layer)
        if is_plato
        else make_classic_kblam_layers(num_layers, frequency=3)
    )

    kb_cfg = PlatoKBLaMConfig(
        base_model_id=student_id,
        injection_mode="plato_kblam" if is_plato else "continuous_kblam",
        kb_layer_indices=layer_indices,
        donor_key_layer=donor_layer,
        student_key_layer=student_layer,
        pca_dim=pca_dim,
        sep_query_head=True,
        kb_scale_factor=10.0,
        dynamic_sparsify=False,
        slots_per_fact=slots,
    )
    wrappers = attach_rectangular_attention(model, kb_cfg, freeze_base=True)
    num_kv_heads, head_dim = infer_kv_geometry(model, layer_indices)

    # Prepare card key & value embeddings
    card_id_to_idx = {c.card_id: i for i, c in enumerate(cards)}
    val_embs_np = _encode_sentence_embeddings([c.card_text for c in cards], dense_model)

    if is_plato:
        pmap = ProcrustesMap.load(stage1_artifacts / f"procrustes_d{donor_layer}_s{student_layer}_k{pca_dim}")
        donor_blob = torch.load(stage1_artifacts / "donor_card_views.pt", map_location="cpu", weights_only=False)
        views_dict = donor_blob["card_donor_views"]
        key_rows = []
        for c in cards:
            v_arr = views_dict[c.card_id]
            z_d = pmap.encode_donor_pca(v_arr.mean(axis=0, keepdims=True))
            z_r = pmap.donor_pca_to_recipient_pca(z_d)[0]
            key_rows.append(z_r / (np.linalg.norm(z_r) + 1e-12))
        key_embs_np = np.stack(key_rows, axis=0).astype(np.float32)
    else:
        key_embs_np = _encode_sentence_embeddings([c.key_text for c in cards], dense_model)

    key_embs_all = torch.tensor(key_embs_np, dtype=torch.float32, device=profile.device)
    val_embs_all = torch.tensor(val_embs_np, dtype=torch.float32, device=profile.device)

    encoder = UnifiedKBEncoder(
        kb_cfg,
        key_in_dim=key_embs_all.shape[-1],
        val_in_dim=val_embs_all.shape[-1],
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        hidden_dim=512,
        mlp_depth=1,
    ).to(device=profile.device, dtype=profile.model_dtype)

    trainable_params = list(encoder.parameters())
    for w in wrappers.values():
        if w.q_proj_new is not None:
            trainable_params.extend(w.q_proj_new.parameters())

    n_trainable = sum(p.numel() for p in trainable_params if p.requires_grad)
    print(f"[{arm}] Layers={layer_indices} | slots={slots} | Trainable params: {n_trainable:,}")

    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    total_steps = max(1, math.ceil((len(train_qas) * epochs) / grad_accum))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    turn_end_id = get_primary_turn_end_token_id(model, tok)
    stop_ids = get_stop_token_ids(model, tok)
    history = []
    step = 0
    all_card_indices = list(range(len(cards)))

    for ep in range(epochs):
        random.shuffle(train_qas)
        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for i, qa in enumerate(tqdm(train_qas, desc=f"[{arm}] Epoch {ep+1}/{epochs}")):
            user_prompt, ans = _format_qa_pair(qa.question, qa.expected_answer)
            p_ids = encode_chat_prompt(tok, user_prompt)["input_ids"][0].tolist()
            a_ids = tok.encode(ans, add_special_tokens=False) + [turn_end_id]
            full_ids = torch.tensor([p_ids + a_ids], dtype=torch.long, device=profile.device)
            labels = full_ids.clone()
            labels[:, : len(p_ids)] = -100

            # Sample active KB subset including the gold card (or purely distractors for B4 refusal!)
            k_ctx = min(kb_train_context_size, len(cards))
            if qa.target_card_id and qa.target_card_id in card_id_to_idx:
                gold_i = card_id_to_idx[qa.target_card_id]
                others = [idx for idx in all_card_indices if idx != gold_i]
                chosen = [gold_i] + random.sample(others, min(k_ctx - 1, len(others)))
                random.shuffle(chosen)
            else:
                chosen = random.sample(all_card_indices, k_ctx)

            idx_t = torch.tensor(chosen, dtype=torch.long, device=profile.device)
            with get_autocast_context(profile):
                layer_kvs = encoder(key_embs_all[idx_t], val_embs_all[idx_t])
                kb_ctx = ActiveKBContext(
                    layer_kvs=layer_kvs,
                    kb_scale_factor=kb_cfg.kb_scale_factor,
                    dynamic_sparsify=False,
                )
                with active_kb_context(wrappers, kb_ctx):
                    out = model(input_ids=full_ids, labels=labels, use_cache=False)
                loss = out.loss / grad_accum
            loss.backward()
            accum_loss += float(out.loss.item())

            if (i + 1) % grad_accum == 0 or (i + 1) == len(train_qas):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                history.append({"step": step, "epoch": ep + 1, "loss": round(accum_loss / grad_accum, 4)})
                accum_loss = 0.0

    # Save lightweight adapter checkpoint (never save frozen base weights!)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    kb_cfg.save(checkpoint_dir / "kb_config.json")
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "q_proj_new": {
                idx: w.q_proj_new.state_dict()
                for idx, w in wrappers.items()
                if w.q_proj_new is not None
            },
        },
        checkpoint_dir / "plato_kblam_adapter.pt",
    )

    # Full-KB evaluation
    encoder.eval()
    model.eval()
    with torch.no_grad():
        full_layer_kvs = encoder(key_embs_all, val_embs_all)
    eval_kb_ctx = ActiveKBContext(
        layer_kvs=full_layer_kvs,
        kb_scale_factor=kb_cfg.kb_scale_factor,
        dynamic_sparsify=True,
        top_k_kb=min(20 * slots, len(cards) * slots),
    )

    scores = []
    for qa in tqdm(eval_qas, desc=f"[{arm}] Evaluating on full KB ({len(cards)} cards)"):
        user_prompt, _ = _format_qa_pair(qa.question, "")
        enc = encode_chat_prompt(tok, user_prompt, device=profile.device)
        with torch.no_grad(), active_kb_context(wrappers, eval_kb_ctx):
            gen = model.generate(
                **enc,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=stop_ids,
            )
        pred = tok.decode(gen[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        scores.append(score_single_qa(qa, pred))

    # Catastrophic forgetting audit (KB inactive -> guaranteed bit-exact 0.0% forgetting!)
    anchor_acc_after = evaluate_forgetting_anchors(model, tok)
    del model, encoder
    empty_device_cache(profile.device_type)
    return {
        "trainable_params": n_trainable,
        "kb_layer_indices": layer_indices,
        "slots_per_fact": slots,
        "train_history": history,
        "metrics": aggregate_qa_scores(scores),
        "established_anchor_acc_after": anchor_acc_after,
    }


def run_stage3(
    arm: ArmType,
    student_id: str = DEFAULT_STUDENT_ID,
    stage1_artifacts: str | Path = "artifacts/stage1",
    fda_json: str | Path = DEFAULT_FDA_JSON,
    output_dir: str | Path = "results/stage3_train",
    checkpoint_dir: str | Path = "artifacts/checkpoints",
    donor_layer: int = 24,
    student_layer: int = 8,
    pca_dim: int = 256,
    dense_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    kb_train_context_size: int = 32,
    epochs: int = 4,
    lr: float = 2e-4,
    grad_accum: Optional[int] = None,
    device_pref: str = "auto",
    seed: int = 42,
    hf_token: Optional[str] = None,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    profile = resolve_runtime(device_pref)  # type: ignore[arg-type]
    ga = grad_accum or profile.recommended_grad_accum
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(checkpoint_dir) / arm

    bench = build_medevolve_benchmark(fda_json, seed=seed)
    cards = bench["cards"]
    all_qas = bench["qas"]
    # Hold out ALL B3 indirect clinical vignettes strictly for zero-shot generalization testing!
    train_qas = [q for q in all_qas if q.bucket != "B3_vignette"]
    eval_qas = all_qas

    print(
        f"[Stage 3 | {arm}] Hardware={profile.hardware_name} | dtype={profile.model_dtype} | "
        f"train_qas={len(train_qas)} (B3 vignettes strictly held out!) | eval_qas={len(eval_qas)}"
    )

    if arm == "lora":
        res = _train_lora_arm(
            student_id,
            train_qas,
            eval_qas,
            profile,
            epochs=epochs,
            lr=lr,
            grad_accum=ga,
            checkpoint_dir=ckpt_dir,
            hf_token=hf_token,
            seed=seed,
        )
    else:
        res = _train_kblam_arm(
            arm,
            student_id,
            cards,
            train_qas,
            eval_qas,
            Path(stage1_artifacts),
            profile,
            donor_layer=donor_layer,
            student_layer=student_layer,
            pca_dim=pca_dim,
            dense_model=dense_model,
            kb_train_context_size=kb_train_context_size,
            epochs=epochs,
            lr=lr,
            grad_accum=ga,
            checkpoint_dir=ckpt_dir,
            hf_token=hf_token,
        )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "arm": arm,
        "student_id": student_id,
        "hardware": profile.hardware_name,
        "epochs": epochs,
        "lr": lr,
        "grad_accum": ga,
        **res,
    }
    (out_dir / f"{arm}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Stage 3 | {arm}] Saved -> {out_dir / f'{arm}_summary.json'}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3: Controlled Mixed-Precision Training (Arms 2-5)")
    p.add_argument("--arm", required=True, choices=["lora", "classic_kblam", "plato_kblam_1", "plato_kblam_4"])
    p.add_argument("--student-id", default=DEFAULT_STUDENT_ID)
    p.add_argument("--stage1-artifacts", default="artifacts/stage1")
    p.add_argument("--fda-json", default=str(DEFAULT_FDA_JSON))
    p.add_argument("--output-dir", default="results/stage3_train")
    p.add_argument("--checkpoint-dir", default="artifacts/checkpoints")
    p.add_argument("--donor-layer", type=int, default=24)
    p.add_argument("--student-layer", type=int, default=8)
    p.add_argument("--pca-dim", type=int, default=256)
    p.add_argument("--dense-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--kb-train-context-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_stage3(
        arm=args.arm,
        student_id=args.student_id,
        stage1_artifacts=args.stage1_artifacts,
        fda_json=args.fda_json,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        donor_layer=args.donor_layer,
        student_layer=args.student_layer,
        pca_dim=args.pca_dim,
        dense_model=args.dense_model,
        kb_train_context_size=args.kb_train_context_size,
        epochs=args.epochs,
        lr=args.lr,
        grad_accum=args.grad_accum,
        device_pref=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
