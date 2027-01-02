from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from eval_dl2 import (
    evaluate_predictions_with_slices,
    load_embs_npz,
    write_pencarian_csv,
)
from labels import load_csr_relevance, save_embs_npz
from neg_aug import augment_neg_query, parse_train_negations
from pos_aug import augment_pos_query
from text_model import DL2TextEncoder


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_dir(path_str: str, expected_name: str) -> Path:
    p = Path(path_str).resolve()
    return p if p.name == expected_name else p / expected_name


def l2_norm_torch(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    norms = torch.linalg.norm(x, dim=1, keepdim=True)
    safe = torch.where(norms > eps, norms, torch.ones_like(norms))
    return x / safe


def tokenize_all(tokenizer, texts: list[str], max_len: int, chunk_size: int = 50000) -> list[list[int]]:
    out: list[list[int]] = []
    t0 = time.time()
    for i in range(0, len(texts), chunk_size):
        enc = tokenizer(
            texts[i : i + chunk_size],
            add_special_tokens=True,
            truncation=True,
            max_length=max_len,
            padding=False,
        )
        out.extend(enc["input_ids"])
    print(f"  Tokenized {len(out):,} teks dalam {time.time() - t0:.1f}s (max_len={max_len})")
    return out


def compute_loss(
    sims: torch.Tensor,
    pos_rows: torch.Tensor,
    pos_cols: torch.Tensor,
    pos_counts: torch.Tensor,
    loss_type: str,
    logit_bias: torch.Tensor,
) -> torch.Tensor:
    """Loss full-gallery FP32. sims: (B, N_gallery)."""
    bsz, n_gal = sims.shape
    pos_scores = sims[pos_rows, pos_cols]

    if loss_type == "listnet":
        # Mean-positive softmax CE: semua positif (termasuk dua cabang 'atau') mendapat bobot merata
        lse_all = torch.logsumexp(sims, dim=1)
        pos_sum = torch.zeros(bsz, device=sims.device, dtype=torch.float32)
        pos_sum.scatter_add_(0, pos_rows, pos_scores)
        pos_mean = pos_sum / pos_counts.clamp(min=1.0)
        return (lse_all - pos_mean).mean()

    if loss_type == "mp_nce":
        # Sum-positive InfoNCE: logsumexp positif di numerator, seluruh galeri di denominator
        lse_all = torch.logsumexp(sims, dim=1)
        row_max = torch.full((bsz,), float("-inf"), device=sims.device, dtype=torch.float32)
        row_max.scatter_reduce_(0, pos_rows, pos_scores, reduce="amax", include_self=True)
        row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
        sum_exp = torch.zeros(bsz, device=sims.device, dtype=torch.float32)
        sum_exp.scatter_add_(0, pos_rows, torch.exp(pos_scores - row_max[pos_rows]))
        lse_pos = row_max + torch.log(sum_exp.clamp(min=1e-12))
        return (lse_all - lse_pos).mean()

    if loss_type == "bce":
        # Balanced pairwise BCE terhadap seluruh galeri
        s_b = sims + logit_bias
        p_s = s_b[pos_rows, pos_cols]
        pos_sum = torch.zeros(bsz, device=sims.device, dtype=torch.float32)
        pos_sum.scatter_add_(0, pos_rows, F.softplus(-p_s))
        pos_loss = pos_sum / pos_counts.clamp(min=1.0)

        pos_neg_sp = torch.zeros(bsz, device=sims.device, dtype=torch.float32)
        pos_neg_sp.scatter_add_(0, pos_rows, F.softplus(p_s))
        neg_sum = F.softplus(s_b).sum(dim=1) - pos_neg_sp
        neg_loss = neg_sum / (float(n_gal) - pos_counts).clamp(min=1.0)
        return 0.5 * (pos_loss + neg_loss).mean()

    raise ValueError(f"loss_type tidak dikenali: {loss_type}")


@torch.no_grad()
def encode_queries(
    model: DL2TextEncoder,
    toks: list[list[int]],
    pad_token_id: int,
    device: torch.device,
    batch_size: int,
    use_amp: bool,
) -> np.ndarray:
    model.eval()
    n = len(toks)
    # Urutkan berdasarkan panjang agar padding minimal & inferensi lebih cepat
    order = sorted(range(n), key=lambda i: len(toks[i]))
    out = np.empty((n, model.out_dim), dtype=np.float32)

    for start in range(0, n, batch_size):
        idxs = order[start : start + batch_size]
        max_l = max(len(toks[i]) for i in idxs)
        bsz = len(idxs)
        inp = np.full((bsz, max_l), pad_token_id, dtype=np.int64)
        msk = np.zeros((bsz, max_l), dtype=np.int64)
        for r, q_idx in enumerate(idxs):
            seq = toks[q_idx]
            inp[r, : len(seq)] = seq
            msk[r, : len(seq)] = 1

        inp_t = torch.from_numpy(inp).to(device, non_blocking=True)
        msk_t = torch.from_numpy(msk).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            vec = model(inp_t, msk_t)
        out[idxs] = vec.float().cpu().numpy()

    if np.isnan(out).any() or np.isinf(out).any():
        raise ValueError("Ditemukan NaN/Inf pada query embeddings!")
    return out


@torch.no_grad()
def retrieve_top_k_gpu(
    q_ids: list[str],
    q_embs_np: np.ndarray,
    g_ids: list[str],
    g_norm_t_gpu: torch.Tensor,
    device: torch.device,
    k: int = 10,
    batch_size: int = 1024,
) -> dict[str, list[str]]:
    preds: dict[str, list[str]] = {}
    q_t_all = torch.from_numpy(q_embs_np).to(device, dtype=torch.float32)
    q_norm_all = l2_norm_torch(q_t_all)
    for start in range(0, len(q_ids), batch_size):
        end = min(start + batch_size, len(q_ids))
        sims = q_norm_all[start:end] @ g_norm_t_gpu
        top_idx = torch.topk(sims, k=k, dim=1, largest=True, sorted=True).indices.cpu().numpy()
        for i, qid in enumerate(q_ids[start:end]):
            preds[qid] = [g_ids[j] for j in top_idx[i]]
    return preds


def build_optimizer(model: DL2TextEncoder, lr_encoder: float, lr_head: float, weight_decay: float):
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "norm.weight", "norm.bias")
    enc_decay, enc_nodecay, head_decay, head_nodecay = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = any(nd in name for nd in no_decay) or name in ("log_scale", "logit_bias")
        if name.startswith("backbone."):
            (enc_nodecay if is_no_decay else enc_decay).append(param)
        else:
            (head_nodecay if is_no_decay else head_decay).append(param)

    return torch.optim.AdamW(
        [
            {"params": enc_decay, "lr": lr_encoder, "weight_decay": weight_decay},
            {"params": enc_nodecay, "lr": lr_encoder, "weight_decay": 0.0},
            {"params": head_decay, "lr": lr_head, "weight_decay": weight_decay},
            {"params": head_nodecay, "lr": lr_head, "weight_decay": 0.0},
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="DL2 Full-Gallery Dual-Encoder Text Trainer")
    parser.add_argument("--dl2-dir", type=str, required=True)
    parser.add_argument("--gallery-dir", type=str, required=True)
    parser.add_argument("--gallery-prefix", type=str, default="gallery_dl2_5attr")
    parser.add_argument("--gallery-suffix", type=str, default="embs", help="'embs' atau 'logits'")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--text-model", type=str, default="indobenchmark/indobert-base-p1")
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "cls_mean"])
    parser.add_argument("--proj-hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--loss", type=str, default="listnet", choices=["listnet", "mp_nce", "bce"])
    parser.add_argument("--init-scale", type=float, default=20.0)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--eval-per-epoch", type=int, default=2, help="Evaluasi val berapa kali per epoch")
    parser.add_argument("--lr-encoder", type=float, default=3e-5)
    parser.add_argument("--lr-head", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-queries", type=int, default=0, help="0=penuh 450k, >0 untuk uji cepat")
    parser.add_argument("--neg-aug-prob", type=float, default=0.0, help="Probabilitas parafrase negasi on-the-fly per epoch")
    parser.add_argument("--neg-aug-seed", type=int, default=100)
    parser.add_argument("--pos-aug-prob", type=float, default=0.0, help="Probabilitas parafrase klausa positif on-the-fly per epoch")
    parser.add_argument("--pos-aug-seed", type=int, default=200)
    parser.add_argument("--write-submission", action="store_true")
    parser.add_argument("--submission-path", type=str, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    dl2_dir = resolve_dir(args.dl2_dir, "DL2_Mahasiswa")
    gal_dir = Path(args.gallery_dir)
    run_dir = Path(args.out_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== RUN: {args.run_name} | device={device} | loss={args.loss} | model={args.text_model} ===")
    print(
        f"    gallery={args.gallery_prefix}_*_{args.gallery_suffix}.npz | "
        f"bs={args.batch_size} | epochs={args.epochs} | neg_aug={args.neg_aug_prob} | pos_aug={args.pos_aug_prob}"
    )

    # 1. Muat gallery embeddings (hasil Tahap 1)
    g_tr_ids_np, g_tr_embs = load_embs_npz(gal_dir / f"{args.gallery_prefix}_train_{args.gallery_suffix}.npz", "product_ids")
    g_va_ids_np, g_va_embs = load_embs_npz(gal_dir / f"{args.gallery_prefix}_validation_{args.gallery_suffix}.npz", "product_ids")
    g_te_ids_np, g_te_embs = load_embs_npz(gal_dir / f"{args.gallery_prefix}_test_{args.gallery_suffix}.npz", "product_ids")

    g_tr_ids = g_tr_ids_np.tolist()
    g_va_ids = g_va_ids_np.tolist()
    g_te_ids = g_te_ids_np.tolist()
    emb_dim = int(g_tr_embs.shape[1])
    print(f"  Gallery loaded: train={g_tr_embs.shape}, val={g_va_embs.shape}, test={g_te_embs.shape} (D={emb_dim})")

    # Validasi ketat terhadap kandidat split
    gal_val_set = set(pd.read_csv(dl2_dir / "galeri_validation.csv", usecols=["product_id"], dtype=str)["product_id"])
    gal_test_set = set(pd.read_csv(dl2_dir / "kandidat_test.csv", usecols=["product_id"], dtype=str)["product_id"])
    if set(g_va_ids) != gal_val_set:
        raise ValueError("Gallery val tidak cocok dengan galeri_validation.csv")
    if set(g_te_ids) != gal_test_set:
        raise ValueError("Gallery test tidak cocok dengan kandidat_test.csv")

    # Pindahkan gallery train & val (L2-normalized) ke GPU
    use_fp16_matmul = use_amp and (emb_dim > 128)
    g_tr_norm_gpu = l2_norm_torch(torch.from_numpy(g_tr_embs).to(device, dtype=torch.float32))
    g_tr_norm_t_mat = (g_tr_norm_gpu.half() if use_fp16_matmul else g_tr_norm_gpu).T.contiguous()
    del g_tr_norm_gpu, g_tr_embs

    g_va_norm_t_gpu = l2_norm_torch(torch.from_numpy(g_va_embs).to(device, dtype=torch.float32)).T.contiguous()
    g_te_norm_t_gpu = l2_norm_torch(torch.from_numpy(g_te_embs).to(device, dtype=torch.float32)).T.contiguous()
    del g_va_embs, g_te_embs

    # 2. Muat kueri & relevansi CSR
    q_tr_df = pd.read_csv(dl2_dir / "kueri_train.csv", dtype=str, keep_default_na=False)
    q_va_df = pd.read_csv(dl2_dir / "kueri_validation.csv", dtype=str, keep_default_na=False)
    q_te_df = pd.read_csv(dl2_dir / "kueri_test.csv", dtype=str, keep_default_na=False)
    if args.max_train_queries > 0:
        q_tr_df = q_tr_df.iloc[: args.max_train_queries].reset_index(drop=True)

    rel_va_df = pd.read_parquet(dl2_dir / "relevansi_validation.parquet")
    rel_va_dict = {str(q): set(pids) for q, pids in zip(rel_va_df["query_id"], rel_va_df["product_ids"])}

    q_tr_ids = q_tr_df["query_id"].tolist()
    q_va_ids = q_va_df["query_id"].tolist()
    q_te_ids = q_te_df["query_id"].tolist()

    pid_to_idx = {pid: i for i, pid in enumerate(g_tr_ids)}
    t_csr = time.time()
    indptr, indices = load_csr_relevance(dl2_dir / "relevansi_train.parquet", q_tr_ids, pid_to_idx, batch_size=10000)
    print(f"  CSR loaded: {len(q_tr_ids):,} queries, {len(indices):,} pairs ({time.time() - t_csr:.1f}s)")

    # 3. Tokenisasi sekali di awal
    tokenizer = AutoTokenizer.from_pretrained(args.text_model, use_fast=True)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    tr_texts = q_tr_df["text"].tolist()
    base_tr_toks = tokenize_all(tokenizer, tr_texts, args.max_len)
    tr_toks = list(base_tr_toks)
    va_toks = tokenize_all(tokenizer, q_va_df["text"].tolist(), args.max_len)
    te_toks = tokenize_all(tokenizer, q_te_df["text"].tolist(), args.max_len)

    parsed_tr_negs: dict[int, tuple[str, str]] = {}
    orig_neg_affixes: dict[int, tuple[str, str]] = {}
    if args.neg_aug_prob > 0.0 or args.pos_aug_prob > 0.0:
        parsed_tr_negs = parse_train_negations(tr_texts)
        for q_idx, (m_orig, _) in parsed_tr_negs.items():
            orig_s = tr_texts[q_idx].strip()
            if orig_s.endswith(m_orig):
                orig_neg_affixes[q_idx] = (orig_s[: -len(m_orig)], "")
            elif orig_s.startswith(m_orig):
                orig_neg_affixes[q_idx] = ("", orig_s[len(m_orig) :])
        print(
            f"  Aug parser: ter-parse {len(parsed_tr_negs):,} / {len(tr_texts):,} kueri negasi "
            f"(affixes={len(orig_neg_affixes):,})"
        )

    def collate_fn(idxs: list[int]):
        bsz = len(idxs)
        max_l = max(len(tr_toks[i]) for i in idxs)
        inp = np.full((bsz, max_l), pad_token_id, dtype=np.int64)
        msk = np.zeros((bsz, max_l), dtype=np.int64)
        pos_rows_list = []
        pos_cols_list = []
        pos_counts = np.zeros(bsz, dtype=np.float32)
        for r, q_idx in enumerate(idxs):
            seq = tr_toks[q_idx]
            inp[r, : len(seq)] = seq
            msk[r, : len(seq)] = 1
            st, en = indptr[q_idx], indptr[q_idx + 1]
            cols = indices[st:en]
            pos_cols_list.append(cols)
            pos_rows_list.append(np.full(len(cols), r, dtype=np.int64))
            pos_counts[r] = float(len(cols))
        return (
            torch.from_numpy(inp),
            torch.from_numpy(msk),
            torch.from_numpy(np.concatenate(pos_rows_list)),
            torch.from_numpy(np.concatenate(pos_cols_list).astype(np.int64)),
            torch.from_numpy(pos_counts),
        )

    tr_loader = DataLoader(
        list(range(len(q_tr_ids))),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
        drop_last=False,
    )

    # 4. Inisialisasi model, optimizer, scheduler
    model = DL2TextEncoder(
        model_name=args.text_model,
        out_dim=emb_dim,
        proj_hidden_dim=args.proj_hidden_dim,
        pooling=args.pooling,
        dropout=args.dropout,
        init_scale=args.init_scale,
    ).to(device)
    optimizer = build_optimizer(model, args.lr_encoder, args.lr_head, args.weight_decay)

    steps_per_epoch = len(tr_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(int(0.05 * total_steps), 1)
    eval_interval = max(steps_per_epoch // max(args.eval_per_epoch, 1), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(0.05, 0.5 * (1.0 + np.cos(np.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: list[dict] = []
    best_ndcg = -1.0
    best_ckpt = run_dir / "best_model.pt"
    global_step = 0
    t_start = time.time()

    def run_val_eval(epoch_idx: int, step_in_epoch: int, avg_loss: float) -> float:
        t_ev = time.time()
        q_va_embs = encode_queries(model, va_toks, pad_token_id, device, args.eval_batch_size, use_amp)
        preds = retrieve_top_k_gpu(q_va_ids, q_va_embs, g_va_ids, g_va_norm_t_gpu, device, k=10)
        res = evaluate_predictions_with_slices(preds, rel_va_dict, queries_df=q_va_df, k=10)
        ov = res["overall"]
        ndcg = float(ov["ndcg@10"])
        scale_val = float(model.get_scale().item())
        rec = {
            "epoch": epoch_idx,
            "step_in_epoch": step_in_epoch,
            "global_step": global_step,
            "train_loss": round(avg_loss, 5),
            "logit_scale": round(scale_val, 3),
            "eval_time_s": round(time.time() - t_ev, 1),
            "elapsed_total_s": round(time.time() - t_start, 1),
            "overall": ov,
            "rel_eq_2": res["rel_eq_2"],
            "rel_3_to_9": res["rel_3_to_9"],
            "rel_ge_10": res["rel_ge_10"],
            "slice_neg_clause": res["slice_neg_clause"],
            "slice_no_neg_clause": res["slice_no_neg_clause"],
            "slice_has_or": res["slice_has_or"],
        }
        history.append(rec)
        print(
            f"  [VAL E{epoch_idx} step {step_in_epoch}/{steps_per_epoch}] "
            f"NDCG@10={ndcg:.5f} | MRR@10={ov['mrr@10']:.5f} | Rec@10={ov['recall@10']:.5f} | "
            f"Hit@10={ov['hit_rate@10']:.5f} | neg={res['slice_neg_clause']['ndcg@10']:.5f} | "
            f"or={res['slice_has_or']['ndcg@10']:.5f} | eq2={res['rel_eq_2']['ndcg@10']:.5f} | "
            f"scale={scale_val:.2f} ({rec['eval_time_s']}s)"
        )
        nonlocal best_ndcg
        if ndcg > best_ndcg:
            best_ndcg = ndcg
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "emb_dim": emb_dim,
                    "best_ndcg@10": best_ndcg,
                    "best_epoch": epoch_idx,
                    "best_global_step": global_step,
                    "best_val_metrics": res,
                },
                best_ckpt,
            )
            print(f"    *** Saved BEST model -> {best_ckpt} (NDCG@10={best_ndcg:.5f})")
        model.train()
        return ndcg

    # 5. Loop training
    for epoch in range(1, args.epochs + 1):
        if args.neg_aug_prob > 0.0 or args.pos_aug_prob > 0.0:
            t_aug = time.time()
            rng_neg = random.Random(args.neg_aug_seed + epoch)
            rng_pos = random.Random(args.pos_aug_seed + epoch)
            aug_idxs: list[int] = []
            aug_texts: list[str] = []
            n_pos_aug = 0
            n_neg_aug = 0
            for q_idx in range(len(tr_texts)):
                if q_idx in parsed_tr_negs:
                    m_orig, x_txt = parsed_tr_negs[q_idx]
                    do_pos = (args.pos_aug_prob > 0.0) and (rng_pos.random() < args.pos_aug_prob)
                    do_neg = (args.neg_aug_prob > 0.0) and (rng_neg.random() < args.neg_aug_prob)
                    if not do_pos and not do_neg:
                        tr_toks[q_idx] = base_tr_toks[q_idx]
                        continue
                    m_use = augment_pos_query(m_orig, rng_pos) if do_pos else m_orig
                    if do_pos:
                        n_pos_aug += 1
                    if do_neg:
                        final_t = augment_neg_query(m_use, x_txt, rng_neg)
                        n_neg_aug += 1
                    elif q_idx in orig_neg_affixes:
                        pre, suf = orig_neg_affixes[q_idx]
                        final_t = f"{pre}{m_use}{suf}"
                    else:
                        tr_toks[q_idx] = base_tr_toks[q_idx]
                        continue
                    aug_idxs.append(q_idx)
                    aug_texts.append(final_t)
                else:
                    do_pos = (args.pos_aug_prob > 0.0) and (rng_pos.random() < args.pos_aug_prob)
                    if not do_pos:
                        tr_toks[q_idx] = base_tr_toks[q_idx]
                        continue
                    aug_idxs.append(q_idx)
                    aug_texts.append(augment_pos_query(tr_texts[q_idx], rng_pos))
                    n_pos_aug += 1

            if aug_texts:
                new_toks = tokenize_all(tokenizer, aug_texts, args.max_len)
                for q_idx, seq in zip(aug_idxs, new_toks):
                    tr_toks[q_idx] = seq
                max_seen = max((len(s) for s in new_toks), default=0)
                print(
                    f"  [SymAug E{epoch}] pos_aug={n_pos_aug:,} | neg_aug={n_neg_aug:,} | "
                    f"re-tok={len(aug_idxs):,} (max_tok={max_seen}, {time.time() - t_aug:.1f}s)"
                )
                if epoch == 1:
                    for sample_t in aug_texts[:5]:
                        print(f"    contoh: {sample_t}")

        model.train()
        running_loss = 0.0
        t_ep = time.time()
        for step, (inp, msk, pos_rows, pos_cols, pos_counts) in enumerate(tr_loader, 1):
            inp = inp.to(device, non_blocking=True)
            msk = msk.to(device, non_blocking=True)
            pos_rows = pos_rows.to(device, non_blocking=True)
            pos_cols = pos_cols.to(device, non_blocking=True)
            pos_counts = pos_counts.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                q_vec = model(inp, msk)

            # Cosine similarity & loss selalu dihitung aman dalam FP32
            q_norm = l2_norm_torch(q_vec.float())
            if use_fp16_matmul:
                cos_sims = (q_norm.half() @ g_tr_norm_t_mat).float()
            else:
                cos_sims = q_norm @ g_tr_norm_t_mat
            sims = cos_sims * model.get_scale()

            loss = compute_loss(sims, pos_rows, pos_cols, pos_counts, args.loss, model.logit_bias)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            global_step += 1
            running_loss += float(loss.item())

            if step % 250 == 0 or step == steps_per_epoch:
                print(
                    f"  Epoch {epoch}/{args.epochs} | step {step}/{steps_per_epoch} | "
                    f"loss={running_loss / step:.4f} | scale={model.get_scale().item():.2f} ({time.time() - t_ep:.1f}s)"
                )

            if (step % eval_interval == 0) or (step == steps_per_epoch):
                run_val_eval(epoch, step, running_loss / step)

    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # 6. Muat model terbaik & ekspor embedding val + test sesuai kontrak retrieval.py Cheyza
    print(f"=== Final Export dari {best_ckpt} ===")
    ckpt = torch.load(str(best_ckpt), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    q_va_embs = encode_queries(model, va_toks, pad_token_id, device, args.eval_batch_size, use_amp)
    va_preds = retrieve_top_k_gpu(q_va_ids, q_va_embs, g_va_ids, g_va_norm_t_gpu, device, k=10)
    full_val = evaluate_predictions_with_slices(va_preds, rel_va_dict, queries_df=q_va_df, k=10)
    full_val["_meta"] = {
        "run_name": args.run_name,
        "text_model": args.text_model,
        "loss": args.loss,
        "gallery_prefix": args.gallery_prefix,
        "gallery_suffix": args.gallery_suffix,
        "emb_dim": emb_dim,
        "best_epoch": ckpt["best_epoch"],
        "best_global_step": ckpt["best_global_step"],
        "logit_scale": round(float(model.get_scale().item()), 4),
        "neg_aug_prob": args.neg_aug_prob,
        "neg_aug_seed": args.neg_aug_seed,
        "pos_aug_prob": args.pos_aug_prob,
        "pos_aug_seed": args.pos_aug_seed,
    }
    (run_dir / "val_eval_summary.json").write_text(json.dumps(full_val, indent=2), encoding="utf-8")
    save_embs_npz(run_dir / "query_validation_embs.npz", "query_ids", q_va_ids, q_va_embs)
    print("  [FINAL VAL]", json.dumps(full_val, indent=2))

    q_te_embs = encode_queries(model, te_toks, pad_token_id, device, args.eval_batch_size, use_amp)
    save_embs_npz(run_dir / "query_test_embs.npz", "query_ids", q_te_ids, q_te_embs)
    print(f"  Tersimpan query_validation_embs.npz & query_test_embs.npz di {run_dir}")

    if args.write_submission:
        te_preds = retrieve_top_k_gpu(q_te_ids, q_te_embs, g_te_ids, g_te_norm_t_gpu, device, k=10)
        sub_path = Path(args.submission_path) if args.submission_path else (run_dir / "pencarian.csv")
        n_rows = write_pencarian_csv(
            preds_by_query=te_preds,
            template_path=dl2_dir / "template_pencarian.csv",
            candidate_set=gal_test_set,
            out_path=sub_path,
            k=10,
        )
        print(f"  Tersimpan {sub_path} ({n_rows:,} baris)")


if __name__ == "__main__":
    main()