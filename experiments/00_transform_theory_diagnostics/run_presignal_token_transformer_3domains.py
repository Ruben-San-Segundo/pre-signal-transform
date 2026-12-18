"""
Pre-Signal Discrete Token Transformer (V = 256, V = 1024) vs. Continuous Pre-Signal Transformer
Across All 3 Domains (GPU-accelerated PyTorch):
  1. Speech Deepfake (FoR-norm official, 16 kHz, 4000 train -> 1000 val / 2000 test)
  2. Parkinson Daphnet FoG (64 Hz, strict LOSO 8 patients)
  3. Gait Biometrics (WISDM-19 Walking Watch, 51 subjects, 20 Hz, 5-fold contiguous CV)

Tests Prof. San Segundo's Discrete Pre-Signal Tokenizer + Transformer hypothesis (zero leakage):
  1. Apply Global Pre-Signal Operator P = T_{gamma,alpha,beta}(x).
  2. Extract ordered temporal sequence of dense micro-windows o_1, ..., o_T in R^{14}.
  3. Quantize strictly on train via MiniBatchKMeans (V = 256 and V = 1024 clusters) into token
     sequences z_1, ..., z_T in {0, ..., V-1}.
  4. Feed sequence to a compact 2-layer Transformer Encoder (sinusoidal positional encoding +
     attention pooling + cosine LR + weight decay + label smoothing):
       - TokenTrans_V256:  Discrete tokens (V = 256, centroid-initialized embeddings)
       - TokenTrans_V1024: Discrete tokens (V = 1024, centroid-initialized embeddings)
       - ContTrans_Seq:    Same Transformer on continuous micro-windows (measures quantization gap)
  5. Compares directly against MFCC + Delta + Delta-Delta, PreSignal_orig, and 50/50 Fusions.

License: Apache 2.0
"""

import json
import math
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "02_gait_biometrics"))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "03_parkinson_motor"))

from presignal import evaluate_multiclass, wald_ci_95
from run_ablation_vs_raw import bin_metrics, load_fornorm_subset
from run_bomw_clustering_3domains import extract_dense_microwindows
from run_daphnet_fog_loso import load_daphnet_fog, smooth_session_scores
from run_gait_sota_clean import load_wisdm19_10s, make_contiguous_block_folds
from run_presignal_vs_mfcc import extract_mfcc_delta_inertial, extract_mfcc_delta_speech
from run_transform_diagnostics import fit_eps_abs
from run_wide_parameter_sweeps import extract_clean_features

RESULTS_DIR = os.path.join(REPO_ROOT, "results")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sinusoidal_pe(max_len: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)  # (1, max_len, d_model)


class PreSignalTokenTransformer(nn.Module):
    """
    Compact Transformer Encoder over a temporal sequence of Pre-Signal tokens (or continuous micro-windows).
    Supports single-channel (Speech: C=1, T=120) and multi-channel (Inertial: C=4 or 12, T=32).
    """
    def __init__(
        self,
        n_channels: int,
        seq_len: int,
        n_classes: int,
        vocab_size: int | None = 256,
        in_dim: int = 14,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.25,
        init_centroids: np.ndarray | None = None,
    ):
        super().__init__()
        self.discrete = vocab_size is not None
        self.n_channels = n_channels
        if self.discrete:
            # Shared token embedding across channels + learned channel embedding
            d_tok = max(24, d_model // min(n_channels, 4))
            self.tok_emb = nn.Embedding(vocab_size, d_tok)
            if init_centroids is not None:
                # Geometric initialization from train K-Means centroids (prevents rare-token collapse at V=1024!)
                with torch.no_grad():
                    c_t = torch.tensor(init_centroids, dtype=torch.float32)  # (V, in_dim)
                    proj = torch.randn(in_dim, d_tok) / math.sqrt(in_dim)
                    self.tok_emb.weight.copy_(c_t @ proj)
            self.in_proj = nn.Sequential(
                nn.Linear(n_channels * d_tok, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            self.in_proj = nn.Sequential(
                nn.Linear(n_channels * in_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        self.register_buffer("pe", _sinusoidal_pe(seq_len + 4, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        # Learnable attention pooling over time steps
        self.attn_pool = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Discrete: x is LongTensor (B, T, C); Continuous: x is FloatTensor (B, T, C*D)
        if self.discrete:
            emb = self.tok_emb(x)  # (B, T, C, d_tok)
            B, T, C, dt = emb.shape
            h = self.in_proj(emb.reshape(B, T, C * dt))
        else:
            h = self.in_proj(x)
        h = h + self.pe[:, : h.size(1), :]
        h = self.norm(self.encoder(h))
        w = torch.softmax(self.attn_pool(h), dim=1)  # (B, T, 1)
        pooled = torch.sum(h * w, dim=1)             # (B, d_model)
        return self.head(pooled)


def tokenize_sequences(
    desc_tr: np.ndarray,
    desc_eval_list: list[np.ndarray],
    vocab_size: int,
    seed: int = 42,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray, list[np.ndarray]]:
    """
    Zero-leakage discrete tokenization of Pre-Signal micro-window sequences:
      desc shape: (M, C, T, D)
      1. Standardize across train micro-windows.
      2. Fit ONE shared MiniBatchKMeans(n_clusters=vocab_size) strictly on train.
      3. Assign every (t, c) micro-window to its nearest cluster token ID in {0..V-1}.
    Returns:
      tok_tr: (M_tr, T, C) int64
      tok_evs: list of (M_ev, T, C) int64
      centroids: (V, D) float32
      cont_tr: (M_tr, T, C*D) float32
      cont_evs: list of (M_ev, T, C*D) float32
    """
    M_tr, C, T, D = desc_tr.shape
    X_pool = desc_tr.reshape(-1, D).astype(np.float32)
    mu = np.mean(X_pool, axis=0, keepdims=True)
    sd = np.std(X_pool, axis=0, keepdims=True) + 1e-6

    if len(X_pool) > 80000:
        rng = np.random.default_rng(seed + vocab_size)
        idx = rng.choice(len(X_pool), size=80000, replace=False)
        X_fit = (X_pool[idx] - mu) / sd
    else:
        X_fit = (X_pool - mu) / sd

    km = MiniBatchKMeans(
        n_clusters=vocab_size,
        random_state=seed + vocab_size,
        batch_size=4096,
        n_init=3,
        max_iter=100,
    )
    km.fit(X_fit)
    centers = km.cluster_centers_.astype(np.float32)  # (V, D)
    b2 = np.sum(centers * centers, axis=1, keepdims=True).T  # (1, V)

    def _encode(desc_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        M_cur = desc_arr.shape[0]
        # Transpose to (M, T, C, D)
        arr = np.transpose(desc_arr, (0, 2, 1, 3)).astype(np.float32)
        arr_n = (arr - mu[None, None, :, :]) / sd[None, None, :, :]
        cont = arr_n.reshape(M_cur, T, C * D)
        toks = np.empty((M_cur, T, C), dtype=np.int64)
        chunk = 128
        for s0 in range(0, M_cur, chunk):
            s1 = min(M_cur, s0 + chunk)
            pts = arr_n[s0:s1].reshape(-1, D)
            a2 = np.sum(pts * pts, axis=1, keepdims=True)
            d2 = a2 + b2 - 2.0 * (pts @ centers.T)
            toks[s0:s1] = np.argmin(d2, axis=1).reshape(s1 - s0, T, C)
        return toks, cont

    tok_tr, cont_tr = _encode(desc_tr)
    tok_evs, cont_evs = [], []
    for d_ev in desc_eval_list:
        tk, ct = _encode(d_ev)
        tok_evs.append(tk); cont_evs.append(ct)
    return tok_tr, tok_evs, centers, cont_tr, cont_evs


def train_and_predict_transformer(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_eval_list: list[np.ndarray],
    n_channels: int,
    seq_len: int,
    n_classes: int,
    vocab_size: int | None,
    init_centroids: np.ndarray | None = None,
    epochs: int = 28,
    batch_size: int = 64,
    lr: float = 1.2e-3,
    class_weight: np.ndarray | None = None,
    seed: int = 42,
) -> list[np.ndarray]:
    set_seed(seed)
    model = PreSignalTokenTransformer(
        n_channels=n_channels,
        seq_len=seq_len,
        n_classes=n_classes,
        vocab_size=vocab_size,
        in_dim=14,
        d_model=96,
        nhead=4,
        num_layers=2,
        dropout=0.25,
        init_centroids=init_centroids,
    ).to(DEVICE)

    x_t = torch.tensor(X_tr, dtype=torch.long if vocab_size is not None else torch.float32)
    y_t = torch.tensor(y_tr, dtype=torch.long)
    loader = DataLoader(TensorDataset(x_t, y_t), batch_size=batch_size, shuffle=True, drop_last=False)

    w_t = torch.tensor(class_weight, dtype=torch.float32, device=DEVICE) if class_weight is not None else None
    criterion = nn.CrossEntropyLoss(weight=w_t, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            # Mild token/feature dropout augmentation for regularization
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for X_ev in X_eval_list:
            xe = torch.tensor(X_ev, dtype=torch.long if vocab_size is not None else torch.float32)
            out_chunks = []
            for s0 in range(0, len(xe), 256):
                xb = xe[s0 : s0 + 256].to(DEVICE)
                p = torch.softmax(model(xb), dim=1).cpu().numpy()
                out_chunks.append(p)
            preds.append(np.vstack(out_chunks))
    return preds


def main():
    t0 = time.perf_counter()
    print(f"[INFO] PyTorch {torch.__version__} | Device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""), flush=True)
    results = {}

    # =========================================================================
    # 1. SPEECH DEEPFAKE (FoR-norm, 16 kHz, 4000 train -> 1000 val / 2000 test)
    # =========================================================================
    print("\n=== 1. SPEECH DEEPFAKE (FoR-norm, 4000 train -> 2000 test) ===", flush=True)
    ts = time.perf_counter()
    W_tr, y_tr = load_fornorm_subset("training", 2000)
    W_va, y_va = load_fornorm_subset("validation", 500)
    W_te, y_te = load_fornorm_subset("testing", 1000)
    eps_s = np.percentile(np.max(np.abs(np.fft.rfft(W_tr - np.mean(W_tr, axis=1, keepdims=True), axis=1)), axis=1, keepdims=True), 25.0, axis=0, keepdims=True) * 0.1 + 1e-5

    d_tr = extract_dense_microwindows(W_tr, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, k_dense=120, n_dct=12)
    d_va = extract_dense_microwindows(W_va, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, k_dense=120, n_dct=12)
    d_te = extract_dense_microwindows(W_te, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, k_dense=120, n_dct=12)

    Xm_tr, Xm_va, Xm_te = extract_mfcc_delta_speech(W_tr, 16000.0), extract_mfcc_delta_speech(W_va, 16000.0), extract_mfcc_delta_speech(W_te, 16000.0)
    Xp_tr = extract_clean_features(W_tr, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)
    Xp_va = extract_clean_features(W_va, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)
    Xp_te = extract_clean_features(W_te, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)

    res_s, probs_s = {}, {}
    for name, Xtr, Xva, Xte in [("MFCC_d_dd", Xm_tr, Xm_va, Xm_te), ("PreSignal_orig", Xp_tr, Xp_va, Xp_te)]:
        rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=6).fit(Xtr, y_tr)
        pv, pt = rf.predict_proba(Xva)[:, 1], rf.predict_proba(Xte)[:, 1]
        probs_s[name] = (pv, pt)
        mv, mt = bin_metrics(y_va, pv), bin_metrics(y_te, pt)
        mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
        res_s[name] = {"val": mv, "test": mt}
        print(f"  {name:<26} | Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:.1f}%", flush=True)

    cont_tr_s, cont_va_s, cont_te_s = None, None, None
    for V in (256, 1024):
        tk_tr, [tk_va, tk_te], cents, ct_tr, [ct_va, ct_te] = tokenize_sequences(d_tr, [d_va, d_te], vocab_size=V)
        if cont_tr_s is None:
            cont_tr_s, cont_va_s, cont_te_s = ct_tr, ct_va, ct_te
        [pv_p, pt_p] = train_and_predict_transformer(
            tk_tr, y_tr, [tk_va, tk_te], n_channels=1, seq_len=120, n_classes=2,
            vocab_size=V, init_centroids=cents, epochs=26, batch_size=64, lr=1.2e-3,
        )
        tag = f"TokenTrans_V{V}"
        probs_s[tag] = (pv_p[:, 1], pt_p[:, 1])
        mv, mt = bin_metrics(y_va, pv_p[:, 1]), bin_metrics(y_te, pt_p[:, 1])
        mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
        res_s[tag] = {"val": mv, "test": mt}
        print(f"  {tag:<26} | Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:.1f}%", flush=True)

    [pv_c, pt_c] = train_and_predict_transformer(
        cont_tr_s, y_tr, [cont_va_s, cont_te_s], n_channels=1, seq_len=120, n_classes=2,
        vocab_size=None, epochs=26, batch_size=64, lr=1.2e-3,
    )
    probs_s["ContTrans_Seq"] = (pv_c[:, 1], pt_c[:, 1])
    mv, mt = bin_metrics(y_va, pv_c[:, 1]), bin_metrics(y_te, pt_c[:, 1])
    mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
    res_s["ContTrans_Seq"] = {"val": mv, "test": mt}
    print(f"  {'ContTrans_Seq':<26} | Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:.1f}%", flush=True)

    for fname, a, b in [
        ("Fusion Tok1024+Orig",   "TokenTrans_V1024", "PreSignal_orig"),
        ("Fusion Tok1024+MFCC",   "TokenTrans_V1024", "MFCC_d_dd"),
        ("Fusion ContTrans+Orig", "ContTrans_Seq",    "PreSignal_orig"),
        ("Fusion Orig+MFCC",      "PreSignal_orig",   "MFCC_d_dd"),
        ("Fusion All3 (T1024)",   "TokenTrans_V1024", "ALL3"),
    ]:
        if b == "ALL3":
            pv = (probs_s[a][0] + probs_s["PreSignal_orig"][0] + probs_s["MFCC_d_dd"][0]) / 3.0
            pt = (probs_s[a][1] + probs_s["PreSignal_orig"][1] + probs_s["MFCC_d_dd"][1]) / 3.0
        else:
            pv = 0.5 * probs_s[a][0] + 0.5 * probs_s[b][0]
            pt = 0.5 * probs_s[a][1] + 0.5 * probs_s[b][1]
        mv, mt = bin_metrics(y_va, pv), bin_metrics(y_te, pt)
        mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
        res_s[fname] = {"val": mv, "test": mt}
        print(f"  {fname:<26} | Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:.1f}%", flush=True)
    results["speech_fornorm"] = res_s
    print(f"  [Speech done in {time.perf_counter() - ts:.1f}s]", flush=True)

    # =========================================================================
    # 2. PARKINSON DAPHNET FoG (64 Hz, STRICT LOSO 8 PATIENTS)
    # =========================================================================
    print("\n=== 2. PARKINSON DAPHNET FoG (64 Hz, STRICT LOSO 8 PATIENTS) ===", flush=True)
    td = time.perf_counter()
    W_d, y_d, s_d, sess_d = load_daphnet_fog(win_len=256, step=128)
    patients = sorted(np.unique(s_d).tolist())
    Xm_d = extract_mfcc_delta_inertial(W_d, fs=64.0, frame_s=1.0, n_ceps=10)

    keys_d = [
        "MFCC_d_dd", "PreSignal_orig", "TokenTrans_V256", "TokenTrans_V1024", "ContTrans_Seq",
        "Fusion Tok256+Orig", "Fusion ContTrans+Orig", "Fusion Orig+MFCC", "Fusion All3 (T256)",
    ]
    d_m = {k: {"auc": [], "eer": [], "spec95": []} for k in keys_d}

    for pid in patients:
        tr, te = np.where(s_d != pid)[0], np.where(s_d == pid)[0]
        eps_d = fit_eps_abs(W_d[tr])
        d_tr_d = extract_dense_microwindows(W_d[tr], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, k_dense=32, n_dct=12)
        d_te_d = extract_dense_microwindows(W_d[te], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, k_dense=32, n_dct=12)
        Xp_tr = extract_clean_features(W_d[tr], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, 4)
        Xp_te = extract_clean_features(W_d[te], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, 4)

        p_fold = {}
        for k, Xtr, Xte in [("MFCC_d_dd", Xm_d[tr], Xm_d[te]), ("PreSignal_orig", Xp_tr, Xp_te)]:
            rf = RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=6).fit(Xtr, y_d[tr])
            p_fold[k] = smooth_session_scores(rf.predict_proba(Xte)[:, 1], sess_d[te], win=3)

        # Balanced class weights for FoG
        cnt0, cnt1 = np.sum(y_d[tr] == 0), np.sum(y_d[tr] == 1)
        cw = np.array([len(tr) / (2.0 * max(1, cnt0)), len(tr) / (2.0 * max(1, cnt1))], dtype=np.float32)

        cont_tr_d, cont_te_d = None, None
        for V in (256, 1024):
            tk_tr, [tk_te], cents, ct_tr, [ct_te] = tokenize_sequences(d_tr_d, [d_te_d], vocab_size=V)
            if cont_tr_d is None:
                cont_tr_d, cont_te_d = ct_tr, ct_te
            [pt_p] = train_and_predict_transformer(
                tk_tr, y_d[tr], [tk_te], n_channels=d_tr_d.shape[1], seq_len=32, n_classes=2,
                vocab_size=V, init_centroids=cents, epochs=22, batch_size=64, lr=1.0e-3, class_weight=cw,
            )
            p_fold[f"TokenTrans_V{V}"] = smooth_session_scores(pt_p[:, 1], sess_d[te], win=3)

        [pt_c] = train_and_predict_transformer(
            cont_tr_d, y_d[tr], [cont_te_d], n_channels=d_tr_d.shape[1], seq_len=32, n_classes=2,
            vocab_size=None, epochs=22, batch_size=64, lr=1.0e-3, class_weight=cw,
        )
        p_fold["ContTrans_Seq"] = smooth_session_scores(pt_c[:, 1], sess_d[te], win=3)

        p_fold["Fusion Tok256+Orig"] = 0.5 * p_fold["TokenTrans_V256"] + 0.5 * p_fold["PreSignal_orig"]
        p_fold["Fusion ContTrans+Orig"] = 0.5 * p_fold["ContTrans_Seq"] + 0.5 * p_fold["PreSignal_orig"]
        p_fold["Fusion Orig+MFCC"] = 0.5 * p_fold["PreSignal_orig"] + 0.5 * p_fold["MFCC_d_dd"]
        p_fold["Fusion All3 (T256)"] = (p_fold["TokenTrans_V256"] + p_fold["PreSignal_orig"] + p_fold["MFCC_d_dd"]) / 3.0

        for k, pr in p_fold.items():
            m = bin_metrics(y_d[te], pr)
            for mk in m:
                d_m[k][mk].append(m[mk])

    res_d = {}
    for k in keys_d:
        r = {mk: float(np.mean(d_m[k][mk])) for mk in ["auc", "eer", "spec95"]}
        res_d[k] = r
        print(f"  {k:<26} | Mean LOSO AUC={r['auc']:.2f}% | EER={r['eer']:5.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
    results["daphnet_fog"] = res_d
    print(f"  [Daphnet done in {time.perf_counter() - td:.1f}s]", flush=True)

    # =========================================================================
    # 3. GAIT BIOMETRICS (WISDM-19 Walking Watch, 51 subj, 20 Hz, 5-fold CV)
    # =========================================================================
    print("\n=== 3. GAIT BIOMETRICS (WISDM-19 Walking Watch, 51 subj, 20 Hz, 5-fold CV) ===", flush=True)
    tw = time.perf_counter()
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    m_w = aw == 1
    Ww, aw, sw = Ww[m_w], aw[m_w], sw[m_w]
    folds = make_contiguous_block_folds(sw, aw, n_folds=5, purge_gap=0)
    classes = np.unique(sw)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in sw], dtype=int)
    n_cls = len(classes)

    Xm_w = extract_mfcc_delta_inertial(Ww, fs=20.0, frame_s=2.0, n_ceps=10)
    probs_w = {k: np.zeros((len(y_idx), n_cls)) for k in keys_d}
    emask = np.zeros(len(y_idx), dtype=bool)

    for tr, te in folds:
        emask[te] = True
        eps_w = fit_eps_abs(Ww[tr])
        d_tr_w = extract_dense_microwindows(Ww[tr], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, k_dense=32, n_dct=12)
        d_te_w = extract_dense_microwindows(Ww[te], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, k_dense=32, n_dct=12)
        Xp_tr = extract_clean_features(Ww[tr], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, 6)
        Xp_te = extract_clean_features(Ww[te], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, 6)

        for k, Xtr, Xte in [("MFCC_d_dd", Xm_w[tr], Xm_w[te]), ("PreSignal_orig", Xp_tr, Xp_te)]:
            rf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=6).fit(Xtr, y_idx[tr])
            probs_w[k][te] = rf.predict_proba(Xte)

        cont_tr_w, cont_te_w = None, None
        for V in (256, 1024):
            tk_tr, [tk_te], cents, ct_tr, [ct_te] = tokenize_sequences(d_tr_w, [d_te_w], vocab_size=V)
            if cont_tr_w is None:
                cont_tr_w, cont_te_w = ct_tr, ct_te
            [pt_p] = train_and_predict_transformer(
                tk_tr, y_idx[tr], [tk_te], n_channels=d_tr_w.shape[1], seq_len=32, n_classes=n_cls,
                vocab_size=V, init_centroids=cents, epochs=45, batch_size=32, lr=1.5e-3,
            )
            probs_w[f"TokenTrans_V{V}"][te] = pt_p

        [pt_c] = train_and_predict_transformer(
            cont_tr_w, y_idx[tr], [cont_te_w], n_channels=d_tr_w.shape[1], seq_len=32, n_classes=n_cls,
            vocab_size=None, epochs=45, batch_size=32, lr=1.5e-3,
        )
        probs_w["ContTrans_Seq"][te] = pt_c

        probs_w["Fusion Tok256+Orig"][te] = 0.5 * probs_w["TokenTrans_V256"][te] + 0.5 * probs_w["PreSignal_orig"][te]
        probs_w["Fusion ContTrans+Orig"][te] = 0.5 * probs_w["ContTrans_Seq"][te] + 0.5 * probs_w["PreSignal_orig"][te]
        probs_w["Fusion Orig+MFCC"][te] = 0.5 * probs_w["PreSignal_orig"][te] + 0.5 * probs_w["MFCC_d_dd"][te]
        probs_w["Fusion All3 (T256)"][te] = (probs_w["TokenTrans_V256"][te] + probs_w["PreSignal_orig"][te] + probs_w["MFCC_d_dd"][te]) / 3.0

    res_w = {}
    y_ev = y_idx[emask]
    for k in keys_d:
        mat = probs_w[k][emask]
        r = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))
        res_w[k] = r
        print(f"  {k:<26} | Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%", flush=True)
    results["wisdm_watch"] = res_w
    print(f"  [WISDM done in {time.perf_counter() - tw:.1f}s]", flush=True)

    out_json = os.path.join(RESULTS_DIR, "00_presignal_token_transformer_3domains.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Pre-Signal Token Transformer results in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
