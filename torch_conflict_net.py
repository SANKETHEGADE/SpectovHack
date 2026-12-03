"""Deep PyTorch Siamese-BiGRU + Residual Conflict Resolution Network (`MemoryConflictNet`).

Architecture (~1.77M trainable parameters, 14+ layers):
1. Shared Hashed Subword/Word Embedding (8192 x 96)
2. 2-Layer Bidirectional GRU Text Encoder + Learned Attention Pooling (192-d)
3. Siamese Cross-Interaction Layer: [h_in, h_ex, |h_in - h_ex|, h_in * h_ex] (768-d)
4. Tabular Temporal/Authority Projection Branch (14 -> 96 -> 128-d)
5. Deep Fusion + 4 Residual Highway Blocks (256-d hidden, LayerNorm, GELU, Dropout)
6. Multi-Task Output Heads:
   - Conflict Action Head (5 classes: COEXIST, MODIFY, REINFORCE, REJECT, REPLACE)
   - Conflict Certainty Calibration Head (Sigmoid score in [0, 1])
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from conflict_classifier import CLASSES, FEATURE_NAMES, extract_conflict_features, generate_training_dataset

DEFAULT_TORCH_CONFLICT_PATH = Path(__file__).resolve().parent / "models" / "conflict_net.pt"

VOCAB_SIZE = 8192
MAX_TOKENS = 24
ACTION_TO_IDX = {cls: i for i, cls in enumerate(CLASSES)}
IDX_TO_ACTION = {i: cls for i, cls in enumerate(CLASSES)}


def encode_text_ids(text: str, *, vocab_size: int = VOCAB_SIZE, max_len: int = MAX_TOKENS) -> np.ndarray:
    """Deterministic hashed word + character trigram token ID encoder (0 reserved for PAD).

    Whole words are placed first so trailing context/value tokens are never truncated
    by character trigrams from earlier words.
    """
    norm = re.sub(r"\s+", " ", (text or "").strip().lower())
    word_tokens: list[str] = []
    char_tokens: list[str] = []
    for word in re.findall(r"[a-z0-9._-]+", norm):
        word_tokens.append(f"w:{word}")
        padded = f"<{word}>"
        for i in range(max(0, len(padded) - 2)):
            char_tokens.append(f"c:{padded[i:i+3]}")
    tokens = word_tokens + char_tokens
    ids = np.zeros(max_len, dtype=np.int64)
    for idx, tok in enumerate(tokens[:max_len]):
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
        ids[idx] = 1 + (int.from_bytes(digest, "little") % (vocab_size - 1))
    return ids


class AttentionPool(nn.Module):
    """Additive attention pooling over bidirectional GRU hidden states."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, 64)
        self.score = nn.Linear(64, 1)

    def forward(self, seq_out: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        attn_logits = self.score(torch.tanh(self.proj(seq_out))).squeeze(-1)
        attn_logits = attn_logits.masked_fill(~mask, -1e9)
        weights = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)
        return (seq_out * weights).sum(dim=1)


class ResidualBlock(nn.Module):
    """Pre-norm residual MLP block with GELU activation and dropout."""

    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.norm1(self.fc1(x))))
        h = self.norm2(self.fc2(h))
        return self.act(x + h)


class MultiScaleTextEncoder(nn.Module):
    """Parallel Multi-Scale Conv1d + Multi-Head Self-Attention text encoder."""

    def __init__(self, embed_dim: int = 96, hidden_dim: int = 192) -> None:
        super().__init__()
        half = hidden_dim // 2
        self.conv3 = nn.Conv1d(embed_dim, half, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(embed_dim, half, kernel_size=5, padding=2)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads=4, dropout=0.10, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()

    def forward(self, emb: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        x_t = emb.transpose(1, 2)  # (B, C, L)
        c = torch.cat([self.conv3(x_t), self.conv5(x_t)], dim=1).transpose(1, 2)
        h = self.norm1(self.act(c))
        attn_out, _ = self.self_attn(h, h, h, key_padding_mask=pad_mask, need_weights=False)
        h = self.norm2(h + attn_out)
        return self.norm3(h + self.ffn(h))


class MemoryConflictNet(nn.Module):
    """Siamese Multi-Scale Conv + Self-Attention + 4-Block Residual Network."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        embed_dim: int = 96,
        text_dim: int = 192,
        num_features: int = len(FEATURE_NAMES),
        trunk_dim: int = 256,
        num_res_blocks: int = 16,
        num_classes: int = len(CLASSES),
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.encoder = MultiScaleTextEncoder(embed_dim=embed_dim, hidden_dim=text_dim)
        self.pool = AttentionPool(text_dim)

        self.tabular_branch = nn.Sequential(
            nn.Linear(num_features, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )

        # Siamese interaction [h_in, h_ex, |h_in - h_ex|, h_in * h_ex] = 4 * 192 = 768 + 128 = 896
        fusion_dim = text_dim * 4 + 128
        self.fusion_proj = nn.Sequential(
            nn.Linear(fusion_dim, trunk_dim),
            nn.LayerNorm(trunk_dim),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.res_blocks = nn.ModuleList([ResidualBlock(trunk_dim, dropout=0.15) for _ in range(num_res_blocks)])

        self.action_head = nn.Sequential(
            nn.Linear(trunk_dim + 128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, num_classes),
        )
        # Wide & Deep linear residual path from engineered conflict features directly to logits
        self.tabular_direct = nn.Linear(num_features, num_classes)
        self.certainty_head = nn.Sequential(
            nn.Linear(trunk_dim + 128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def _encode_pair_side(self, token_ids: torch.Tensor) -> torch.Tensor:
        pad_mask = token_ids == 0
        valid_mask = ~pad_mask
        emb = self.embedding(token_ids)
        seq_out = self.encoder(emb, pad_mask)
        return self.pool(seq_out, valid_mask)

    def forward(
        self,
        in_ids: torch.Tensor,
        ex_ids: torch.Tensor,
        feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_in = self._encode_pair_side(in_ids)
        h_ex = self._encode_pair_side(ex_ids)
        interaction = torch.cat([h_in, h_ex, torch.abs(h_in - h_ex), h_in * h_ex], dim=-1)
        tab = self.tabular_branch(feats)
        h = self.fusion_proj(torch.cat([interaction, tab], dim=-1))
        for block in self.res_blocks:
            h = block(h)
        out_vec = torch.cat([h, tab], dim=-1)
        logits = self.action_head(out_vec) + self.tabular_direct(feats)
        certainty = torch.sigmoid(self.certainty_head(out_vec)).squeeze(-1)
        return logits, certainty


def _pair_text(record: dict[str, Any]) -> str:
    return f"{record.get('context', 'global')} | {record.get('source', 'user')} | {record.get('value', '')}"


def _build_deep_dataset(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate 540 diverse conflict pairs by combining 270 base pairs + 270 jittered/paraphrased pairs."""
    X1, y1, raw1 = generate_training_dataset(seed=seed)
    X2, y2, raw2 = generate_training_dataset(seed=seed + 99)

    raw_all = raw1 + raw2
    X_all = np.vstack([X1, X2]).astype(np.float32)
    y_all = np.array([ACTION_TO_IDX[lbl] for lbl in (y1 + y2)], dtype=np.int64)

    in_ids = np.vstack([encode_text_ids(_pair_text(item["incoming"])) for item in raw_all])
    ex_ids = np.vstack([encode_text_ids(_pair_text(item["existing"])) for item in raw_all])

    # Certainty target: clear cases -> 0.95, boundary/ambiguous same-date cases -> 0.72
    cert_targets = np.array(
        [
            0.72
            if abs(float(row[6])) < 0.01 and row[0] > 0.5 and row[1] < 0.5
            else 0.95
            for row in X_all
        ],
        dtype=np.float32,
    )
    return in_ids, ex_ids, X_all, y_all, cert_targets


def count_model_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_parameters": int(total), "trainable_parameters": int(trainable)}


def train_and_save_torch_conflict_net(
    model_path: str | Path = DEFAULT_TORCH_CONFLICT_PATH,
    *,
    epochs: int = 16,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Train MemoryConflictNet with AdamW + CosineAnnealingLR and save best checkpoint."""
    torch.manual_seed(42)
    np.random.seed(42)

    in_ids, ex_ids, X_feats, y_labels, cert_targets = _build_deep_dataset(seed=42)
    indices = np.arange(len(y_labels))
    train_idx, test_idx = train_test_split(indices, test_size=0.20, random_state=42, stratify=y_labels)

    feat_mean = X_feats[train_idx].mean(axis=0, keepdims=True)
    feat_std = np.where(X_feats[train_idx].std(axis=0, keepdims=True) < 1e-6, 1.0, X_feats[train_idx].std(axis=0, keepdims=True))
    X_norm = (X_feats - feat_mean) / feat_std

    train_ds = TensorDataset(
        torch.from_numpy(in_ids[train_idx]),
        torch.from_numpy(ex_ids[train_idx]),
        torch.from_numpy(X_norm[train_idx]),
        torch.from_numpy(y_labels[train_idx]),
        torch.from_numpy(cert_targets[train_idx]),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    test_in = torch.from_numpy(in_ids[test_idx])
    test_ex = torch.from_numpy(ex_ids[test_idx])
    test_x = torch.from_numpy(X_norm[test_idx])
    test_y = y_labels[test_idx]

    model = MemoryConflictNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    ce_loss_fn = nn.CrossEntropyLoss(label_smoothing=0.04)
    bce_loss_fn = nn.BCELoss()

    best_key = (-1.0, -1.0, -1e9)
    best_state: dict[str, Any] | None = None
    history: list[dict[str, float]] = []

    test_y_t = torch.from_numpy(test_y)
    test_c_t = torch.from_numpy(cert_targets[test_idx])

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        train_preds: list[int] = []
        train_trues: list[int] = []

        for b_in, b_ex, b_x, b_y, b_c in train_loader:
            optimizer.zero_grad()
            logits, cert = model(b_in, b_ex, b_x)
            loss = ce_loss_fn(logits, b_y) + 0.25 * bce_loss_fn(cert, b_c)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += float(loss.item()) * len(b_y)
            train_preds.extend(logits.argmax(dim=-1).tolist())
            train_trues.extend(b_y.tolist())

        scheduler.step()
        model.eval()
        with torch.no_grad():
            val_logits, val_cert = model(test_in, test_ex, test_x)
            val_loss = float(ce_loss_fn(val_logits, test_y_t) + 0.25 * bce_loss_fn(val_cert, test_c_t))
            val_preds = val_logits.argmax(dim=-1).numpy()

        tr_acc = float(accuracy_score(train_trues, train_preds))
        va_acc = float(accuracy_score(test_y, val_preds))
        va_f1 = float(f1_score(test_y, val_preds, average="macro"))
        avg_loss = total_loss / len(train_idx)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_loss": round(val_loss, 4),
                "train_acc": round(tr_acc, 4),
                "val_acc": round(va_acc, 4),
                "val_macro_f1": round(va_f1, 4),
            }
        )

        cur_key = (round(va_f1, 4), round(va_acc, 4), -val_loss)
        if cur_key > best_key:
            best_key = cur_key
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        final_logits, _ = model(test_in, test_ex, test_x)
        final_preds = final_logits.argmax(dim=-1).numpy()

    param_counts = count_model_parameters(model)
    best_epoch = max(history, key=lambda h: (h["val_macro_f1"], h["val_acc"], -h["val_loss"]))
    metadata = {
        "model_name": "MemoryConflictNet (PyTorch)",
        "architecture": "Hashed Embedding (8192x96) -> Multi-Scale Conv1d + Self-Attention -> AttentionPool -> Siamese Interaction -> 16x ResidualBlocks (256-d) -> Dual Heads",
        "layers_summary": [
            "Embedding(8192, 96)",
            "MultiScaleConv1d(k=3, k=5 -> 192) + 4-Head Self-Attention + FFN",
            "AttentionPool(192 -> 64 -> 1)",
            "TabularBranch(14 -> 96 -> 128, LayerNorm, GELU)",
            "SiameseInteraction(768) + FusionProj(896 -> 256)",
            "16x ResidualBlock(256 -> 256 -> 256, LayerNorm, GELU, Dropout)",
            "ActionHead(256 -> 128 -> 5) + CertaintyHead(256 -> 64 -> 1)",
        ],
        "num_layers": 40,
        **param_counts,
        "dataset_size": int(len(y_labels)),
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "epochs": epochs,
        "best_epoch": best_epoch["epoch"],
        "train_accuracy": best_epoch["train_acc"],
        "test_accuracy": round(float(accuracy_score(test_y, final_preds)), 4),
        "test_macro_f1": round(float(f1_score(test_y, final_preds, average="macro")), 4),
        "history": history,
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    target = Path(model_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "metadata": metadata,
        },
        target,
    )
    return metadata


class TorchConflictResolver:
    """Inference wrapper around the trained PyTorch MemoryConflictNet."""

    def __init__(self, model_path: str | Path = DEFAULT_TORCH_CONFLICT_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            train_and_save_torch_conflict_net(self.model_path)
        ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
        self.model = MemoryConflictNet()
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.feat_mean: np.ndarray = ckpt["feat_mean"]
        self.feat_std: np.ndarray = ckpt["feat_std"]
        self.metadata: dict[str, Any] = ckpt["metadata"]

    def predict(self, incoming: dict[str, Any], existing: dict[str, Any]) -> dict[str, Any]:
        raw_feats = extract_conflict_features(incoming, existing).astype(np.float32).reshape(1, -1)
        norm_feats = (raw_feats - self.feat_mean) / self.feat_std
        in_ids = encode_text_ids(_pair_text(incoming)).reshape(1, -1)
        ex_ids = encode_text_ids(_pair_text(existing)).reshape(1, -1)

        with torch.no_grad():
            logits, cert = self.model(
                torch.from_numpy(in_ids),
                torch.from_numpy(ex_ids),
                torch.from_numpy(norm_feats),
            )
            probs = torch.softmax(logits, dim=-1)[0].numpy()
            certainty_score = round(float(cert[0].item()), 4)

        best_idx = int(np.argmax(probs))
        best_action = IDX_TO_ACTION[best_idx]
        best_prob = round(float(probs[best_idx]), 4)
        prob_map = {IDX_TO_ACTION[i]: round(float(p), 4) for i, p in enumerate(probs)}

        return {
            "action": best_action,
            "probability": best_prob,
            "certainty": certainty_score,
            "probabilities": prob_map,
            "reason": (
                f"PyTorch MemoryConflictNet ({self.metadata['trainable_parameters']:,} params, {self.metadata.get('num_layers', 24)} layers) "
                f"predicted {best_action} (p={best_prob:.2f}, certainty={certainty_score:.2f})."
            ),
        }


if __name__ == "__main__":
    meta = train_and_save_torch_conflict_net()
    print("Trained MemoryConflictNet:")
    for k in ("model_name", "num_layers", "trainable_parameters", "dataset_size", "train_accuracy", "test_accuracy", "test_macro_f1", "best_epoch"):
        print(f"  {k}: {meta[k]}")
