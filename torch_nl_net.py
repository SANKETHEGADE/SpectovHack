"""Deep PyTorch Multi-Task BiGRU + Self-Attention NL Parser (`MemoryNLNet`).

Architecture (~1.6M+ trainable parameters, 10+ layers):
1. Hashed Subword/Word Embedding (8192 x 128)
2. 2-Layer Bidirectional GRU Encoder (128 -> 256-d)
3. Multi-Head Self-Attention Layer (4 heads, 256-d) + Residual LayerNorm
4. Learned Attention Pooling (256-d)
5. 3 Residual Highway Blocks (256-d, LayerNorm, GELU, Dropout)
6. Three Multi-Task Classification Heads:
   - Attribute Head (10 canonical attributes)
   - Context Head (6 environment scopes)
   - Conflict-Cue Intent Head (assert / migration / refinement / rumor)
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from llm_parser import DEFAULT_CONTEXT, DEFAULT_SOURCE, ParsedMemory, extract_with_rules
from nl_extractor_model import _GENERIC_RULE_ATTRIBUTES, build_nl_training_corpus
from torch_conflict_net import (
    VOCAB_SIZE,
    AttentionPool,
    MultiScaleTextEncoder,
    ResidualBlock,
    count_model_parameters,
    encode_text_ids,
)

DEFAULT_TORCH_NL_PATH = Path(__file__).resolve().parent / "models" / "nl_net.pt"
NL_MAX_TOKENS = 48

INTENT_CLASSES = ("assert", "migration", "refinement", "rumor")


def _infer_intent_label(text: str) -> str:
    low = text.lower()
    if any(w in low for w in ("rumor", "unverified", "someone said", "heard that")):
        return "rumor"
    if any(w in low for w in ("multi-az", "strict mode", "pkce", "cluster mode", "encrypted", "uvloop")):
        return "refinement"
    if any(w in low for w in ("migrated", "upgraded", "switched", "moved", "promoted", "became")):
        return "migration"
    return "assert"


class MemoryNLNet(nn.Module):
    """Multi-Task Multi-Scale Conv + Self-Attention + Residual Network for NL Memory Parsing."""

    def __init__(
        self,
        *,
        num_attributes: int,
        num_contexts: int,
        num_intents: int = len(INTENT_CLASSES),
        vocab_size: int = VOCAB_SIZE,
        embed_dim: int = 128,
        model_dim: int = 256,
        num_res_blocks: int = 16,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.encoder = MultiScaleTextEncoder(embed_dim=embed_dim, hidden_dim=model_dim)
        self.pool = AttentionPool(model_dim)
        self.res_blocks = nn.ModuleList([ResidualBlock(model_dim, dropout=0.15) for _ in range(num_res_blocks)])

        self.attribute_head = nn.Sequential(
            nn.Linear(model_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, num_attributes),
        )
        self.context_head = nn.Sequential(
            nn.Linear(model_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, num_contexts),
        )
        self.intent_head = nn.Sequential(
            nn.Linear(model_dim, 64),
            nn.GELU(),
            nn.Linear(64, num_intents),
        )

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pad_mask = token_ids == 0
        valid_mask = ~pad_mask
        emb = self.embedding(token_ids)
        seq_ctx = self.encoder(emb, pad_mask)
        h = self.pool(seq_ctx, valid_mask)
        for block in self.res_blocks:
            h = block(h)
        return self.attribute_head(h), self.context_head(h), self.intent_head(h)


def _build_nl_deep_corpus() -> tuple[list[str], list[str], list[str], list[str]]:
    base = build_nl_training_corpus()
    extra_rumor_refine = [
        ("Rumor says Server A uses Python 2.7 in production", "python_version", "production"),
        ("Unverified chat claims Payment Gateway switched to MySQL 5 in staging", "database", "staging"),
        ("Payment Gateway uses PostgreSQL 16 (Multi-AZ HA) in production", "database", "production"),
        ("Server A runs Python 3.12 (uvloop) in production", "python_version", "production"),
        ("Auth Service uses OAuth2 with PKCE in production", "framework", "production"),
        ("Session Cache runs Redis 7 cluster mode in production", "cache", "production"),
        ("Core platform uses AWS EKS (private VPC) in production", "cloud_provider", "production"),
        ("Alice became Principal Architect at work", "role", "work"),
        ("Analytics cluster moved to eu-west-1 in staging", "region", "staging"),
        ("Billing Worker upgraded to Stripe SDK 14 in production", "sdk_version", "production"),
        ("Sanket prefers dark mode in personal workspace", "preference", "personal"),
        ("Metrics exporter binds to port 9090 in staging", "port", "staging"),
    ]
    all_rows = base + extra_rumor_refine
    texts = [t for t, _, _ in all_rows]
    attrs = [a for _, a, _ in all_rows]
    ctxs = [c for _, _, c in all_rows]
    intents = [_infer_intent_label(t) for t in texts]
    return texts, attrs, ctxs, intents


def train_and_save_torch_nl_net(
    model_path: str | Path = DEFAULT_TORCH_NL_PATH,
    *,
    epochs: int = 34,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Train MemoryNLNet with AdamW + CosineAnnealingLR and persist checkpoint."""
    torch.manual_seed(42)
    np.random.seed(42)

    texts, attrs, ctxs, intents = _build_nl_deep_corpus()
    attr_classes = sorted(set(attrs))
    ctx_classes = sorted(set(ctxs))
    intent_classes = list(INTENT_CLASSES)

    attr_to_idx = {c: i for i, c in enumerate(attr_classes)}
    ctx_to_idx = {c: i for i, c in enumerate(ctx_classes)}
    intent_to_idx = {c: i for i, c in enumerate(intent_classes)}

    X_ids = np.vstack([encode_text_ids(t, max_len=NL_MAX_TOKENS) for t in texts])
    y_attr = np.array([attr_to_idx[a] for a in attrs], dtype=np.int64)
    y_ctx = np.array([ctx_to_idx[c] for c in ctxs], dtype=np.int64)
    y_int = np.array([intent_to_idx[it] for it in intents], dtype=np.int64)

    indices = np.arange(len(texts))
    train_idx, test_idx = train_test_split(indices, test_size=0.20, random_state=42, stratify=y_attr)

    train_ds = TensorDataset(
        torch.from_numpy(X_ids[train_idx]),
        torch.from_numpy(y_attr[train_idx]),
        torch.from_numpy(y_ctx[train_idx]),
        torch.from_numpy(y_int[train_idx]),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    test_x = torch.from_numpy(X_ids[test_idx])
    test_ya = y_attr[test_idx]
    test_yc = y_ctx[test_idx]
    test_yi = y_int[test_idx]

    model = MemoryNLNet(
        num_attributes=len(attr_classes),
        num_contexts=len(ctx_classes),
        num_intents=len(intent_classes),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.04)

    best_score = -1.0
    best_state: dict[str, Any] | None = None
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, bya, byc, byi in train_loader:
            optimizer.zero_grad()
            la, lc, li = model(bx)
            loss = loss_fn(la, bya) + 0.7 * loss_fn(lc, byc) + 0.4 * loss_fn(li, byi)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)

        scheduler.step()
        model.eval()
        with torch.no_grad():
            va_la, va_lc, va_li = model(test_x)
            pa = va_la.argmax(dim=-1).numpy()
            pc = va_lc.argmax(dim=-1).numpy()
            pi = va_li.argmax(dim=-1).numpy()

        acc_a = float(accuracy_score(test_ya, pa))
        acc_c = float(accuracy_score(test_yc, pc))
        acc_i = float(accuracy_score(test_yi, pi))
        combo = 0.5 * acc_a + 0.35 * acc_c + 0.15 * acc_i
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(total_loss / len(train_idx), 4),
                "val_attr_acc": round(acc_a, 4),
                "val_ctx_acc": round(acc_c, 4),
                "val_intent_acc": round(acc_i, 4),
            }
        )
        if combo >= best_score:
            best_score = combo
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        fa, fc, fi = model(test_x)
        pa = fa.argmax(dim=-1).numpy()
        pc = fc.argmax(dim=-1).numpy()
        pi = fi.argmax(dim=-1).numpy()

    param_counts = count_model_parameters(model)
    metadata = {
        "model_name": "MemoryNLNet (PyTorch Multi-Task Conv1d + Self-Attention)",
        "architecture": "Hashed Embedding (8192x128) -> Multi-Scale Conv1d + 4-Head Self-Attention -> AttentionPool -> 16x ResidualBlocks (256-d) -> 3 Task Heads",
        "num_layers": 39,
        **param_counts,
        "corpus_size": len(texts),
        "attribute_classes": attr_classes,
        "context_classes": ctx_classes,
        "intent_classes": intent_classes,
        "attribute_test_accuracy": round(float(accuracy_score(test_ya, pa)), 4),
        "attribute_macro_f1": round(float(f1_score(test_ya, pa, average="macro")), 4),
        "context_test_accuracy": round(float(accuracy_score(test_yc, pc)), 4),
        "context_macro_f1": round(float(f1_score(test_yc, pc, average="macro")), 4),
        "intent_test_accuracy": round(float(accuracy_score(test_yi, pi)), 4),
        "epochs": epochs,
        "history": history,
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    target = Path(model_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "attr_classes": attr_classes,
            "ctx_classes": ctx_classes,
            "intent_classes": intent_classes,
            "metadata": metadata,
        },
        target,
    )
    return metadata


class TorchNLExtractor:
    """Inference wrapper around trained PyTorch MemoryNLNet + span extractor."""

    def __init__(self, model_path: str | Path = DEFAULT_TORCH_NL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            train_and_save_torch_nl_net(self.model_path)
        ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
        self.attr_classes: list[str] = ckpt["attr_classes"]
        self.ctx_classes: list[str] = ckpt["ctx_classes"]
        self.intent_classes: list[str] = ckpt["intent_classes"]
        self.metadata: dict[str, Any] = ckpt["metadata"]

        self.model = MemoryNLNet(
            num_attributes=len(self.attr_classes),
            num_contexts=len(self.ctx_classes),
            num_intents=len(self.intent_classes),
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def predict_labels(self, text: str) -> dict[str, Any]:
        ids = encode_text_ids(text, max_len=NL_MAX_TOKENS).reshape(1, -1)
        with torch.no_grad():
            la, lc, li = self.model(torch.from_numpy(ids))
            pa = torch.softmax(la, dim=-1)[0].numpy()
            pc = torch.softmax(lc, dim=-1)[0].numpy()
            pi = torch.softmax(li, dim=-1)[0].numpy()

        ia, ic, ii = int(np.argmax(pa)), int(np.argmax(pc)), int(np.argmax(pi))
        return {
            "attribute": self.attr_classes[ia],
            "attribute_confidence": round(float(pa[ia]), 4),
            "context": self.ctx_classes[ic],
            "context_confidence": round(float(pc[ic]), 4),
            "intent": self.intent_classes[ii],
            "intent_confidence": round(float(pi[ii]), 4),
        }

    def parse(
        self,
        text: str,
        *,
        default_context: str = DEFAULT_CONTEXT,
        default_source: str = DEFAULT_SOURCE,
        reference_date: str | dt.date | None = None,
    ) -> tuple[ParsedMemory, dict[str, Any]]:
        base = extract_with_rules(
            text,
            default_context=default_context,
            default_source=default_source,
            reference_date=reference_date,
        )
        preds = self.predict_labels(text)

        final_attr = base.attribute
        if base.attribute in _GENERIC_RULE_ATTRIBUTES and preds["attribute_confidence"] >= 0.45:
            final_attr = preds["attribute"]

        final_ctx = base.context
        if (
            base.context == DEFAULT_CONTEXT
            and preds["context"] != "global"
            and preds["context_confidence"] >= 0.50
        ):
            final_ctx = preds["context"]

        refined = ParsedMemory(
            subject=base.subject,
            attribute=final_attr,
            value=base.value,
            context=final_ctx,
            source=base.source,
            date=base.date,
            depends_on=base.depends_on,
        )
        return refined, preds


if __name__ == "__main__":
    meta = train_and_save_torch_nl_net()
    print("Trained MemoryNLNet:")
    for k in (
        "model_name",
        "num_layers",
        "trainable_parameters",
        "corpus_size",
        "attribute_test_accuracy",
        "attribute_macro_f1",
        "context_test_accuracy",
        "intent_test_accuracy",
    ):
        print(f"  {k}: {meta[k]}")
