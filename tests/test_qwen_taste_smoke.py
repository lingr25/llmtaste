"""Offline unit & end-to-end smoke tests for Step 2 (SFT builder) & Step 3 (QwenTasteModel)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from llmtaste.data.builder import build_all_datasets, taste_in_block
from llmtaste.model.adapters import TasteDecoder, TasteEncoder, compute_taste_loss
from llmtaste.model.qwen_taste import QwenTasteModel
from llmtaste.model.train_qwen import TasteDataCollator, TasteSFTDataset, train_stage
from llmtaste.schema import (
    AROMA_DIM,
    DEFAULT_TASTE_SOFT_TOKENS,
    FLAVOR_DIM,
    TASTE_DIM,
    TASTE_OUT_TOKEN,
    TEXTURE_DIM,
    UnifiedFlavorVector,
    l2_normalize,
    make_taste_array,
    make_texture_array,
)


class _DummyTokenizer:
    """Minimal whitespace + special-token tokenizer for fast offline tests."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
        for w in [
            "system:", "user:", "assistant:", "尝一口", "味道", "草莓啵啵", "好喝", "甜", "酸",
            "盲测", "请", "输出", "这是", "好的", "非常",
        ]:
            self.vocab[w] = len(self.vocab)
        self.id_to_tok = {v: k for k, v in self.vocab.items()}
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.eos_token = "<eos>"
        self.chat_template = None

    def __len__(self) -> int:
        return len(self.vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self.vocab)

    def add_special_tokens(self, d: dict[str, list[str]]) -> int:
        added = 0
        for tok in d.get("additional_special_tokens", []):
            if tok not in self.vocab:
                self.vocab[tok] = len(self.vocab)
                self.id_to_tok[self.vocab[tok]] = tok
                added += 1
        return added

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Split special tokens cleanly even when concatenated (e.g. <|taste_in|><|taste_in|>).
        specials = [t for t in self.vocab if t.startswith("<|") and t.endswith("|>")]
        out_text = text
        for sp in specials:
            out_text = out_text.replace(sp, f" {sp} ")
        ids = []
        for piece in out_text.split():
            if piece not in self.vocab:
                ids.append(self.vocab["<unk>"])
            else:
                ids.append(self.vocab[piece])
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        toks = [self.id_to_tok.get(int(i), "<unk>") for i in ids]
        if skip_special_tokens:
            toks = [t for t in toks if not (t.startswith("<") and t.endswith(">"))]
        return " ".join(toks)


@dataclass
class _DummyConfig:
    hidden_size: int = 64
    vocab_size: int = 32


@dataclass
class _DummyOutput:
    loss: torch.Tensor | None
    logits: torch.Tensor
    hidden_states: tuple[torch.Tensor, ...]


class _DummyCausalLM(nn.Module):
    """Tiny CausalLM with tied embed_tokens/lm_head mimicking Qwen3.5's hook interface."""

    def __init__(self, vocab_size: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.config = _DummyConfig(hidden_size=hidden_size, vocab_size=vocab_size)
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        enc = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=4, dim_feedforward=128, batch_first=True, norm_first=True
        )
        self.block = nn.TransformerEncoder(enc, num_layers=1, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight  # weight tying like Qwen3.5

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def resize_token_embeddings(self, new_num_tokens: int, mean_resizing: bool = True) -> nn.Embedding:
        old_w = self.embed_tokens.weight.data
        old_n, dim = old_w.shape
        new_emb = nn.Embedding(new_num_tokens, dim)
        with torch.no_grad():
            new_emb.weight[:old_n].copy_(old_w)
            if new_num_tokens > old_n:
                new_emb.weight[old_n:].copy_(old_w.mean(dim=0, keepdim=True))
        self.embed_tokens = new_emb
        self.lm_head = nn.Linear(dim, new_num_tokens, bias=False)
        self.lm_head.weight = self.embed_tokens.weight
        self.config.vocab_size = new_num_tokens
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        output_hidden_states: bool = True,
        return_dict: bool = True,
        **kwargs,
    ) -> _DummyOutput:
        x = self.get_input_embeddings()(input_ids)
        seq_len = x.size(1)
        causal = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.norm(self.block(x, mask=causal))
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return _DummyOutput(loss=loss, logits=logits, hidden_states=(x, h))

    @torch.no_grad()
    def generate(self, input_ids: torch.LongTensor, max_new_tokens: int = 4, **kwargs) -> torch.LongTensor:
        cur = input_ids
        for _ in range(max_new_tokens):
            out = self.forward(cur)
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        return cur


def test_adapters_masking_and_loss() -> None:
    torch.manual_seed(0)
    enc = TasteEncoder(hidden_size=64, num_soft_tokens=DEFAULT_TASTE_SOFT_TOKENS, init_scale=0.05).eval()
    dec = TasteDecoder(hidden_size=64).eval()

    vecs = torch.randn(2, FLAVOR_DIM)
    masks = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    soft = enc(vecs, masks)
    assert soft.shape == (2, DEFAULT_TASTE_SOFT_TOKENS, 64)

    # Zeroing texture in sample 0 must produce identical output when has_texture=0.
    vecs_alt = vecs.clone()
    vecs_alt[0, -TEXTURE_DIM:] = 999.0
    assert torch.allclose(enc(vecs, masks)[0], enc(vecs_alt, masks)[0], atol=1e-5)

    # Strict slot isolation: perturbing texture in sample 1 must NOT change aroma (0..4) or taste (4..6) slots!
    vecs_tex = vecs.clone()
    vecs_tex[1, -TEXTURE_DIM:] = 1.0 - vecs_tex[1, -TEXTURE_DIM:]
    soft_base = enc(vecs, masks)[1]
    soft_tex = enc(vecs_tex, masks)[1]
    assert torch.allclose(soft_base[: enc.n_aroma + enc.n_taste], soft_tex[: enc.n_aroma + enc.n_taste], atol=1e-6)
    assert not torch.allclose(soft_base[-enc.n_texture :], soft_tex[-enc.n_texture :], atol=1e-4)

    p_a, p_t, p_x = dec(torch.randn(2, 64))
    assert p_a.shape == (2, AROMA_DIM)
    assert p_t.shape == (2, TASTE_DIM)
    assert p_x.shape == (2, TEXTURE_DIM)
    assert torch.allclose(p_a.norm(dim=-1), torch.ones(2), atol=1e-4)

    loss, metrics = compute_taste_loss(p_a, p_t, p_x, vecs.clamp(0, 1), masks)
    assert loss.item() > 0 and "aroma_cos" in metrics and "taste_mae" in metrics and "texture_mae" in metrics


def test_qwen_taste_wrapper_hooks_grad_isolation_and_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(1)
    tok = _DummyTokenizer()
    orig_v = len(tok)
    base = _DummyCausalLM(vocab_size=orig_v, hidden_size=64)
    model = QwenTasteModel(base, tok, num_soft_tokens=4)
    model.freeze_for_stage1()

    assert model.orig_vocab_size == orig_v
    assert len(tok) == orig_v + 4

    # Construct a bidirectional sequence: prompt mentions <|taste_out|> AND has <|taste_in|>,
    # assistant emits ONE <|taste_out|>. Prompt <|taste_out|> must be ignored!
    blk = taste_in_block(4)
    p_text = f"system: 输出 {TASTE_OUT_TOKEN} user: 尝一口 {blk} assistant: "
    full_text = p_text + f"好喝 {TASTE_OUT_TOKEN} <eos>"
    p_ids = tok.encode(p_text)
    f_ids = tok.encode(full_text)
    labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]

    rng = np.random.default_rng(7)
    v_in = UnifiedFlavorVector(aroma=l2_normalize(rng.standard_normal(AROMA_DIM)), taste=make_taste_array({"sweet": 0.8}))
    v_out = UnifiedFlavorVector(
        aroma=l2_normalize(rng.standard_normal(AROMA_DIM)),
        taste=make_taste_array({"sweet": 0.5, "sour": 0.3}),
        texture=make_texture_array({"temperature": 0.1, "chewiness": 0.8}),
        has_texture=True,
    )

    out = model(
        input_ids=torch.tensor([f_ids]),
        attention_mask=torch.ones(1, len(f_ids), dtype=torch.long),
        labels=torch.tensor([labels]),
        taste_in_vecs=torch.from_numpy(v_in.to_array()[None, :]),
        taste_in_masks=torch.from_numpy(v_in.mask_array()[None, :]),
        taste_out_vecs=torch.from_numpy(v_out.to_array()[None, :]),
        taste_out_masks=torch.from_numpy(v_out.mask_array()[None, :]),
    )
    assert out.loss is not None and out.lm_loss is not None and out.taste_loss is not None
    assert out.pred_aroma is not None and out.pred_aroma.shape == (1, AROMA_DIM)

    out.loss.backward()
    # Base embed_tokens must remain completely frozen (zero VRAM AdamW overhead!),
    # while the tiny (4, H) new_token_embeds receives gradients cleanly.
    assert model.base_model.get_input_embeddings().weight.grad is None
    assert model.new_token_embeds.grad is not None
    assert model.new_token_embeds.grad.abs().sum().item() > 0.0

    # Save & reload checkpoint cleanly into a fresh model.
    ckpt_dir = tmp_path / "ckpt"
    model.save_taste_checkpoint(ckpt_dir)
    base2 = _DummyCausalLM(vocab_size=orig_v, hidden_size=64)
    tok2 = _DummyTokenizer()
    model2 = QwenTasteModel(base2, tok2, num_soft_tokens=4)
    model2.load_taste_checkpoint(ckpt_dir, load_lora=False)
    for p1, p2 in zip(model.taste_encoder.parameters(), model2.taste_encoder.parameters()):
        assert torch.allclose(p1, p2)

    # Verify generate_with_taste works end-to-end and decodes emitted <|taste_out|>.
    # Bias lm_head toward <|taste_out|> so dummy model emits it deterministically.
    with torch.no_grad():
        model2.base_model.get_input_embeddings().weight[model2.taste_out_id] *= 10.0
    reply, vecs, _ = model2.generate_with_taste(
        torch.tensor([p_ids]), taste_in=[v_in], max_new_tokens=3, do_sample=False
    )
    assert isinstance(reply, str)
    if TASTE_OUT_TOKEN in reply:
        assert len(vecs) >= 1 and vecs[0].aroma.shape == (AROMA_DIM,)


def test_mini_stage1_training_loop(tmp_path: Path) -> None:
    """Smoke-test TasteSFTDataset + TasteDataCollator + train_stage on tiny JSONL."""
    import json

    tok = _DummyTokenizer()
    base = _DummyCausalLM(vocab_size=len(tok), hidden_size=64)
    model = QwenTasteModel(base, tok, num_soft_tokens=4)
    model.freeze_for_stage1()

    rng = np.random.default_rng(42)
    v = UnifiedFlavorVector(
        aroma=l2_normalize(rng.standard_normal(AROMA_DIM)),
        taste=make_taste_array({"sweet": 0.7, "sour": 0.25}),
        texture=make_texture_array({"temperature": 0.1, "chewiness": 0.8}),
        has_texture=True,
    )
    blk = taste_in_block(4)
    rows = [
        {
            "id": f"s{i}",
            "messages": [
                {"role": "system", "content": f"输出 {TASTE_OUT_TOKEN}"},
                {"role": "user", "content": f"尝一口 {blk}"},
                {"role": "assistant", "content": f"草莓啵啵 好喝 {TASTE_OUT_TOKEN}"},
            ],
            "taste_in": [v.to_dict()],
            "taste_out": [v.to_dict()],
        }
        for i in range(6)
    ]
    tr_p = tmp_path / "tr.jsonl"
    va_p = tmp_path / "va.jsonl"
    for p in (tr_p, va_p):
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    stats = train_stage(
        model,
        tr_p,
        va_p,
        save_dir=tmp_path / "saved",
        stage_name="TestStage1",
        epochs=1,
        batch_size=2,
        grad_accum=1,
        lr_adapter=1e-3,
        use_bf16=False,
        log_every=1,
    )
    assert (tmp_path / "saved" / "taste_encoder.pt").exists()
    assert stats["opt_steps"] == 3
