"""Zero-invasive bidirectional taste wrapper for Qwen3.5 (and compatible CausalLMs)."""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from llmtaste.model.adapters import TasteDecoder, TasteEncoder, compute_taste_loss
from llmtaste.schema import (
    DEFAULT_TASTE_SOFT_TOKENS,
    TASTE_END_TOKEN,
    TASTE_IN_TOKEN,
    TASTE_OUT_TOKEN,
    TASTE_START_TOKEN,
    TASTE_TOKENS,
    UnifiedFlavorVector,
)


@dataclass
class QwenTasteOutput:
    loss: torch.Tensor | None
    lm_loss: torch.Tensor | None
    taste_loss: torch.Tensor | None
    metrics: dict[str, torch.Tensor]
    logits: torch.Tensor | None = None
    pred_aroma: torch.Tensor | None = None
    pred_taste: torch.Tensor | None = None
    pred_texture: torch.Tensor | None = None


def _get_hidden_size(base_model: nn.Module) -> int:
    cfg = getattr(base_model, "config", None)
    if cfg is None:
        raise ValueError("base_model must expose a HuggingFace-style config")
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    if hasattr(cfg, "hidden_size"):
        return int(cfg.hidden_size)
    return int(base_model.get_input_embeddings().weight.shape[1])


def register_taste_tokens(base_model: nn.Module, tokenizer: Any) -> dict[str, int]:
    """Add the 4 special taste tokens to tokenizer and resize model embeddings cleanly."""
    orig_vocab_size = int(base_model.get_input_embeddings().weight.shape[0])
    existing = set(tokenizer.get_vocab().keys())
    missing = [t for t in TASTE_TOKENS if t not in existing]
    if missing:
        tokenizer.add_special_tokens({"additional_special_tokens": missing})

    new_vocab_size = len(tokenizer)
    if new_vocab_size > orig_vocab_size:
        try:
            base_model.resize_token_embeddings(new_vocab_size, mean_resizing=True)
        except TypeError:
            base_model.resize_token_embeddings(new_vocab_size)

    ids = {tok: int(tokenizer.convert_tokens_to_ids(tok)) for tok in TASTE_TOKENS}
    ids["orig_vocab_size"] = min(orig_vocab_size, min(ids[t] for t in TASTE_TOKENS))
    return ids


class QwenTasteModel(nn.Module):
    """Wraps Qwen3_5ForConditionalGeneration with bidirectional taste input/output."""

    def __init__(
        self,
        base_model: nn.Module,
        tokenizer: Any,
        num_soft_tokens: int = DEFAULT_TASTE_SOFT_TOKENS,
        taste_loss_weight: float = 1.0,
        frozen_pom_model: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.tokenizer = tokenizer
        self.num_soft_tokens = num_soft_tokens
        self.taste_loss_weight = float(taste_loss_weight)

        tok_ids = register_taste_tokens(base_model, tokenizer)
        self.orig_vocab_size = tok_ids["orig_vocab_size"]
        self.taste_start_id = tok_ids[TASTE_START_TOKEN]
        self.taste_in_id = tok_ids[TASTE_IN_TOKEN]
        self.taste_end_id = tok_ids[TASTE_END_TOKEN]
        self.taste_out_id = tok_ids[TASTE_OUT_TOKEN]

        hidden_size = _get_hidden_size(base_model)
        self.hidden_size = hidden_size

        # Match TasteEncoder output scale to the pretrained embedding RMS so initial
        # soft tokens sit natively inside Qwen3.5's residual distribution.
        emb_w = base_model.get_input_embeddings().weight
        with torch.no_grad():
            embed_rms = float(emb_w[: self.orig_vocab_size].float().pow(2).mean().sqrt().item())
        embed_rms = max(embed_rms, 1e-3)

        self.taste_encoder = TasteEncoder(
            hidden_size=hidden_size,
            num_soft_tokens=num_soft_tokens,
            init_scale=embed_rms,
        )
        self.taste_decoder = TasteDecoder(hidden_size=hidden_size)

        # Tiny (4, hidden_size) parameter for the 4 new taste tokens (tied across input
        # embeddings and lm_head via hooks), keeping the 635M-param base embed_tokens frozen
        # so AdamW uses ~40 KB instead of ~5+ GB of VRAM!
        n_new = max(1, int(emb_w.shape[0]) - self.orig_vocab_size)
        self.new_token_embeds = nn.Parameter(emb_w[self.orig_vocab_size : self.orig_vocab_size + n_new].detach().float().clone())

        # Optional frozen POM model for 138D descriptor consistency loss on <|taste_out|>.
        self.frozen_pom_model = frozen_pom_model
        if self.frozen_pom_model is not None:
            self.frozen_pom_model.eval()
            for p in self.frozen_pom_model.parameters():
                p.requires_grad_(False)

        self._is_peft: bool = False

    def sync_new_token_embeds_to_base(self) -> None:
        """Mirror learned 4-row embeddings into base_model.embed_tokens (and tied lm_head)."""
        emb_w = self.base_model.get_input_embeddings().weight
        n_new = self.new_token_embeds.shape[0]
        with torch.no_grad():
            emb_w[self.orig_vocab_size : self.orig_vocab_size + n_new].copy_(
                self.new_token_embeds.detach().to(device=emb_w.device, dtype=emb_w.dtype)
            )

    def freeze_for_stage1(self) -> None:
        """Stage 1: Freeze ALL base_model params; train TasteEncoder, TasteDecoder, and 4 new token rows."""
        for p in self.base_model.parameters():
            p.requires_grad_(False)
        for p in self.taste_encoder.parameters():
            p.requires_grad_(True)
        for p in self.taste_decoder.parameters():
            p.requires_grad_(True)
        self.new_token_embeds.requires_grad_(True)

    def enable_lora_for_stage2(
        self,
        r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        target_modules: Sequence[str] = (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj_qkv",
            "out_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
    ) -> None:
        """Stage 2: Attach LoRA to language projections + keep adapters & 4 new tokens trainable."""
        from peft import LoraConfig, TaskType, get_peft_model

        if not self._is_peft:
            self.sync_new_token_embeds_to_base()
            # Only match language_model modules (keep vision encoder frozen).
            mod_names = [n for n, _ in self.base_model.named_modules() if "visual" not in n]
            present = [t for t in target_modules if any(n.endswith(f".{t}") or n == t for n in mod_names)]
            if not present:
                raise ValueError(f"None of target_modules={target_modules} found in base_model.")
            cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=present,
                bias="none",
            )
            self.base_model = get_peft_model(self.base_model, cfg)
            self._is_peft = True

        for p in self.taste_encoder.parameters():
            p.requires_grad_(True)
        for p in self.taste_decoder.parameters():
            p.requires_grad_(True)
        self.new_token_embeds.requires_grad_(True)

    def _get_lm_head(self) -> nn.Module:
        if hasattr(self.base_model, "get_output_embeddings"):
            head = self.base_model.get_output_embeddings()
            if head is not None:
                return head
        if hasattr(self.base_model, "lm_head"):
            return self.base_model.lm_head
        raise AttributeError("Could not locate lm_head on base_model.")

    @contextlib.contextmanager
    def _taste_hooks_context(
        self,
        taste_in_vecs: torch.Tensor | None,
        taste_in_masks: torch.Tensor | None,
        capture_last_hidden: bool = False,
    ):
        """Hook embed_tokens (inject 4 new tokens + soft taste tokens) and lm_head (tied new logits + capture hidden)."""
        cutoff = self.orig_vocab_size
        taste_in_id = self.taste_in_id
        new_emb = self.new_token_embeds
        flat_soft = None
        if taste_in_vecs is not None and taste_in_vecs.numel() > 0:
            soft_tokens = self.taste_encoder(taste_in_vecs, taste_in_masks)  # (N, K, H)
            flat_soft = soft_tokens.reshape(-1, self.hidden_size)
        consumed = {"done": False}
        captured: dict[str, torch.Tensor | None] = {"last_hidden": None}

        def _embed_hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
            if not inputs:
                return output
            ids = inputs[0]
            out = output

            # 1) Route the 4 new taste tokens through the lightweight trainable parameter.
            new_mask = ids >= cutoff
            if new_mask.any():
                rel_idx = (ids[new_mask] - cutoff).clamp(0, new_emb.shape[0] - 1)
                new_vals = new_emb[rel_idx].to(dtype=out.dtype)
                out = out.masked_scatter(new_mask.unsqueeze(-1).expand_as(out), new_vals)
            elif torch.is_grad_enabled() and new_emb.requires_grad:
                # Keep autograd graph attached for gradient checkpointing even if a batch has no taste tokens.
                out = out + new_emb.sum().to(dtype=out.dtype) * 0.0

            # 2) Scatter TasteEncoder soft tokens into <|taste_in|> slots (prefill step).
            if flat_soft is not None and not consumed["done"]:
                in_mask = ids == taste_in_id
                n_slots = int(in_mask.sum().item())
                if n_slots > 0:
                    if n_slots != flat_soft.size(0):
                        raise ValueError(
                            f"Mismatch between <|taste_in|> token count ({n_slots}) and "
                            f"TasteEncoder soft tokens ({flat_soft.size(0)} = {taste_in_vecs.size(0)} x {self.num_soft_tokens})."
                        )
                    consumed["done"] = True
                    out = out.masked_scatter(in_mask.unsqueeze(-1).expand_as(out), flat_soft.to(dtype=out.dtype))
            return out

        def _lm_head_hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
            if not inputs:
                return output
            hidden = inputs[0]
            if capture_last_hidden:
                captured["last_hidden"] = hidden
            # Compute tied logits for the 4 new token columns through self.new_token_embeds.
            new_logits = torch.nn.functional.linear(hidden, new_emb.to(device=hidden.device, dtype=hidden.dtype))
            return torch.cat([output[..., :cutoff], new_logits], dim=-1)

        h_emb = self.base_model.get_input_embeddings().register_forward_hook(_embed_hook)
        h_head = self._get_lm_head().register_forward_hook(_lm_head_hook)
        try:
            yield captured
        finally:
            h_emb.remove()
            h_head.remove()

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        taste_in_vecs: torch.Tensor | None = None,
        taste_in_masks: torch.Tensor | None = None,
        taste_out_vecs: torch.Tensor | None = None,
        taste_out_masks: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> QwenTasteOutput:
        call_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "output_hidden_states": False,
            "return_dict": True,
            **kwargs,
        }
        if pixel_values is not None:
            call_kwargs["pixel_values"] = pixel_values
        if image_grid_thw is not None:
            call_kwargs["image_grid_thw"] = image_grid_thw
        if mm_token_type_ids is not None:
            call_kwargs["mm_token_type_ids"] = mm_token_type_ids

        with self._taste_hooks_context(taste_in_vecs, taste_in_masks, capture_last_hidden=True) as cap:
            outputs = self.base_model(**call_kwargs)

        lm_loss = outputs.loss
        last_hidden = cap["last_hidden"]
        if last_hidden is None:
            raise RuntimeError("lm_head hook failed to capture final hidden states.")

        out_mask = input_ids == self.taste_out_id
        if labels is not None:
            # Exclude <|taste_out|> mentions inside system/user prompt!
            out_mask = out_mask & (labels != -100)

        pred_aroma = pred_taste = pred_texture = None
        taste_loss: torch.Tensor | None = None
        metrics: dict[str, torch.Tensor] = {}

        n_out = int(out_mask.sum().item())
        if n_out > 0:
            out_hidden = last_hidden[out_mask]  # (M, H)
            pred_aroma, pred_taste_logits, pred_texture_logits = self.taste_decoder(out_hidden)
            pred_taste = torch.sigmoid(pred_taste_logits)
            pred_texture = torch.sigmoid(pred_texture_logits)

            if taste_out_vecs is not None and taste_out_vecs.size(0) == n_out:
                taste_loss, metrics = compute_taste_loss(
                    pred_aroma=pred_aroma,
                    pred_taste_logits=pred_taste_logits,
                    pred_texture_logits=pred_texture_logits,
                    target_vecs=taste_out_vecs,
                    target_masks=taste_out_masks,
                    frozen_pom_model=self.frozen_pom_model,
                )

        if lm_loss is not None and taste_loss is not None:
            total_loss = lm_loss + self.taste_loss_weight * taste_loss
        elif lm_loss is not None:
            total_loss = lm_loss
        else:
            total_loss = taste_loss

        return QwenTasteOutput(
            loss=total_loss,
            lm_loss=lm_loss,
            taste_loss=taste_loss,
            metrics=metrics,
            logits=outputs.logits,
            pred_aroma=pred_aroma,
            pred_taste=pred_taste,
            pred_texture=pred_texture,
        )

    @torch.no_grad()
    def generate_with_taste(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        taste_in: Sequence[UnifiedFlavorVector] | None = None,
        max_new_tokens: int = 192,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
        repetition_penalty: float = 1.12,
        force_emit_taste: bool = False,
        **gen_kwargs: Any,
    ) -> tuple[str, list[UnifiedFlavorVector], torch.LongTensor]:
        """Generate text and automatically decode any emitted <|taste_out|> into UnifiedFlavorVectors."""
        device = next(self.taste_encoder.parameters()).device
        self.sync_new_token_embeds_to_base()
        input_ids = input_ids.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        taste_in_vecs = taste_in_masks = None
        if taste_in:
            taste_in_vecs = torch.from_numpy(np.stack([v.normalized().to_array() for v in taste_in])).to(device)
            taste_in_masks = torch.from_numpy(np.stack([v.mask_array() for v in taste_in])).to(device)

        eos_ids = []
        if self.tokenizer.eos_token_id is not None:
            eos_ids.append(int(self.tokenizer.eos_token_id))
        vocab = self.tokenizer.get_vocab() if hasattr(self.tokenizer, "get_vocab") else {}
        if "<|im_end|>" in vocab:
            im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in eos_ids:
                eos_ids.append(im_end_id)

        call_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            **gen_kwargs,
        }
        if repetition_penalty and repetition_penalty != 1.0 and "repetition_penalty" not in call_kwargs:
            call_kwargs["repetition_penalty"] = float(repetition_penalty)
        if eos_ids and "eos_token_id" not in call_kwargs:
            call_kwargs["eos_token_id"] = eos_ids if len(eos_ids) > 1 else eos_ids[0]
        if do_sample:
            call_kwargs["temperature"] = temperature
            call_kwargs["top_p"] = top_p
        if pixel_values is not None:
            call_kwargs["pixel_values"] = pixel_values.to(device)
        if image_grid_thw is not None:
            call_kwargs["image_grid_thw"] = image_grid_thw.to(device)
        if mm_token_type_ids is not None:
            call_kwargs["mm_token_type_ids"] = mm_token_type_ids.to(device)

        with self._taste_hooks_context(taste_in_vecs, taste_in_masks, capture_last_hidden=False):
            full_ids = self.base_model.generate(**call_kwargs)

        prompt_len = input_ids.shape[1]
        gen_ids = full_ids[:, prompt_len:]
        reply = self.tokenizer.decode(gen_ids[0], skip_special_tokens=False)
        for eos_tok in (self.tokenizer.eos_token, "<|im_end|>", "<|endoftext|>"):
            if eos_tok:
                reply = reply.replace(eos_tok, "")
        reply = reply.strip()

        emitted_vectors: list[UnifiedFlavorVector] = []
        gen_out_positions = (gen_ids[0] == self.taste_out_id).nonzero(as_tuple=True)[0]
        decode_ids = full_ids
        if gen_out_positions.numel() == 0 and force_emit_taste:
            # Fallback: strip trailing EOS/im_end, append connector + <|taste_out|>, and decode hidden state.
            clean_gen = gen_ids[0].tolist()
            stop_set = set(eos_ids)
            while clean_gen and clean_gen[-1] in stop_set:
                clean_gen.pop()
            suffix_ids = self.tokenizer.encode("，对应风味向量为 ", add_special_tokens=False) + [self.taste_out_id]
            new_gen = torch.tensor([clean_gen + suffix_ids], dtype=full_ids.dtype, device=device)
            decode_ids = torch.cat([input_ids, new_gen], dim=1)
            gen_out_positions = torch.tensor([len(clean_gen) + len(suffix_ids) - 1], dtype=torch.long, device=device)
            reply = f"{reply} {TASTE_OUT_TOKEN}".strip()

        if gen_out_positions.numel() > 0:
            fwd_kwargs: dict[str, Any] = {
                "input_ids": decode_ids,
                "attention_mask": torch.ones_like(decode_ids),
                "output_hidden_states": False,
                "return_dict": True,
            }
            if pixel_values is not None:
                fwd_kwargs["pixel_values"] = pixel_values.to(device)
            if image_grid_thw is not None:
                fwd_kwargs["image_grid_thw"] = image_grid_thw.to(device)
                if mm_token_type_ids is not None:
                    mm_prompt = mm_token_type_ids.to(device)
                    pad_len = decode_ids.shape[1] - mm_prompt.shape[1]
                    if pad_len > 0:
                        mm_pad = torch.zeros(
                            (mm_prompt.shape[0], pad_len), dtype=mm_prompt.dtype, device=device
                        )
                        fwd_kwargs["mm_token_type_ids"] = torch.cat([mm_prompt, mm_pad], dim=1)
                    else:
                        fwd_kwargs["mm_token_type_ids"] = mm_prompt[:, : decode_ids.shape[1]]
                else:
                    img_tok_id = getattr(self.base_model.config, "image_token_id", None)
                    if img_tok_id is not None:
                        fwd_kwargs["mm_token_type_ids"] = (decode_ids == int(img_tok_id)).to(dtype=torch.int32)
            with self._taste_hooks_context(taste_in_vecs, taste_in_masks, capture_last_hidden=True) as cap:
                self.base_model(**fwd_kwargs)
            last_h = cap["last_hidden"][0, prompt_len + gen_out_positions]
            p_a, p_t_log, p_x_log = self.taste_decoder(last_h)
            p_a_np = p_a.cpu().numpy()
            p_t_np = torch.sigmoid(p_t_log).cpu().numpy()
            p_x_np = torch.sigmoid(p_x_log).cpu().numpy()
            for i in range(p_a_np.shape[0]):
                emitted_vectors.append(
                    UnifiedFlavorVector(
                        aroma=p_a_np[i],
                        taste=p_t_np[i],
                        texture=p_x_np[i],
                        has_aroma=True,
                        has_taste=True,
                        has_texture=True,
                    ).normalized()
                )

        return reply, emitted_vectors, gen_ids

    def save_taste_checkpoint(self, save_dir: str | Path) -> Path:
        """Save lightweight adapters + 4 new token rows + optional PEFT LoRA (~20-50 MB)."""
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.sync_new_token_embeds_to_base()
        torch.save(
            {"config": self.taste_encoder.config, "state_dict": self.taste_encoder.state_dict()},
            out / "taste_encoder.pt",
        )
        torch.save(
            {"config": self.taste_decoder.config, "state_dict": self.taste_decoder.state_dict()},
            out / "taste_decoder.pt",
        )
        new_rows = self.new_token_embeds.detach().cpu().clone()
        torch.save({"orig_vocab_size": self.orig_vocab_size, "new_rows": new_rows}, out / "new_token_embeds.pt")

        if self._is_peft and hasattr(self.base_model, "save_pretrained"):
            self.base_model.save_pretrained(out / "lora_adapter")

        meta = {
            "num_soft_tokens": self.num_soft_tokens,
            "hidden_size": self.hidden_size,
            "orig_vocab_size": self.orig_vocab_size,
            "taste_tokens": list(TASTE_TOKENS),
            "is_peft": self._is_peft,
        }
        (out / "taste_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out

    def load_taste_checkpoint(self, save_dir: str | Path, load_lora: bool = True) -> None:
        """Restore saved adapters, 4 new token rows, and optional PEFT LoRA weights."""
        p = Path(save_dir)
        dev = next(self.taste_encoder.parameters()).device
        enc_ckpt = torch.load(p / "taste_encoder.pt", map_location=dev, weights_only=False)
        dec_ckpt = torch.load(p / "taste_decoder.pt", map_location=dev, weights_only=False)
        self.taste_encoder.load_state_dict(enc_ckpt["state_dict"], strict=True)
        self.taste_decoder.load_state_dict(dec_ckpt["state_dict"], strict=True)

        emb_ckpt = torch.load(p / "new_token_embeds.pt", map_location=dev, weights_only=False)
        with torch.no_grad():
            self.new_token_embeds.copy_(emb_ckpt["new_rows"].to(device=dev, dtype=self.new_token_embeds.dtype))
        self.sync_new_token_embeds_to_base()

        lora_dir = p / "lora_adapter"
        if load_lora and lora_dir.exists():
            if not self._is_peft:
                from peft import PeftModel

                self.base_model = PeftModel.from_pretrained(self.base_model, lora_dir, is_trainable=False)
                self._is_peft = True
            else:
                from peft import load_peft_weights, set_peft_model_state_dict

                adapters_weights = load_peft_weights(str(lora_dir))
                set_peft_model_state_dict(self.base_model, adapters_weights)
