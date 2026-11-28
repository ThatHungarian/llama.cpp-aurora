from __future__ import annotations

from typing import Iterable, TYPE_CHECKING

from .base import ModelBase, TextModel, gguf

if TYPE_CHECKING:
    from torch import Tensor


@ModelBase.register("Aurora2ForCausalLM")
@ModelBase.example("AuroraAI-Research/Aurora2-400M-A20M")
class Aurora2Model(TextModel):
    model_arch = gguf.MODEL_ARCH.AURORA2

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_rope_dimension_count(self.find_hparam(["head_dim"]))

        self.gguf_writer.add_embedding_length(self.find_hparam(["d_model", "hidden_size"]))
        self.gguf_writer.add_feed_forward_length(self.find_hparam(["ffn_dim"]))
        self.gguf_writer.add_expert_used_count(1)
        self.gguf_writer.add_expert_shared_feed_forward_length(self.find_hparam(["ffn_shared_dim"]))

        self.gguf_writer.add_ngram_embedding_sizes(self.find_hparam(["ngram_sizes"]))
        self.gguf_writer.add_ngram_embedding_length(self.find_hparam(["ngram_dim"]))
        self.gguf_writer.add_ngram_embedding_bucket_count(self.find_hparam(["ngram_buckets"]))
        self.gguf_writer.add_ngram_embedding_seed(self.find_hparam(["ngram_seed"]))

        self.gguf_writer.add_attention_gate_input_length(self.find_hparam(["gate_dim"]))
        self.gguf_writer.add_final_logit_softcapping(self.find_hparam(["logit_softcap"]))

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # the output head is the token embedding, a separately saved copy is never read
        if name == "lm_head.weight":
            return

        T = gguf.MODEL_TENSOR
        key = name.removeprefix("model.")

        if bid is None:
            if key == "ng_emb":
                # (n_sizes, buckets, dim) -> (n_sizes * buckets, dim)
                yield self.format_tensor_name(T.PER_LAYER_TOKEN_EMBD), data_torch.flatten(0, 1)
                return
            simple = {
                "tok_emb.weight": T.TOKEN_EMBD,
                "ng_proj": T.NGRAM_EMBD_PROJ,
                "ng_gate": T.NGRAM_EMBD_GATE,
                "final_norm": T.OUTPUT_NORM,
            }
            if key not in simple:
                raise ValueError(f"unexpected tensor {name!r}")
            yield self.format_tensor_name(simple[key]), data_torch
            return

        key = key.removeprefix(f"blocks.{bid}.")

        if key in ("s13", "w13"):
            # the first half along the output dim is the SiLU gate, the second half the up projection
            gate, up = data_torch.chunk(2, dim=-2)
            shared = key == "s13"
            yield self.format_tensor_name(T.FFN_GATE_SHEXP if shared else T.FFN_GATE_EXP, bid), gate.contiguous()
            yield self.format_tensor_name(T.FFN_UP_SHEXP if shared else T.FFN_UP_EXP, bid), up.contiguous()
            return

        if key == "router_b":
            yield self.format_tensor_name(T.FFN_GATE_INP, bid, suffix=".bias"), data_torch
            return

        if key in ("q_norm", "k_norm"):
            # per-head weights, flattened so that they are not treated as quantizable matrices
            data_torch = data_torch.flatten()

        per_layer = {
            "ln1": T.ATTN_NORM,
            "ln2": T.FFN_NORM,
            "wq": T.ATTN_Q,
            "wk": T.ATTN_K,
            "wv": T.ATTN_V,
            "wo": T.ATTN_OUT,
            "q_norm": T.ATTN_Q_NORM,
            "k_norm": T.ATTN_K_NORM,
            "router_w": T.FFN_GATE_INP,
            "s2": T.FFN_DOWN_SHEXP,
            "w2": T.FFN_DOWN_EXP,
            "lam": T.ATTN_SKIP_MIX,
            "ag_w": T.ATTN_HEAD_GATE,
            "vl": T.ATTN_VALUE_MIX,
        }
        if key not in per_layer:
            raise ValueError(f"unexpected tensor {name!r}")
        yield self.format_tensor_name(per_layer[key], bid), data_torch
