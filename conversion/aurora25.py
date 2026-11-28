from __future__ import annotations

from typing import Iterable, TYPE_CHECKING

from .base import ModelBase, TextModel, gguf

if TYPE_CHECKING:
    from torch import Tensor


@ModelBase.register("Aurora2.5ForCausalLM", "Aurora25ForCausalLM")
@ModelBase.example("AuroraAI-Research/Aurora2.5-400M-A20M")
class Aurora25Model(TextModel):
    model_arch = gguf.MODEL_ARCH.AURORA25

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_rope_dimension_count(self.find_hparam(["head_dim"]))
        self.gguf_writer.add_rope_freq_base(self.find_hparam(["rope_base"]))

        self.gguf_writer.add_feed_forward_length(self.find_hparam(["expert_intermediate_size"]))
        self.gguf_writer.add_expert_shared_feed_forward_length(self.find_hparam(["shared_intermediate_size"]))

        self.gguf_writer.add_attention_gate_input_length(self.find_hparam(["gate_dim"]))
        self.gguf_writer.add_final_logit_softcapping(self.find_hparam(["logit_softcap"]))

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        # the original model keeps the attention gates in full precision
        if self.match_model_tensor_name(new_name, gguf.MODEL_TENSOR.ATTN_HEAD_GATE, bid):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        T = gguf.MODEL_TENSOR

        if bid is None:
            simple = {
                "tok_emb.weight": T.TOKEN_EMBD,
                "final_norm": T.OUTPUT_NORM,
            }
            if name not in simple:
                raise ValueError(f"unexpected tensor {name!r}")
            yield self.format_tensor_name(simple[name]), data_torch
            return

        key = name.removeprefix(f"blocks.{bid}.")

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

        if key == "router_bias":
            # only used to select the experts, not to weight them
            yield self.format_tensor_name(T.FFN_EXP_PROBS_B, bid, suffix=".bias"), data_torch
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
