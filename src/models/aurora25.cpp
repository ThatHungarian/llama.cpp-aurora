#include "models.h"

// ref: https://huggingface.co/AuroraAI-Research/Aurora2.5-400M-A20M modeling_aurora2.5.py

void llama_model_aurora25::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,           hparams.f_final_logit_softcapping, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp);
    ml.get_key(LLM_KV_ATTENTION_GATE_INPUT_LENGTH,       hparams.n_attn_gate_inp);

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_aurora25::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_ff_shexp    = hparams.n_ff_shexp;
    const int64_t n_gate        = hparams.n_attn_gate_inp;
    const int64_t n_embd_head   = hparams.n_embd_head_k();

    if (n_expert == 0 || n_expert_used == 0) {
        throw std::runtime_error("aurora25 requires n_expert > 0 and n_expert_used > 0");
    }
    if (n_gate == 0 || n_gate > n_embd) {
        throw std::runtime_error("invalid aurora25 attention gate input length");
    }

    // the output head reuses the token embedding
    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);
    output   = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_skip_mix = create_tensor(tn(LLM_TENSOR_ATTN_SKIP_MIX, "weight", i), {2}, 0);
        layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd_head*hparams.n_head(i), n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head*hparams.n_head(i), n_embd}, 0);

        // one weight per head and head dim, flattened so that quantization leaves it alone
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head*hparams.n_head(i)}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_gqa}, 0);

        layer.attn_head_gate = create_tensor(tn(LLM_TENSOR_ATTN_HEAD_GATE, "weight", i), {n_gate, hparams.n_head(i)}, 0);

        // the first layer has no earlier values to mix in
        if (i > 0) {
            layer.attn_value_mix = create_tensor(tn(LLM_TENSOR_ATTN_VALUE_MIX, "weight", i), {2}, 0);
        }

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        // shared expert
        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_shexp}, 0);
        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_shexp}, 0);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_shexp, n_embd}, 0);

        // routed experts
        layer.ffn_gate_inp   = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_gate_inp_b = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "bias",   i), {n_expert}, 0);

        // added to the router logits for expert selection only
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), {n_expert}, 0);

        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff,   n_expert}, 0);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff,   n_expert}, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff,   n_embd, n_expert}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_aurora25::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_aurora25::graph::graph(const llama_model_aurora25 & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_k();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_v());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // every layer mixes the embeddings back into the residual stream
    ggml_tensor * inp_skip = inpL;

    // values of the first layer, mixed into the values of the later layers
    ggml_tensor * v_first = nullptr;

    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        // residual mix
        ggml_tensor * skip_mix = layer.attn_skip_mix;
        inpL = ggml_add(ctx0,
                ggml_mul(ctx0, inpL,     ggml_view_1d(ctx0, skip_mix, 1, 0)),
                ggml_mul(ctx0, inp_skip, ggml_view_1d(ctx0, skip_mix, 1, ggml_element_size(skip_mix))));
        cb(inpL, "attn_skip_mix", il);

        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self_attention
        {
            // the head gates read the first features of the normalized input
            ggml_tensor * gate_inp = ggml_cont(ctx0,
                    ggml_view_2d(ctx0, cur, hparams.n_attn_gate_inp, cur->ne[1], cur->nb[1], 0));

            auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur,
                    n_embd_head, n_head,
                    n_embd_head, n_head_kv,
                    n_embd_head, n_head_kv,
                    il, false);
            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            if (il == 0) {
                v_first = Vcur;
            } else {
                ggml_tensor * mix = layer.attn_value_mix;
                Vcur = ggml_add(ctx0,
                        ggml_mul(ctx0, Vcur,    ggml_view_1d(ctx0, mix, 1, 0)),
                        ggml_mul(ctx0, v_first, ggml_view_1d(ctx0, mix, 1, ggml_element_size(mix))));
                cb(Vcur, "Vcur_mixed", il);
            }

            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

            // QK-norm with a separate weight per head
            Qcur = ggml_rms_norm(ctx0, Qcur, hparams.f_norm_rms_eps);
            Qcur = ggml_mul(ctx0, Qcur, ggml_reshape_3d(ctx0, layer.attn_q_norm, n_embd_head, n_head, 1));
            cb(Qcur, "Qcur_normed", il);

            Kcur = ggml_rms_norm(ctx0, Kcur, hparams.f_norm_rms_eps);
            Kcur = ggml_mul(ctx0, Kcur, ggml_reshape_3d(ctx0, layer.attn_k_norm, n_embd_head, n_head_kv, 1));
            cb(Kcur, "Kcur_normed", il);

            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);

            // wo is applied after the head gates
            cur = build_attn(inp_attn,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);

            // per-head output gate in (0, 2)
            ggml_tensor * gate = build_lora_mm(layer.attn_head_gate, gate_inp); // [n_head, n_tokens]
            gate = ggml_scale(ctx0, ggml_sigmoid(ctx0, gate), 2.0f);
            cb(gate, "attn_head_gate", il);

            cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);
            cur = ggml_mul(ctx0, cur, ggml_reshape_3d(ctx0, gate, 1, n_head, n_tokens));
            cur = ggml_reshape_2d(ctx0, cur, n_embd_head*n_head, n_tokens);

            cur = build_lora_mm(layer.wo, cur);
            cb(cur, "attn_out", il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        ggml_tensor * ffn_norm = build_norm(ffn_inp, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(ffn_norm, "ffn_norm", il);

        // shared expert
        ggml_tensor * shexp = build_ffn(ffn_norm,
                layer.ffn_up_shexp,   NULL,
                layer.ffn_gate_shexp, NULL,
                layer.ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(shexp, "ffn_shexp", il);

        // routed experts
        // note: the selection bias is not part of the expert weights
        ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, ffn_norm);
        logits = ggml_add(ctx0, logits, layer.ffn_gate_inp_b);
        cb(logits, "ffn_moe_logits_biased", il);

        ggml_tensor * selection = ggml_add(ctx0, logits, layer.ffn_exp_probs_b);
        cb(selection, "ffn_moe_selection", il);

        ggml_tensor * selected_experts = ggml_argsort_top_k(ctx0, selection, n_expert_used); // [n_expert_used, n_tokens]

        // a softmax over the logits of the selected experts equals their renormalized probabilities
        ggml_tensor * moe = build_moe_ffn(ffn_norm,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                nullptr,
                n_expert, n_expert_used,
                LLM_FFN_SILU, false,
                hparams.expert_weights_scale,
                LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT,
                il,
                logits,
                nullptr,
                selected_experts);
        cb(moe, "ffn_moe_out", il);

        cur = ggml_add(ctx0, ffn_inp, shexp);
        cur = ggml_add(ctx0, cur, moe);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // tied output head
    cur = build_lora_mm(model.output, cur);

    // final logit soft-capping
    if (hparams.f_final_logit_softcapping > 0.0f) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
