#include "arabic_cmd.h"
#include "arabic_cmd_model.h"

#include <math.h>
#include <string.h>

#ifdef __has_include
#if __has_include("esp_timer.h")
#include "esp_timer.h"
#define GET_TIME_US() esp_timer_get_time()
#endif
#endif

#ifndef GET_TIME_US
#include <time.h>
static int64_t fallback_time_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000LL + (int64_t)ts.tv_nsec / 1000LL;
}
#define GET_TIME_US() fallback_time_us()
#endif

static void layer_norm_inplace(float *vec, int dim, const float *gamma, const float *beta) {
    float sum = 0.0f;
    for (int i = 0; i < dim; i++) {
        sum += vec[i];
    }
    float mean = sum / (float)dim;
    float var = 0.0f;
    for (int i = 0; i < dim; i++) {
        float diff = vec[i] - mean;
        var += diff * diff;
    }
    float inv_std = 1.0f / sqrtf(var / (float)dim + ARABIC_CMD_LAYER_NORM_EPS);
    for (int i = 0; i < dim; i++) {
        vec[i] = ((vec[i] - mean) * inv_std) * gamma[i] + beta[i];
    }
}

#if ARABIC_CMD_USE_INT8
static void linear_i8(float *out, int out_dim, const float *in, int in_dim,
                      const int8_t *w, const float *scale, const float *bias) {
    for (int r = 0; r < out_dim; r++) {
        const int8_t *row = w + (size_t)r * (size_t)in_dim;
        float acc = 0.0f;
        for (int c = 0; c < in_dim; c++) {
            acc += in[c] * (float)row[c];
        }
        out[r] = acc * scale[r] + bias[r];
    }
}
#else
static void linear_f32(float *out, int out_dim, const float *in, int in_dim,
                       const float *w, const float *bias) {
    for (int r = 0; r < out_dim; r++) {
        const float *row = w + (size_t)r * (size_t)in_dim;
        float acc = bias[r];
        for (int c = 0; c < in_dim; c++) {
            acc += in[c] * row[c];
        }
        out[r] = acc;
    }
}
#endif

static int softmax_argmax(const float *logits, int n, float *max_prob_out) {
    float mx = logits[0];
    int best = 0;
    for (int i = 1; i < n; i++) {
        if (logits[i] > mx) {
            mx = logits[i];
            best = i;
        }
    }
    float denom = 0.0f;
    for (int i = 0; i < n; i++) {
        denom += expf(logits[i] - mx);
    }
    *max_prob_out = 1.0f / denom;
    return best;
}

arabic_cmd_err_t arabic_cmd_infer_tokens(const uint16_t *ids, int token_count,
                                         arabic_cmd_workspace_t *ws, arabic_cmd_result_t *out) {
    if (!ids || !ws || !out || token_count <= 0 || token_count > ARABIC_CMD_MAX_TOKENS) {
        return ARABIC_CMD_ERR_INVALID_ARG;
    }

    const int D = ARABIC_CMD_D_MODEL;
    const int H = ARABIC_CMD_HEADS;
    const int HD = ARABIC_CMD_HEAD_DIM;
    const int FF = ARABIC_CMD_FF_DIM;
    const float attn_scale = 1.0f / sqrtf((float)HD);

    /* 1. Token + Positional Embeddings */
    for (int t = 0; t < token_count; t++) {
        uint16_t tid = ids[t];
        if (tid >= ARABIC_CMD_VOCAB_SIZE) {
            tid = ARABIC_CMD_UNK_ID;
        }
        float *dst = ws->x + t * D;
#if ARABIC_CMD_USE_INT8
        const int8_t *tw = g_w_tokens_i8 + (size_t)tid * D;
        const int8_t *pw = g_w_positions_i8 + (size_t)t * D;
        const float ts = g_s_tokens[tid];
        const float ps = g_s_positions[t];
        for (int d = 0; d < D; d++) {
            dst[d] = (float)tw[d] * ts + (float)pw[d] * ps;
        }
#else
        const float *tw = g_w_tokens_f32 + (size_t)tid * D;
        const float *pw = g_w_positions_f32 + (size_t)t * D;
        for (int d = 0; d < D; d++) {
            dst[d] = tw[d] + pw[d];
        }
#endif
    }

    /* 2. Transformer Encoder Blocks (Post-LN, matching PyTorch nn.TransformerEncoderLayer) */
    for (int l = 0; l < ARABIC_CMD_LAYERS; l++) {
        /* 2a. Q, K, V projections */
        for (int t = 0; t < token_count; t++) {
#if ARABIC_CMD_USE_INT8
            linear_i8(ws->qkv, 3 * D, ws->x + t * D, D, g_w_in_proj_i8[l], g_s_in_proj[l], g_b_in_proj[l]);
#else
            linear_f32(ws->qkv, 3 * D, ws->x + t * D, D, g_w_in_proj_f32[l], g_b_in_proj[l]);
#endif
            memcpy(ws->q + t * D, ws->qkv, (size_t)D * sizeof(float));
            memcpy(ws->k + t * D, ws->qkv + D, (size_t)D * sizeof(float));
            memcpy(ws->v + t * D, ws->qkv + 2 * D, (size_t)D * sizeof(float));
        }

        /* 2b. Multi-Head Self-Attention (ignoring any PAD tokens if present) */
        for (int t = 0; t < token_count; t++) {
            if (ids[t] == ARABIC_CMD_PAD_ID) {
                memset(ws->attn + t * D, 0, (size_t)D * sizeof(float));
                continue;
            }
            for (int h = 0; h < H; h++) {
                const float *q_vec = ws->q + t * D + h * HD;
                float max_s = -1.0e30f;
                for (int s = 0; s < token_count; s++) {
                    if (ids[s] == ARABIC_CMD_PAD_ID) {
                        ws->scores[s] = -1.0e30f;
                        continue;
                    }
                    const float *k_vec = ws->k + s * D + h * HD;
                    float dot = 0.0f;
                    for (int d = 0; d < HD; d++) {
                        dot += q_vec[d] * k_vec[d];
                    }
                    float sc = dot * attn_scale;
                    ws->scores[s] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum_exp = 0.0f;
                for (int s = 0; s < token_count; s++) {
                    if (ids[s] == ARABIC_CMD_PAD_ID) {
                        ws->scores[s] = 0.0f;
                    } else {
                        ws->scores[s] = expf(ws->scores[s] - max_s);
                        sum_exp += ws->scores[s];
                    }
                }
                float inv_sum = 1.0f / sum_exp;
                float *out_h = ws->attn + t * D + h * HD;
                for (int d = 0; d < HD; d++) {
                    out_h[d] = 0.0f;
                }
                for (int s = 0; s < token_count; s++) {
                    float w_prob = ws->scores[s] * inv_sum;
                    if (w_prob == 0.0f) continue;
                    const float *v_vec = ws->v + s * D + h * HD;
                    for (int d = 0; d < HD; d++) {
                        out_h[d] += w_prob * v_vec[d];
                    }
                }
            }
        }

        /* 2c. Output projection + Residual + LayerNorm1, then FFN(ReLU) + Residual + LayerNorm2 */
        for (int t = 0; t < token_count; t++) {
#if ARABIC_CMD_USE_INT8
            linear_i8(ws->proj, D, ws->attn + t * D, D, g_w_out_proj_i8[l], g_s_out_proj[l], g_b_out_proj[l]);
#else
            linear_f32(ws->proj, D, ws->attn + t * D, D, g_w_out_proj_f32[l], g_b_out_proj[l]);
#endif
            float *xt = ws->x + t * D;
            for (int d = 0; d < D; d++) {
                xt[d] += ws->proj[d];
            }
            layer_norm_inplace(xt, D, g_w_norm1[l], g_b_norm1[l]);

#if ARABIC_CMD_USE_INT8
            linear_i8(ws->ff_hidden, FF, xt, D, g_w_lin1_i8[l], g_s_lin1[l], g_b_lin1[l]);
#else
            linear_f32(ws->ff_hidden, FF, xt, D, g_w_lin1_f32[l], g_b_lin1[l]);
#endif
            for (int d = 0; d < FF; d++) {
                if (ws->ff_hidden[d] < 0.0f) ws->ff_hidden[d] = 0.0f;
            }
#if ARABIC_CMD_USE_INT8
            linear_i8(ws->ff_out, D, ws->ff_hidden, FF, g_w_lin2_i8[l], g_s_lin2[l], g_b_lin2[l]);
#else
            linear_f32(ws->ff_out, D, ws->ff_hidden, FF, g_w_lin2_f32[l], g_b_lin2[l]);
#endif
            for (int d = 0; d < D; d++) {
                xt[d] += ws->ff_out[d];
            }
            layer_norm_inplace(xt, D, g_w_norm2[l], g_b_norm2[l]);
        }
    }

    /* 3. Masked Mean Pooling */
    memset(ws->pooled, 0, (size_t)D * sizeof(float));
    int valid_count = 0;
    for (int t = 0; t < token_count; t++) {
        if (ids[t] == ARABIC_CMD_PAD_ID) continue;
        const float *xt = ws->x + t * D;
        for (int d = 0; d < D; d++) {
            ws->pooled[d] += xt[d];
        }
        valid_count++;
    }
    if (valid_count > 0) {
        float inv_v = 1.0f / (float)valid_count;
        for (int d = 0; d < D; d++) {
            ws->pooled[d] *= inv_v;
        }
    }

    /* 4. Five Classification Heads */
    float l0[ARABIC_CMD_HEAD0_SIZE];
    float l1[ARABIC_CMD_HEAD1_SIZE];
    float l2[ARABIC_CMD_HEAD2_SIZE];
    float l3[ARABIC_CMD_HEAD3_SIZE];
    float l4[ARABIC_CMD_HEAD4_SIZE];
#if ARABIC_CMD_USE_INT8
    linear_i8(l0, ARABIC_CMD_HEAD0_SIZE, ws->pooled, D, g_w_head0_i8, g_s_head0, g_b_head0);
    linear_i8(l1, ARABIC_CMD_HEAD1_SIZE, ws->pooled, D, g_w_head1_i8, g_s_head1, g_b_head1);
    linear_i8(l2, ARABIC_CMD_HEAD2_SIZE, ws->pooled, D, g_w_head2_i8, g_s_head2, g_b_head2);
    linear_i8(l3, ARABIC_CMD_HEAD3_SIZE, ws->pooled, D, g_w_head3_i8, g_s_head3, g_b_head3);
    linear_i8(l4, ARABIC_CMD_HEAD4_SIZE, ws->pooled, D, g_w_head4_i8, g_s_head4, g_b_head4);
#else
    linear_f32(l0, ARABIC_CMD_HEAD0_SIZE, ws->pooled, D, g_w_head0_f32, g_b_head0);
    linear_f32(l1, ARABIC_CMD_HEAD1_SIZE, ws->pooled, D, g_w_head1_f32, g_b_head1);
    linear_f32(l2, ARABIC_CMD_HEAD2_SIZE, ws->pooled, D, g_w_head2_f32, g_b_head2);
    linear_f32(l3, ARABIC_CMD_HEAD3_SIZE, ws->pooled, D, g_w_head3_f32, g_b_head3);
    linear_f32(l4, ARABIC_CMD_HEAD4_SIZE, ws->pooled, D, g_w_head4_f32, g_b_head4);
#endif

    int idx0 = softmax_argmax(l0, ARABIC_CMD_HEAD0_SIZE, &out->head_probs[0]);
    int idx1 = softmax_argmax(l1, ARABIC_CMD_HEAD1_SIZE, &out->head_probs[1]);
    int idx2 = softmax_argmax(l2, ARABIC_CMD_HEAD2_SIZE, &out->head_probs[2]);
    int idx3 = softmax_argmax(l3, ARABIC_CMD_HEAD3_SIZE, &out->head_probs[3]);
    int idx4 = softmax_argmax(l4, ARABIC_CMD_HEAD4_SIZE, &out->head_probs[4]);

    float min_p = out->head_probs[0];
    for (int i = 1; i < 5; i++) {
        if (out->head_probs[i] < min_p) min_p = out->head_probs[i];
    }
    out->confidence = min_p;
    out->token_count = token_count;

    /* 5. Schema Null Rule, Number Rule, Installation & Capability Validation */
    out->status = (arabic_cmd_status_t)idx0;
    if (out->status != CMD_STATUS_OK) {
        out->action = CMD_ACTION_NONE;
        out->device = CMD_DEVICE_NONE;
        out->room = CMD_ROOM_NONE;
        out->number = -1;
        out->executable = false;
        out->reason = (out->status == CMD_STATUS_CLARIFY) ? CMD_REASON_CLARIFY : CMD_REASON_UNSUPPORTED;
    } else {
        out->action = (arabic_cmd_action_t)idx1;
        out->device = (arabic_cmd_device_t)idx2;
        out->room = (arabic_cmd_room_t)idx3;
        out->number = (idx4 >= 0 && idx4 < (ARABIC_CMD_HEAD4_SIZE - 1)) ? g_arabic_cmd_number_values[idx4] : -1;

        if (out->action >= CMD_ACTION_NONE || out->device >= CMD_DEVICE_NONE || out->room >= CMD_ROOM_NONE) {
            out->executable = false;
            out->reason = CMD_REASON_UNSUPPORTED;
        } else if (out->action == CMD_ACTION_SET && out->number < 0) {
            out->executable = false;
            out->reason = CMD_REASON_NUMBER_RULE;
        } else if (out->action != CMD_ACTION_SET && out->number >= 0) {
            out->executable = false;
            out->reason = CMD_REASON_NUMBER_RULE;
        } else if (!g_arabic_cmd_installed[out->device][out->room]) {
            out->executable = false;
            out->reason = CMD_REASON_NOT_INSTALLED;
        } else if ((g_arabic_cmd_action_mask[out->device] & (1u << (unsigned)out->action)) == 0u) {
            out->executable = false;
            out->reason = CMD_REASON_UNSUPPORTED_CAPABILITY;
        } else if (out->action == CMD_ACTION_SET &&
                   (out->number < g_arabic_cmd_num_min[out->device] || out->number > g_arabic_cmd_num_max[out->device])) {
            out->executable = false;
            out->reason = CMD_REASON_OUT_OF_RANGE;
        } else {
            out->executable = true;
            out->reason = CMD_REASON_EXECUTABLE;
        }
    }
    return ARABIC_CMD_OK;
}

arabic_cmd_err_t arabic_cmd_predict(const char *utf8_in, arabic_cmd_workspace_t *ws, arabic_cmd_result_t *out) {
    if (!utf8_in || !ws || !out) {
        return ARABIC_CMD_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    out->number = -1;
    int64_t t0 = GET_TIME_US();

    arabic_cmd_err_t err = arabic_cmd_normalize(utf8_in, out->normalized, sizeof(out->normalized));
    if (err != ARABIC_CMD_OK) {
        return err;
    }

    uint16_t ids[ARABIC_CMD_MAX_TOKENS];
    int token_count = 0;
    err = arabic_cmd_tokenize(out->normalized, ids, ARABIC_CMD_MAX_TOKENS, &token_count);
    if (err != ARABIC_CMD_OK) {
        return err;
    }

    err = arabic_cmd_infer_tokens(ids, token_count, ws, out);
    out->inference_us = GET_TIME_US() - t0;
    return err;
}

const char *arabic_cmd_status_str(arabic_cmd_status_t v) {
    static const char *const kNames[] = {"OK", "CLARIFY", "UNSUPPORTED"};
    return (v >= 0 && v <= CMD_STATUS_UNSUPPORTED) ? kNames[v] : "INVALID";
}

const char *arabic_cmd_action_str(arabic_cmd_action_t v) {
    static const char *const kNames[] = {"TURN_ON", "TURN_OFF", "SET", "INCREASE", "DECREASE", "null"};
    return (v >= 0 && v <= CMD_ACTION_NONE) ? kNames[v] : "INVALID";
}

const char *arabic_cmd_device_str(arabic_cmd_device_t v) {
    static const char *const kNames[] = {"LIGHT", "FAN", "AC", "TV", "BELL", "null"};
    return (v >= 0 && v <= CMD_DEVICE_NONE) ? kNames[v] : "INVALID";
}

const char *arabic_cmd_room_str(arabic_cmd_room_t v) {
    static const char *const kNames[] = {
        "LIVING_ROOM", "BEDROOM", "KIDS_ROOM", "KITCHEN", "BATHROOM",
        "ROOM1", "ROOM2", "ROOM3", "ROOM4", "null"
    };
    return (v >= 0 && v <= CMD_ROOM_NONE) ? kNames[v] : "INVALID";
}

const char *arabic_cmd_reason_str(arabic_cmd_reason_t v) {
    static const char *const kNames[] = {
        "EXECUTABLE", "NOT_INSTALLED", "CLARIFY", "UNSUPPORTED",
        "NUMBER_RULE", "UNSUPPORTED_CAPABILITY", "OUT_OF_RANGE"
    };
    return (v >= 0 && v <= CMD_REASON_OUT_OF_RANGE) ? kNames[v] : "INVALID";
}
