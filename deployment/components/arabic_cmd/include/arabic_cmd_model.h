#pragma once
#include <stdint.h>
#include <stddef.h>

#define ARABIC_CMD_RUN_NAME "encoder-seed37-20261127T141847360672Z"
#define ARABIC_CMD_NORM_VERSION "arabic-light-v1"
#define ARABIC_CMD_VOCAB_SIZE 373
#define ARABIC_CMD_NUM_MERGES 338
#define ARABIC_CMD_NUM_SINGLE_CHARS 30
#define ARABIC_CMD_NUM_NFKC 1695
#define ARABIC_CMD_PAD_ID 0
#define ARABIC_CMD_UNK_ID 1
#define ARABIC_CMD_BOS_ID 2
#define ARABIC_CMD_EOS_ID 3
#define ARABIC_CMD_MAX_TOKENS 48
#define ARABIC_CMD_D_MODEL 128
#define ARABIC_CMD_HEADS 4
#define ARABIC_CMD_HEAD_DIM 32
#define ARABIC_CMD_LAYERS 2
#define ARABIC_CMD_FF_DIM 256
#define ARABIC_CMD_LAYER_NORM_EPS 1.0e-5f

typedef struct {
    uint16_t cp;
    const char *utf8;
} arabic_cmd_nfkc_t;

typedef struct {
    const char *utf8;
    uint16_t id;
} arabic_cmd_char_vocab_t;

typedef struct {
    uint16_t left;
    uint16_t right;
    uint16_t merged;
} arabic_cmd_bpe_merge_t;

extern const arabic_cmd_nfkc_t g_arabic_cmd_nfkc[ARABIC_CMD_NUM_NFKC];
extern const arabic_cmd_char_vocab_t g_arabic_cmd_char_vocab[ARABIC_CMD_NUM_SINGLE_CHARS];
extern const arabic_cmd_bpe_merge_t g_arabic_cmd_merges[ARABIC_CMD_NUM_MERGES];
extern const uint8_t g_arabic_cmd_installed[3][5];

/* Weight tensor declarations (both INT8 and FP32 supported via ARABIC_CMD_USE_INT8) */
#if ARABIC_CMD_USE_INT8
extern const int8_t g_w_tokens_i8[ARABIC_CMD_VOCAB_SIZE * ARABIC_CMD_D_MODEL];
extern const float g_s_tokens[ARABIC_CMD_VOCAB_SIZE];
extern const int8_t g_w_positions_i8[ARABIC_CMD_MAX_TOKENS * ARABIC_CMD_D_MODEL];
extern const float g_s_positions[ARABIC_CMD_MAX_TOKENS];
extern const int8_t g_w_in_proj_i8[ARABIC_CMD_LAYERS][3 * ARABIC_CMD_D_MODEL * ARABIC_CMD_D_MODEL];
extern const float g_s_in_proj[ARABIC_CMD_LAYERS][3 * ARABIC_CMD_D_MODEL];
extern const int8_t g_w_out_proj_i8[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL * ARABIC_CMD_D_MODEL];
extern const float g_s_out_proj[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL];
extern const int8_t g_w_lin1_i8[ARABIC_CMD_LAYERS][ARABIC_CMD_FF_DIM * ARABIC_CMD_D_MODEL];
extern const float g_s_lin1[ARABIC_CMD_LAYERS][ARABIC_CMD_FF_DIM];
extern const int8_t g_w_lin2_i8[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL * ARABIC_CMD_FF_DIM];
extern const float g_s_lin2[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL];
extern const int8_t g_w_head0_i8[3 * ARABIC_CMD_D_MODEL];
extern const float g_s_head0[3];
extern const int8_t g_w_head1_i8[3 * ARABIC_CMD_D_MODEL];
extern const float g_s_head1[3];
extern const int8_t g_w_head2_i8[4 * ARABIC_CMD_D_MODEL];
extern const float g_s_head2[4];
extern const int8_t g_w_head3_i8[6 * ARABIC_CMD_D_MODEL];
extern const float g_s_head3[6];
#else
extern const float g_w_tokens_f32[ARABIC_CMD_VOCAB_SIZE * ARABIC_CMD_D_MODEL];
extern const float g_w_positions_f32[ARABIC_CMD_MAX_TOKENS * ARABIC_CMD_D_MODEL];
extern const float g_w_in_proj_f32[ARABIC_CMD_LAYERS][3 * ARABIC_CMD_D_MODEL * ARABIC_CMD_D_MODEL];
extern const float g_w_out_proj_f32[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL * ARABIC_CMD_D_MODEL];
extern const float g_w_lin1_f32[ARABIC_CMD_LAYERS][ARABIC_CMD_FF_DIM * ARABIC_CMD_D_MODEL];
extern const float g_w_lin2_f32[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL * ARABIC_CMD_FF_DIM];
extern const float g_w_head0_f32[3 * ARABIC_CMD_D_MODEL];
extern const float g_w_head1_f32[3 * ARABIC_CMD_D_MODEL];
extern const float g_w_head2_f32[4 * ARABIC_CMD_D_MODEL];
extern const float g_w_head3_f32[6 * ARABIC_CMD_D_MODEL];
#endif
extern const float g_b_in_proj[ARABIC_CMD_LAYERS][3 * ARABIC_CMD_D_MODEL];
extern const float g_b_out_proj[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL];
extern const float g_b_lin1[ARABIC_CMD_LAYERS][ARABIC_CMD_FF_DIM];
extern const float g_b_lin2[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL];
extern const float g_w_norm1[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL];
extern const float g_b_norm1[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL];
extern const float g_w_norm2[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL];
extern const float g_b_norm2[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL];
extern const float g_b_head0[3];
extern const float g_b_head1[3];
extern const float g_b_head2[4];
extern const float g_b_head3[6];
