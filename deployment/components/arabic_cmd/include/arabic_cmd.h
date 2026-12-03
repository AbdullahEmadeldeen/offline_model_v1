#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __has_include
#if __has_include("sdkconfig.h")
#include "sdkconfig.h"
#endif
#endif

#ifndef ARABIC_CMD_USE_INT8
#ifdef CONFIG_ARABIC_CMD_USE_INT8
#define ARABIC_CMD_USE_INT8 1
#elif defined(CONFIG_IDF_TARGET)
/* Explicitly disabled in sdkconfig */
#define ARABIC_CMD_USE_INT8 0
#else
#define ARABIC_CMD_USE_INT8 1
#endif
#endif

#include "arabic_cmd_model.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    ARABIC_CMD_OK = 0,
    ARABIC_CMD_ERR_INVALID_ARG = -1,
    ARABIC_CMD_ERR_OVERFLOW = -2,
    ARABIC_CMD_ERR_BUFFER = -3
} arabic_cmd_err_t;

typedef enum {
    CMD_STATUS_OK = 0,
    CMD_STATUS_CLARIFY = 1,
    CMD_STATUS_UNSUPPORTED = 2
} arabic_cmd_status_t;

typedef enum {
    CMD_ACTION_TURN_ON = 0,
    CMD_ACTION_TURN_OFF = 1,
    CMD_ACTION_SET = 2,
    CMD_ACTION_INCREASE = 3,
    CMD_ACTION_DECREASE = 4,
    CMD_ACTION_NONE = 5
} arabic_cmd_action_t;

typedef enum {
    CMD_DEVICE_LIGHT = 0,
    CMD_DEVICE_FAN = 1,
    CMD_DEVICE_AC = 2,
    CMD_DEVICE_TV = 3,
    CMD_DEVICE_BELL = 4,
    CMD_DEVICE_NONE = 5
} arabic_cmd_device_t;

typedef enum {
    CMD_ROOM_LIVING_ROOM = 0,
    CMD_ROOM_BEDROOM = 1,
    CMD_ROOM_KIDS_ROOM = 2,
    CMD_ROOM_KITCHEN = 3,
    CMD_ROOM_BATHROOM = 4,
    CMD_ROOM_ROOM1 = 5,
    CMD_ROOM_ROOM2 = 6,
    CMD_ROOM_ROOM3 = 7,
    CMD_ROOM_ROOM4 = 8,
    CMD_ROOM_NONE = 9
} arabic_cmd_room_t;

typedef enum {
    CMD_REASON_EXECUTABLE = 0,
    CMD_REASON_NOT_INSTALLED = 1,
    CMD_REASON_CLARIFY = 2,
    CMD_REASON_UNSUPPORTED = 3,
    CMD_REASON_NUMBER_RULE = 4,
    CMD_REASON_UNSUPPORTED_CAPABILITY = 5,
    CMD_REASON_OUT_OF_RANGE = 6
} arabic_cmd_reason_t;

typedef struct {
    arabic_cmd_status_t status;
    arabic_cmd_action_t action;
    arabic_cmd_device_t device;
    arabic_cmd_room_t room;
    int16_t number; /* -1 when null/NONE */
    bool executable;
    arabic_cmd_reason_t reason;
    float confidence;
    float head_probs[5];
    int token_count;
    int64_t inference_us;
    char normalized[256];
} arabic_cmd_result_t;

/* Reusable scratch buffers; allocate once (static or heap) to avoid malloc per call. */
typedef struct {
    float x[ARABIC_CMD_MAX_TOKENS * ARABIC_CMD_D_MODEL];
    float q[ARABIC_CMD_MAX_TOKENS * ARABIC_CMD_D_MODEL];
    float k[ARABIC_CMD_MAX_TOKENS * ARABIC_CMD_D_MODEL];
    float v[ARABIC_CMD_MAX_TOKENS * ARABIC_CMD_D_MODEL];
    float attn[ARABIC_CMD_MAX_TOKENS * ARABIC_CMD_D_MODEL];
    float scores[ARABIC_CMD_MAX_TOKENS];
    float qkv[3 * ARABIC_CMD_D_MODEL];
    float proj[ARABIC_CMD_D_MODEL];
    float ff_hidden[ARABIC_CMD_FF_DIM];
    float ff_out[ARABIC_CMD_D_MODEL];
    float pooled[ARABIC_CMD_D_MODEL];
} arabic_cmd_workspace_t;

arabic_cmd_err_t arabic_cmd_normalize(const char *utf8_in, char *utf8_out, size_t out_cap);
arabic_cmd_err_t arabic_cmd_tokenize(const char *normalized_utf8, uint16_t *ids_out, size_t ids_cap, int *out_len);
arabic_cmd_err_t arabic_cmd_infer_tokens(const uint16_t *ids, int token_count, arabic_cmd_workspace_t *ws, arabic_cmd_result_t *out);
arabic_cmd_err_t arabic_cmd_predict(const char *utf8_in, arabic_cmd_workspace_t *ws, arabic_cmd_result_t *out);

const char *arabic_cmd_status_str(arabic_cmd_status_t v);
const char *arabic_cmd_action_str(arabic_cmd_action_t v);
const char *arabic_cmd_device_str(arabic_cmd_device_t v);
const char *arabic_cmd_room_str(arabic_cmd_room_t v);
const char *arabic_cmd_reason_str(arabic_cmd_reason_t v);

#ifdef __cplusplus
}
#endif
