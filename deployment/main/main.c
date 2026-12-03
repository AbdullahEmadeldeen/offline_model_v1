#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arabic_cmd.h"
#include "arabic_cmd_golden.h"
#include "arabic_cmd_model.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_psram.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "arabic_cmd_app";

static void print_result_json(const char *input, const arabic_cmd_result_t *r) {
    char num_buf[16];
    if (r->number >= 0) {
        snprintf(num_buf, sizeof(num_buf), "%d", (int)r->number);
    } else {
        snprintf(num_buf, sizeof(num_buf), "null");
    }
    printf(
        "{\"input\":\"%s\",\"normalized\":\"%s\","
        "\"status\":\"%s\",\"action\":\"%s\",\"device\":\"%s\",\"room\":\"%s\",\"number\":%s,"
        "\"executable\":%s,\"reason\":\"%s\","
        "\"confidence\":%.4f,\"tokens\":%d,\"inference_us\":%lld}\n",
        input,
        r->normalized,
        arabic_cmd_status_str(r->status),
        arabic_cmd_action_str(r->action),
        arabic_cmd_device_str(r->device),
        arabic_cmd_room_str(r->room),
        num_buf,
        r->executable ? "true" : "false",
        arabic_cmd_reason_str(r->reason),
        r->confidence,
        r->token_count,
        (long long)r->inference_us
    );
}

static void run_golden_self_test(arabic_cmd_workspace_t *ws) {
    int passed = 0;
    int64_t total_us = 0;
    ESP_LOGI(TAG, "Running %d golden self-test cases (run=%s, quant=%s)...",
             ARABIC_CMD_NUM_GOLDEN,
             ARABIC_CMD_RUN_NAME,
             ARABIC_CMD_USE_INT8 ? "INT8" : "FP32");

    for (int i = 0; i < ARABIC_CMD_NUM_GOLDEN; i++) {
        const arabic_cmd_golden_case_t *g = &g_arabic_cmd_golden[i];
        arabic_cmd_result_t r;
        arabic_cmd_err_t err = arabic_cmd_predict(g->input, ws, &r);
        uint16_t token_ids[ARABIC_CMD_MAX_TOKENS];
        int token_count = 0;
        bool tokens_ok = err == ARABIC_CMD_OK &&
            arabic_cmd_tokenize(r.normalized, token_ids, ARABIC_CMD_MAX_TOKENS, &token_count) == ARABIC_CMD_OK &&
            token_count == g->expected_token_count &&
            memcmp(token_ids, g->expected_token_ids, (size_t)token_count * sizeof(uint16_t)) == 0;
        bool ok = (err == ARABIC_CMD_OK) &&
                  tokens_ok &&
                  (strcmp(r.normalized, g->expected_normalized) == 0) &&
                  (r.token_count == g->expected_token_count) &&
                  ((int)r.status == g->expected_status) &&
                  ((int)r.action == g->expected_action) &&
                  ((int)r.device == g->expected_device) &&
                  ((int)r.room == g->expected_room) &&
                  ((int)r.number == g->expected_number) &&
                  (r.executable == g->expected_executable);
        if (ok) {
            passed++;
        } else {
            ESP_LOGW(TAG, "Case %d MISMATCH (err=%d): norm='%s' vs '%s', tok=%d vs %d, pred=(%d,%d,%d,%d,%d) vs exp=(%d,%d,%d,%d,%d)",
                     i, (int)err, r.normalized, g->expected_normalized,
                     r.token_count, g->expected_token_count,
                     (int)r.status, (int)r.action, (int)r.device, (int)r.room, (int)r.number,
                     g->expected_status, g->expected_action, g->expected_device, g->expected_room, g->expected_number);
        }
        total_us += r.inference_us;
        print_result_json(g->input, &r);
    }

    ESP_LOGI(TAG, "Golden parity: %d/%d passed | avg inference: %lld us (%.2f ms)",
             passed, ARABIC_CMD_NUM_GOLDEN,
             (long long)(total_us / ARABIC_CMD_NUM_GOLDEN),
             (double)total_us / (1000.0 * ARABIC_CMD_NUM_GOLDEN));
}

void app_main(void) {
    ESP_LOGI(TAG, "ESP32-S3 Arabic Smart-Home Command Runtime");
    ESP_LOGI(TAG, "Internal RAM free: %u bytes | PSRAM size: %u bytes | PSRAM free: %u bytes",
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
             (unsigned)esp_psram_get_size(),
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));

    arabic_cmd_workspace_t *ws = (arabic_cmd_workspace_t *)calloc(1, sizeof(arabic_cmd_workspace_t));
    if (!ws) {
        ESP_LOGE(TAG, "Failed to allocate %u bytes workspace", (unsigned)sizeof(arabic_cmd_workspace_t));
        return;
    }
    ESP_LOGI(TAG, "Workspace allocated: %u bytes | Free internal RAM after alloc: %u bytes",
             (unsigned)sizeof(arabic_cmd_workspace_t),
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));

    run_golden_self_test(ws);

    ESP_LOGI(TAG, "Interactive mode ready. Type an Arabic command and press Enter:");
    setvbuf(stdin, NULL, _IONBF, 0);

    char line[256];
    size_t pos = 0;
    while (1) {
        int ch = getchar();
        if (ch == EOF) {
            vTaskDelay(pdMS_TO_TICKS(20));
            continue;
        }
        if (ch == '\r') {
            continue;
        }
        if (ch == '\n') {
            line[pos] = '\0';
            if (pos > 0) {
                arabic_cmd_result_t res;
                arabic_cmd_err_t err = arabic_cmd_predict(line, ws, &res);
                if (err == ARABIC_CMD_OK) {
                    print_result_json(line, &res);
                } else {
                    printf("{\"error\":%d,\"input\":\"%s\"}\n", (int)err, line);
                }
                pos = 0;
            }
        } else if (pos + 1 < sizeof(line)) {
            line[pos++] = (char)ch;
        }
    }
}
