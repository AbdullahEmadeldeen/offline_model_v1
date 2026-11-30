#include "arabic_cmd.h"
#include "arabic_cmd_model.h"

#include <string.h>

#define MAX_WORD_SYMS 64

static int utf8_next(const unsigned char *s, size_t *idx, uint32_t *cp) {
    unsigned char b0 = s[*idx];
    if (b0 == 0) return 0;
    if (b0 < 0x80) { *cp = b0; (*idx) += 1; return 1; }
    if ((b0 & 0xE0) == 0xC0 && (s[*idx + 1] & 0xC0) == 0x80) {
        *cp = ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(s[*idx + 1] & 0x3F);
        (*idx) += 2;
        return 1;
    }
    if ((b0 & 0xF0) == 0xE0 && (s[*idx + 1] & 0xC0) == 0x80 && (s[*idx + 2] & 0xC0) == 0x80) {
        *cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(s[*idx + 1] & 0x3F) << 6) | (uint32_t)(s[*idx + 2] & 0x3F);
        (*idx) += 3;
        return 1;
    }
    if ((b0 & 0xF8) == 0xF0 && (s[*idx + 1] & 0xC0) == 0x80 && (s[*idx + 2] & 0xC0) == 0x80 && (s[*idx + 3] & 0xC0) == 0x80) {
        *cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(s[*idx + 1] & 0x3F) << 12) | ((uint32_t)(s[*idx + 2] & 0x3F) << 6) | (uint32_t)(s[*idx + 3] & 0x3F);
        (*idx) += 4;
        return 1;
    }
    *cp = 0xFFFD;
    (*idx) += 1;
    return 1;
}

static bool is_word_char(uint32_t cp) {
    if ((cp >= '0' && cp <= '9') || (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || cp == '_') {
        return true;
    }
    if ((cp >= 0x0620 && cp <= 0x064A) || (cp >= 0x0660 && cp <= 0x06D5) ||
        (cp >= 0x0750 && cp <= 0x077F) || (cp >= 0x08A0 && cp <= 0x08FF)) {
        return true;
    }
    if ((cp >= 0x00C0 && cp <= 0x02AF) && cp != 0x00D7 && cp != 0x00F7) {
        return true;
    }
    return false;
}

static bool is_ws_char(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r';
}

static uint16_t lookup_single_char(const char *slice, size_t len) {
    char key[8];
    if (len == 0 || len >= sizeof(key)) {
        return ARABIC_CMD_UNK_ID;
    }
    memcpy(key, slice, len);
    key[len] = '\0';

    int lo = 0;
    int hi = ARABIC_CMD_NUM_SINGLE_CHARS - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        int cmp = strcmp(g_arabic_cmd_char_vocab[mid].utf8, key);
        if (cmp == 0) {
            return g_arabic_cmd_char_vocab[mid].id;
        }
        if (cmp < 0) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return ARABIC_CMD_UNK_ID;
}

static int find_merge_rank(uint16_t left, uint16_t right, uint16_t *merged_out) {
    for (int r = 0; r < ARABIC_CMD_NUM_MERGES; r++) {
        if (g_arabic_cmd_merges[r].left == left && g_arabic_cmd_merges[r].right == right) {
            *merged_out = g_arabic_cmd_merges[r].merged;
            return r;
        }
    }
    return -1;
}

static int bpe_encode_word(const char *word, size_t word_len, uint16_t *out_ids, int out_cap) {
    uint16_t syms[MAX_WORD_SYMS];
    int n = 0;
    size_t idx = 0;
    uint32_t cp = 0;
    while (idx < word_len) {
        size_t start = idx;
        if (!utf8_next((const unsigned char *)word, &idx, &cp)) break;
        if (n >= MAX_WORD_SYMS) return -1;
        syms[n++] = lookup_single_char(word + start, idx - start);
    }

    while (n >= 2) {
        int best_rank = ARABIC_CMD_NUM_MERGES + 1;
        uint16_t best_left = 0, best_right = 0, best_merged = 0;
        for (int i = 0; i + 1 < n; i++) {
            uint16_t m_id = 0;
            int rank = find_merge_rank(syms[i], syms[i + 1], &m_id);
            if (rank >= 0 && rank < best_rank) {
                best_rank = rank;
                best_left = syms[i];
                best_right = syms[i + 1];
                best_merged = m_id;
            }
        }
        if (best_rank > ARABIC_CMD_NUM_MERGES) {
            break;
        }
        int write_i = 0;
        int read_i = 0;
        while (read_i < n) {
            if (read_i + 1 < n && syms[read_i] == best_left && syms[read_i + 1] == best_right) {
                syms[write_i++] = best_merged;
                read_i += 2;
            } else {
                syms[write_i++] = syms[read_i++];
            }
        }
        n = write_i;
    }

    if (n > out_cap) {
        return -1;
    }
    for (int i = 0; i < n; i++) {
        out_ids[i] = syms[i];
    }
    return n;
}

arabic_cmd_err_t arabic_cmd_tokenize(const char *normalized_utf8, uint16_t *ids_out, size_t ids_cap, int *out_len) {
    if (!normalized_utf8 || !ids_out || !out_len || ids_cap < 2) {
        return ARABIC_CMD_ERR_INVALID_ARG;
    }
    int count = 0;
    ids_out[count++] = ARABIC_CMD_BOS_ID;

    const unsigned char *s = (const unsigned char *)normalized_utf8;
    size_t idx = 0;
    uint32_t cp = 0;

    while (s[idx] != '\0') {
        size_t cur = idx;
        if (!utf8_next(s, &idx, &cp)) break;
        if (is_ws_char(cp)) {
            continue;
        }
        bool want_word = is_word_char(cp);
        size_t token_start = cur;
        size_t token_end = idx;
        while (s[idx] != '\0') {
            size_t next_start = idx;
            uint32_t next_cp = 0;
            if (!utf8_next(s, &idx, &next_cp)) break;
            if (is_ws_char(next_cp) || is_word_char(next_cp) != want_word) {
                idx = next_start;
                break;
            }
            token_end = idx;
        }
        int remaining = (int)ids_cap - 1 - count;
        if (remaining <= 0) {
            return ARABIC_CMD_ERR_OVERFLOW;
        }
        int added = bpe_encode_word(normalized_utf8 + token_start, token_end - token_start, ids_out + count, remaining);
        if (added < 0) {
            return ARABIC_CMD_ERR_OVERFLOW;
        }
        count += added;
    }

    if (count >= (int)ids_cap) {
        return ARABIC_CMD_ERR_OVERFLOW;
    }
    ids_out[count++] = ARABIC_CMD_EOS_ID;
    *out_len = count;
    return ARABIC_CMD_OK;
}
