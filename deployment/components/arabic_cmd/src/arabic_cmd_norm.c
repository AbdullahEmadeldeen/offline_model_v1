#include "arabic_cmd.h"
#include "arabic_cmd_model.h"

#include <string.h>

static int decode_utf8(const unsigned char *s, size_t *idx, uint32_t *cp) {
    unsigned char b0 = s[*idx];
    if (b0 == 0) {
        return 0;
    }
    if (b0 < 0x80) {
        *cp = b0;
        (*idx) += 1;
        return 1;
    }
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
    /* Skip invalid byte safely */
    *cp = 0xFFFD;
    (*idx) += 1;
    return 1;
}

static int encode_utf8(uint32_t cp, char *dst, size_t *pos, size_t cap) {
    if (cp < 0x80) {
        if (*pos + 1 >= cap) return -1;
        dst[(*pos)++] = (char)cp;
    } else if (cp < 0x800) {
        if (*pos + 2 >= cap) return -1;
        dst[(*pos)++] = (char)(0xC0 | (cp >> 6));
        dst[(*pos)++] = (char)(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        if (*pos + 3 >= cap) return -1;
        dst[(*pos)++] = (char)(0xE0 | (cp >> 12));
        dst[(*pos)++] = (char)(0x80 | ((cp >> 6) & 0x3F));
        dst[(*pos)++] = (char)(0x80 | (cp & 0x3F));
    } else {
        if (*pos + 4 >= cap) return -1;
        dst[(*pos)++] = (char)(0xF0 | (cp >> 18));
        dst[(*pos)++] = (char)(0x80 | ((cp >> 12) & 0x3F));
        dst[(*pos)++] = (char)(0x80 | ((cp >> 6) & 0x3F));
        dst[(*pos)++] = (char)(0x80 | (cp & 0x3F));
    }
    return 0;
}

static const char *lookup_nfkc(uint32_t cp) {
    if (cp < 0x00A0 || cp > 0xFFFF) {
        return NULL;
    }
    int lo = 0;
    int hi = ARABIC_CMD_NUM_NFKC - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        uint16_t mid_cp = g_arabic_cmd_nfkc[mid].cp;
        if (mid_cp == (uint16_t)cp) {
            return g_arabic_cmd_nfkc[mid].utf8;
        }
        if (mid_cp < (uint16_t)cp) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return NULL;
}

static bool is_arabic_diacritic(uint32_t cp) {
    return (cp >= 0x0610 && cp <= 0x061A) ||
           (cp >= 0x064B && cp <= 0x065F) ||
           (cp == 0x0670) ||
           (cp >= 0x06D6 && cp <= 0x06ED);
}

static bool is_space_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
           cp == 0x0085 || cp == 0x00A0 || cp == 0x1680 || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000 || (cp >= 0x2000 && cp <= 0x200A) ||
           (cp >= 0x001C && cp <= 0x001F);
}

static bool is_word_cp(uint32_t cp) {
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

static uint32_t map_char_cp(uint32_t cp) {
    if (cp >= 0x0660 && cp <= 0x0669) return '0' + (cp - 0x0660);
    if (cp >= 0x06F0 && cp <= 0x06F9) return '0' + (cp - 0x06F0);
    if (cp == 0x0622 || cp == 0x0623 || cp == 0x0625) return 0x0627; /* آ/أ/إ -> ا */
    return cp;
}

static int append_norm_cp(uint32_t cp, char *out, size_t *out_pos, size_t out_cap, bool *pending_space) {
    if (is_arabic_diacritic(cp) || cp == 0x0640 /* tatweel */) {
        return 0;
    }
    cp = map_char_cp(cp);
    if (is_space_cp(cp) || (!is_word_cp(cp) && cp != '<' && cp != '>')) {
        *pending_space = (*out_pos > 0);
        return 0;
    }
    if (*pending_space) {
        if (*out_pos + 1 >= out_cap) return -1;
        out[(*out_pos)++] = ' ';
        *pending_space = false;
    }
    return encode_utf8(cp, out, out_pos, out_cap);
}

arabic_cmd_err_t arabic_cmd_normalize(const char *utf8_in, char *utf8_out, size_t out_cap) {
    if (!utf8_in || !utf8_out || out_cap == 0) {
        return ARABIC_CMD_ERR_INVALID_ARG;
    }
    size_t in_idx = 0;
    size_t out_pos = 0;
    bool pending_space = false;
    uint32_t cp = 0;
    const unsigned char *s = (const unsigned char *)utf8_in;

    while (decode_utf8(s, &in_idx, &cp)) {
        const char *nfkc = lookup_nfkc(cp);
        if (nfkc != NULL) {
            size_t sub_idx = 0;
            uint32_t sub_cp = 0;
            while (decode_utf8((const unsigned char *)nfkc, &sub_idx, &sub_cp)) {
                if (append_norm_cp(sub_cp, utf8_out, &out_pos, out_cap, &pending_space) != 0) {
                    return ARABIC_CMD_ERR_BUFFER;
                }
            }
        } else {
            if (append_norm_cp(cp, utf8_out, &out_pos, out_cap, &pending_space) != 0) {
                return ARABIC_CMD_ERR_BUFFER;
            }
        }
    }
    utf8_out[out_pos] = '\0';
    return ARABIC_CMD_OK;
}
