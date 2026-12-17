/*
 * Steim1 / Steim2 decoding, a literal port of the GlobalQuake server's copy of seedCodec
 * (edu.iris.dmc.seedcodec.Steim1 / Steim2, 1.2.x), so the proxy decodes exactly what the
 * original pipeline decoded.  Overflow wraps like Java's int (all arithmetic is uint32_t).
 *
 * As in the library:
 *   - a record whose byte count is not a multiple of 64, or that yields fewer values than
 *     its header claims samples, is rejected (return 0);
 *   - surplus values are ignored;
 *   - words with an undefined nibble / dnib combination contribute nothing;
 *   - the first three words of the first frame carry W0, X0 and Xn; the first value after
 *     them is the difference to the previous record and is not a sample.
 *
 * Build (MinGW-w64):  gcc -O2 -shared -static-libgcc -o gqmseed.dll gqmseed.c
 */
#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
#define GQ_EXPORT __declspec(dllexport)
#else
#define GQ_EXPORT __attribute__((visibility("default")))
#endif

/* the 32-bit word at p, in the record's byte order (swap = little-endian record) */
static inline uint32_t word32(const unsigned char *p, int swap) {
    return swap ? ((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24))
                : (((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3]);
}

/* Utility.bytesToShort(): note that the library adds both bytes before shifting when swapping */
static inline int32_t shorts(const unsigned char *p, int swap) {
    if (swap) {
        return (int32_t)(int16_t)((((uint32_t)p[0] + (uint32_t)p[1]) & 0xFFu) << 8);
    }
    return (int32_t)(int16_t)(((uint32_t)p[0] << 8) | (uint32_t)p[1]);
}

/* Utility.bytesToInt(byte, byte, boolean), which Steim1 uses for its 16-bit values: a proper swap */
static inline int32_t pair(const unsigned char *p, int swap) {
    if (swap) {
        return (int32_t)((uint32_t)p[0] + ((uint32_t)(int32_t)(int8_t)p[1] << 8));
    }
    return (int32_t)(((uint32_t)(int32_t)(int8_t)p[0] << 8) + (uint32_t)p[1]);
}

/* sign-extend the low `bits` bits of v (the higher bits are discarded, like Java's shift pairs do) */
static inline int32_t sx(uint32_t v, int bits) {
    uint32_t m = 1u << (bits - 1);
    v &= bits == 32 ? 0xFFFFFFFFu : ((1u << bits) - 1u);
    return (int32_t)((v ^ m) - m);
}

/* Steim1.extractSamples(): the frame's values, in order; returns how many */
static int steim1_frame(const unsigned char *b, int offset, int swap, int32_t *temp) {
    uint32_t nibbles = word32(b + offset, swap);
    int n = 0;
    for (int i = 0; i < 16; i++) {
        int nibble = (int)((nibbles >> (30 - 2 * i)) & 3u);
        const unsigned char *w = b + offset + i * 4;
        if (nibble == 0) {
            if (offset == 0 && i < 3) {
                temp[n++] = (int32_t)word32(w, swap);
            }
        } else if (nibble == 1) {
            temp[n++] = (int32_t)(int8_t)w[0];
            temp[n++] = (int32_t)(int8_t)w[1];
            temp[n++] = (int32_t)(int8_t)w[2];
            temp[n++] = (int32_t)(int8_t)w[3];
        } else if (nibble == 2) {
            temp[n++] = pair(w, swap);
            temp[n++] = pair(w + 2, swap);
        } else {
            temp[n++] = (int32_t)word32(w, swap);
        }
    }
    return n;
}

/* Steim2.extractSamples() */
static int steim2_frame(const unsigned char *b, int offset, int swap, int32_t *temp) {
    uint32_t nibbles = word32(b + offset, swap);
    int n = 0;
    for (int i = 0; i < 16; i++) {
        int nibble = (int)((nibbles >> (30 - 2 * i)) & 3u);
        const unsigned char *w = b + offset + i * 4;
        if (nibble == 0) {
            if (offset == 0 && i < 3) {
                temp[n++] = (int32_t)word32(w, swap);
            }
        } else if (nibble == 1) {
            temp[n++] = (int32_t)(int8_t)w[0];
            temp[n++] = (int32_t)(int8_t)w[1];
            temp[n++] = (int32_t)(int8_t)w[2];
            temp[n++] = (int32_t)(int8_t)w[3];
        } else if (nibble == 2) {
            uint32_t t = word32(w, swap);
            int dnib = (int)((t >> 30) & 3u);
            if (dnib == 1) {
                temp[n++] = sx(t, 30);
            } else if (dnib == 2) {
                temp[n++] = sx((t >> 15) & 0x7FFFu, 15);
                temp[n++] = sx(t & 0x7FFFu, 15);
            } else if (dnib == 3) {
                temp[n++] = sx((t >> 20) & 0x3FFu, 10);
                temp[n++] = sx((t >> 10) & 0x3FFu, 10);
                temp[n++] = sx(t & 0x3FFu, 10);
            }
        } else {
            uint32_t t = word32(w, swap);
            int dnib = (int)((t >> 30) & 3u);
            int header = 2, count = 0, bits = 0;
            if (dnib == 0) {
                count = 5; bits = 6;
            } else if (dnib == 1) {
                count = 6; bits = 5;
            } else if (dnib == 2) {
                header = 4; count = 7; bits = 4;
            }
            for (int d = 0; d < count; d++) {
                temp[n++] = sx((t << (header + d * bits)) >> ((count - 1) * bits + header), bits);
            }
        }
    }
    return n;
}

/*
 * Decode one Steim record body into samples[0..num_samples-1].
 * Returns 1 when the library would return samples, 0 when it would throw (the record is dropped).
 */
GQ_EXPORT int gq_decode_steim(const unsigned char *data, int bytes, int num_samples, int steim, int swap,
                              int32_t *samples) {
    if (num_samples <= 0 || bytes <= 0 || bytes % 64 != 0 || data == NULL || samples == NULL) {
        return 0;
    }
    int32_t temp[128];                 /* at most 15 words x 7 values + the 3 header words */
    int current = 0;
    uint32_t last = 0;
    for (int offset = 0; offset < bytes; offset += 64) {
        int n = steim == 1 ? steim1_frame(data, offset, swap, temp) : steim2_frame(data, offset, swap, temp);
        int j = 0;
        if (offset == 0) {
            if (n < 4) {
                return 0;              /* ArrayIndexOutOfBoundsException in the library */
            }
            last = (uint32_t)temp[1] - (uint32_t)temp[3];
            j = 3;
        }
        for (; j < n && current < num_samples; j++, current++) {
            last += (uint32_t)temp[j];
            samples[current] = (int32_t)last;
        }
    }
    return current == num_samples;
}
