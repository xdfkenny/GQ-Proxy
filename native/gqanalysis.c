/*
 * gqanalysis.c: per-station earthquake detection, a literal port of GlobalQuake's server-side
 * analysis (package globalquake.core.analysis of GlobalQuake 0.11.0_pre-1):
 *
 *   BetterAnalysis.nextSample / reset / second       -> gq_bank_next / gq_bank_reset / gq_bank_second
 *   WaveformTransformator (iirj Butterworth cascade) -> gq_transformator
 *   Event.log / findPWaveMethod1 / setpWave          -> event_log / find_p_wave / set_p_wave
 *   WaveformBuffer (the station's log)               -> gq_wbuf
 *   AbstractStation.reportState / getStateAt / getEventAt / second
 *
 * Python owns everything else (records, clusters, hypocentres, clients) and reads the state of
 * the stations and events through the structures below, whose layout is mirrored in
 * gqproxy/engine/native_engine.py; gq_sizeof_analysis() lets it check that.
 *
 * As in the original, every event gets its own copy of the station log (from its first log time
 * up to its start) and is picked on that copy, so a short station log is enough: it only has to
 * reach back 90 s for the next trigger. The copy holds nothing after the event's start, which the
 * original also never reads.
 *
 * The arithmetic is done in the same order and with the same types as the original (the filter
 * coefficients come from Python, where they are verified against iirj), so tests/test_detector.py
 * compares this with the original class sample by sample.
 *
 * Build (MinGW-w64): gcc -O2 -std=c11 -ffp-contract=off -shared -static-libgcc -o gqanalysis.dll gqanalysis.c
 */
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define GQ_EXPORT __declspec(dllexport)
#else
#define GQ_EXPORT __attribute__((visibility("default")))
#endif

enum { GQ_INIT = 0, GQ_IDLE = 1, GQ_EVENT = 2 };             /* AnalysisStatus */
enum { GQ_UNKNOWN = -1, GQ_INACTIVE = 0, GQ_ACTIVE = 1 };    /* StationState */
enum { GQ_VELOCITY = 0, GQ_ACCELERATION = 1, GQ_DISPLACEMENT = 2 };   /* InputType; UNKNOWN analyses as velocity */

#define GQ_HIST 59                         /* RATIO_HISTORY_SECONDS - 1 */
#define EVENT_THRESHOLD 4.75
#define INTERVAL_MAX_GAP 5000LL
#define INTERVAL_STORAGE_TIME 1800000LL
#define MIN_EVENT_DIFF 3000LL

static const double RECALCULATE_P_WAVE_THRESHOLDS[6] = {16.0, 32.0, 64.0, 128.0, 512.0, 2048.0};
static const double SPECIAL_PERCENTILE[7] = {0.08, 0.12, 0.18, 0.24, 0.32, 0.4, 0.48};
static const double SLOW_THRESHOLD_MULTIPLIERS[7] = {1.12, 1.5, 1.9, 2.2, 2.4, 2.5, 2.6};

/* ---------------------------------------------------------------- WaveformTransformator */

typedef struct {
    double b0, b1, b2, a1, a2, gain;      /* one second-order section, a0 normalised to 1 */
} gq_section;

typedef struct {
    gq_section sec[3];
    double w1[3], w2[3];                  /* Direct Form II state */
    double sensitivity, sample_rate;
    double last_value, current_value, value_integrated, value_derived;
    int32_t sections, input_type;
} gq_transformator;

static void tf_reset(gq_transformator *t) {
    for (int k = 0; k < 3; k++) {
        t->w1[k] = 0.0;
        t->w2[k] = 0.0;
    }
    t->last_value = 0.0;
    t->current_value = 0.0;
    t->value_integrated = 0.0;
    t->value_derived = 0.0;
}

static void tf_init(gq_transformator *t, const double *sos, int sections, double sensitivity, double sample_rate,
                    int input_type) {
    /* a sensitivity below 10 is replaced by the default, as the constructor does */
    t->sensitivity = sensitivity < 10.0 ? 1.0e9 : sensitivity;
    t->sample_rate = sample_rate;
    t->input_type = input_type;
    t->sections = sections;
    for (int k = 0; k < sections; k++) {
        t->sec[k].b0 = sos[k * 6];
        t->sec[k].b1 = sos[k * 6 + 1];
        t->sec[k].b2 = sos[k * 6 + 2];
        t->sec[k].a1 = sos[k * 6 + 3];
        t->sec[k].a2 = sos[k * 6 + 4];
        t->sec[k].gain = sos[k * 6 + 5];
    }
    tf_reset(t);
}

static void tf_accept(gq_transformator *t, double d) {
    /* Cascade.filter(): every section in Direct Form II, in iirj's order of operations */
    double x = d;
    for (int k = 0; k < t->sections; k++) {
        const gq_section *s = &t->sec[k];
        double w = x - s->a1 * t->w1[k];
        w -= s->a2 * t->w2[k];
        double y = s->b0 * w;
        y += s->b1 * t->w1[k];
        y += s->b2 * t->w2[k];
        y *= s->gain;
        t->w2[k] = t->w1[k];
        t->w1[k] = w;
        x = y;
    }
    t->last_value = t->current_value;
    t->current_value = x;
    t->value_integrated += t->current_value / t->sample_rate;
    t->value_integrated *= 0.999;
    t->value_derived = (t->current_value - t->last_value) * t->sample_rate;
}

static double tf_velocity(const gq_transformator *t) {
    switch (t->input_type) {
        case GQ_ACCELERATION:
            return t->value_integrated * (1.0e9 / t->sensitivity);
        case GQ_DISPLACEMENT:
            return t->value_derived * (1.0e9 / t->sensitivity);
        default:
            return t->current_value * (1.0e9 / t->sensitivity);
    }
}

/* ---------------------------------------------------------------- WaveformBuffer (server mode) */

typedef struct {
    int32_t *times;                       /* sample time - time_ref */
    float *ratio, *medium, *special;      /* short / long, medium / long, special / long */
    int32_t size, next, oldest;
    int64_t last_log, time_ref;
} gq_wbuf;

static int wbuf_init(gq_wbuf *b, int size) {
    b->times = (int32_t *)malloc((size_t)size * sizeof(int32_t));
    b->ratio = (float *)malloc((size_t)size * sizeof(float));
    b->medium = (float *)malloc((size_t)size * sizeof(float));
    b->special = (float *)malloc((size_t)size * sizeof(float));
    b->size = size;
    b->next = 0;
    b->oldest = 0;
    b->last_log = INT64_MIN;
    b->time_ref = INT64_MIN;
    return b->times && b->ratio && b->medium && b->special ? 0 : -1;
}

static void wbuf_free(gq_wbuf *b) {
    free(b->times);
    free(b->ratio);
    free(b->medium);
    free(b->special);
    b->times = NULL;
    b->ratio = b->medium = b->special = NULL;
}

static int wbuf_is_empty(const gq_wbuf *b) {
    return b->last_log == INT64_MIN;
}

static int64_t wbuf_time(const gq_wbuf *b, int i) {
    return b->time_ref + (int64_t)b->times[i];
}

static void wbuf_change_reference(gq_wbuf *b) {
    if (wbuf_is_empty(b)) {
        return;
    }
    int64_t l = wbuf_time(b, b->oldest);
    for (int n = b->oldest; n != b->next; n = (n + 1) % b->size) {
        b->times[n] = (int32_t)(wbuf_time(b, n) - l);
    }
    b->time_ref = l;
}

static void wbuf_log(gq_wbuf *b, int64_t l, float ratio, float medium, float special) {
    if (l <= b->last_log) {
        return;
    }
    if (b->time_ref == INT64_MIN) {
        b->time_ref = l;
    }
    int32_t n2 = (int32_t)(l - b->time_ref);
    if (n2 > 2000000000) {
        wbuf_change_reference(b);
        n2 = (int32_t)(l - b->time_ref);
    }
    b->times[b->next] = n2;
    b->ratio[b->next] = ratio;
    b->medium[b->next] = medium;
    b->special[b->next] = special;
    if (b->next == b->oldest && !wbuf_is_empty(b)) {
        b->oldest = (b->oldest + 1) % b->size;
    }
    b->next = (b->next + 1) % b->size;
    b->last_log = l;
}

/* getClosestIndex(): the first slot (counting from the oldest) whose time is greater, or else the newest slot */
static int wbuf_closest(const gq_wbuf *b, int64_t l) {
    int n2 = b->oldest;
    int n = b->next - 1;
    if (n < 0) {
        n = b->size - 1;
    }
    if (n2 > n) {
        n += b->size;
    }
    while (n - n2 > 1) {
        int n3 = (n2 + n) / 2;
        if (wbuf_time(b, n3 % b->size) > l) {
            n = n3;
        } else {
            n2 = n3;
        }
    }
    return n % b->size;
}

/* ---------------------------------------------------------------- events and stations */

typedef struct {
    int64_t start, end;
    int8_t state;
} gq_interval;

typedef struct {
    int64_t start, end, p_wave, first_log_time;
    double max_ratio, max_velocity, max_velocity_low, max_velocity_ultra, ultra_stepped;
    int32_t updates_count, next_p_wave_calc;
    int8_t valid, using_ratio, has_buffer;
    gq_wbuf *log;                        /* the event's own copy of the station log: first log time .. start */
} gq_event;

typedef struct {
    /* scalar state; Python reads this part through a structured view, so keep pointers out of it */
    gq_transformator def, low, ultra;
    double init_offset_sum, init_ratio_sum;
    double long_avg, medium_avg, short_avg, special_avg, third_avg, initial_offset;
    double max_ratio, max_velocity;                   /* _maxRatio, _maxVelocity */
    int64_t init_progress, event_timer, latest_log_time, num_records;
    int32_t init_offset_cnt, init_ratio_cnt;
    int8_t status, max_ratio_reset, started, disabled, sensitivity_valid;
    int32_t n_events;
    double hist[GQ_HIST];                             /* ratioHistory */
    int32_t hist_len, hist_pos;
    int64_t sample_time;                               /* time of the sample being analysed */
    /* only used here */
    gq_wbuf log;                                      /* the station's WaveformBuffer */
    int32_t *events;                                  /* indices into the bank's event table, newest first */
    int32_t cap_events;
    gq_interval *intervals;
    int32_t n_intervals, cap_intervals;
} gq_analysis;

typedef void (*gq_trace_fn)(int32_t station, void *analysis);

typedef struct {
    gq_analysis *st;
    int32_t n, cap;
    gq_event *events;
    int32_t n_events, cap_events;                     /* event table: slots [0, n_events) have been used */
    int32_t *free_list;
    int32_t n_free, cap_free;
    int32_t *journal;                                 /* pairs (station * 4 + kind, event): kind 0 created, 1 removed */
    int32_t n_journal, cap_journal;
    int32_t version;                                  /* changes whenever the station or event table moves */
    double fs;
    int32_t log_size;                                 /* slots in every station's log */
    int64_t store_ms;                                 /* Settings.logsStoreTimeMinutes * 60 * 1000 */
    gq_trace_fn trace;
    double *pk_sorted;                                /* scratch of the P pick */
    int32_t pk_cap;
} gq_bank;

/* returns 1 when the block moved, 0 when nothing was done, -1 out of memory */
static int grow(void **p, int32_t *cap, int32_t need, size_t elem) {
    if (need <= *cap) {
        return 0;
    }
    int32_t c = *cap ? *cap : 16;
    while (c < need) {
        c *= 2;
    }
    void *q = realloc(*p, (size_t)c * elem);
    if (q == NULL) {
        return -1;
    }
    *p = q;
    *cap = c;
    return 1;
}

static void journal_add(gq_bank *bk, int32_t si, int32_t ei, int kind) {
    if (grow((void **)&bk->journal, &bk->cap_journal, bk->n_journal + 2, sizeof(int32_t)) < 0) {
        return;
    }
    bk->journal[bk->n_journal++] = si * 4 + kind;
    bk->journal[bk->n_journal++] = ei;
}

static int pk_alloc(gq_bank *bk, int32_t cap) {
    if (cap <= bk->pk_cap) {
        return 0;
    }
    int32_t c = bk->pk_cap ? bk->pk_cap : 1024;
    while (c < cap) {
        c *= 2;
    }
    double *d = (double *)realloc(bk->pk_sorted, (size_t)c * sizeof(double));
    if (d == NULL) {
        return -1;                                    /* realloc leaves the old block valid */
    }
    bk->pk_sorted = d;
    bk->pk_cap = c;
    return 0;
}

/* Event.checkValidity: two events of one station picked less than 3 s apart invalidate the later */
static void check_validity(gq_bank *bk, gq_analysis *a, gq_event *e) {
    for (int r = 0; r < a->n_events; r++) {
        gq_event *other = &bk->events[a->events[r]];
        if (other == e) {
            continue;
        }
        int64_t d = e->p_wave - other->p_wave;
        if ((d < 0 ? -d : d) < MIN_EVENT_DIFF) {
            gq_event *bad = e->start > other->start ? e : other;
            bad->valid = 0;
        }
    }
}

static void set_p_wave(gq_bank *bk, gq_analysis *a, gq_event *e, int64_t l) {
    if (e->p_wave != l) {
        e->updates_count++;
    }
    e->p_wave = l;
    check_validity(bk, a, e);
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

static void event_log_free(gq_event *e) {
    if (e->log != NULL) {
        wbuf_free(e->log);
        free(e->log);
        e->log = NULL;
    }
}

/* removeBuffer(): the copy is only needed while the event can still be re-picked */
static void event_remove_buffer(gq_event *e) {
    e->has_buffer = 0;
    event_log_free(e);
}

/* Event.findPWaveMethod1(), on the event's own buffer */
static void find_p_wave(gq_bank *bk, gq_analysis *a, gq_event *e) {
    if (!e->has_buffer || e->log == NULL || wbuf_is_empty(e->log)) {
        return;
    }
    const gq_wbuf *b = e->log;
    int level = e->next_p_wave_calc;
    /* Java: (long) (60.0 / 0 * 1000.0) is Long.MAX_VALUE, i.e. no look-back limit */
    int64_t look_back = level == 0 ? e->start - INT64_MAX : e->start - (int64_t)(60.0 / (double)level * 1000.0);
    if (pk_alloc(bk, b->size) < 0) {
        return;
    }
    double max_special = -DBL_MAX, min_special = DBL_MAX;
    int count = 0;
    /* from the look-back point (or the oldest slot) up to the trigger */
    for (int n = wbuf_closest(b, look_back); n != b->next && wbuf_time(b, n) <= e->start; n = (n + 1) % b->size) {
        bk->pk_sorted[count++] = (double)b->medium[n];
        double d = b->special[n];
        if (d > 0.0) {
            if (d > max_special) {
                max_special = d;
            }
            if (d < min_special) {
                min_special = d;
            }
        }
    }
    double raised = min_special * 5.0;                /* Math.max(d3 * 5.0, d2) */
    max_special = raised > max_special ? raised : max_special;
    qsort(bk->pk_sorted, (size_t)count, sizeof(double), cmp_double);
    double slow15 = bk->pk_sorted[(int)((double)(count - 1) * 0.175)];
    double mul = SPECIAL_PERCENTILE[level] * 1.1;
    double special_threshold = max_special * mul + (1.0 - mul) * min_special;
    double slow_mul = SLOW_THRESHOLD_MULTIPLIERS[level];
    int64_t pick = -1;
    /* backwards from the trigger: the first sample where the ratio and the envelope are both quiet */
    for (int n = wbuf_closest(b, e->start); n != b->oldest && wbuf_time(b, n) >= look_back;) {
        int quiet_ratio = b->ratio[n] <= slow15 * (slow_mul * 1.25);
        int quiet_special = b->special[n] <= special_threshold;
        if (wbuf_time(b, n) <= e->start && quiet_ratio && quiet_special) {
            pick = wbuf_time(b, n);
            break;
        }
        n = n > 0 ? n - 1 : b->size - 1;
    }
    set_p_wave(bk, a, e, pick);
}

/* Event.log(): maxima, then maybe another P pick */
static void event_log(gq_bank *bk, gq_analysis *a, gq_event *e, int64_t l, float f_ratio, float f_medium,
                      float f_special, double ratio, double v, double vlow, double vultra) {
    /* the event's own log only ever needs the samples up to its start (that is all the pick reads) */
    if (e->has_buffer && e->log != NULL && l <= e->start) {
        wbuf_log(e->log, l, f_ratio, f_medium, f_special);
    }
    if (ratio > e->max_ratio) {
        e->max_ratio = ratio;
    }
    if (v > e->max_velocity) {
        e->max_velocity = v;
    }
    if (vlow > e->max_velocity_low) {
        e->max_velocity_low = vlow;
    }
    if (vultra > e->max_velocity_ultra) {
        e->max_velocity_ultra = vultra;
    }
    if (vultra > e->ultra_stepped) {
        if (e->ultra_stepped != 0.0) {
            e->updates_count++;
        }
        e->ultra_stepped = vultra * 1.75;
    }
    int has_history = e->start - e->first_log_time >= 65000;
    if (has_history && e->next_p_wave_calc <= 5) {
        double threshold = e->next_p_wave_calc < 0 ? -1.0 : RECALCULATE_P_WAVE_THRESHOLDS[e->next_p_wave_calc];
        if (e->max_ratio >= threshold) {
            e->next_p_wave_calc++;
            find_p_wave(bk, a, e);
        }
    }
}

/* AbstractStation.reportState() */
static void report_state(gq_analysis *a, int state, int64_t l) {
    while (a->n_intervals > 0 && l - a->intervals[0].end > INTERVAL_STORAGE_TIME) {
        a->n_intervals--;
        memmove(a->intervals, a->intervals + 1, (size_t)a->n_intervals * sizeof(gq_interval));
    }
    if (grow((void **)&a->intervals, &a->cap_intervals, a->n_intervals + 1, sizeof(gq_interval)) < 0) {
        return;
    }
    if (a->n_intervals == 0) {
        a->intervals[0] = (gq_interval){l, l, (int8_t)state};
        a->n_intervals = 1;
        return;
    }
    gq_interval *last = &a->intervals[a->n_intervals - 1];
    if (l - last->end > INTERVAL_MAX_GAP) {
        a->intervals[a->n_intervals++] = (gq_interval){l, l, (int8_t)state};
        return;
    }
    last->end = l;
    if (last->state != state) {
        a->intervals[a->n_intervals++] = (gq_interval){l, l, (int8_t)state};
    }
}

/* BetterAnalysis.reset() */
static void analysis_reset(gq_bank *bk, int32_t si) {
    gq_analysis *a = &bk->st[si];
    a->max_ratio = 0.0;
    a->max_velocity = 0.0;
    a->status = GQ_INIT;
    a->init_progress = 0;
    a->init_offset_sum = 0.0;
    a->init_offset_cnt = 0;
    a->init_ratio_sum = 0.0;
    a->init_ratio_cnt = 0;
    a->num_records = 0;
    a->latest_log_time = 0;
    tf_reset(&a->def);
    tf_reset(&a->low);
    tf_reset(&a->ultra);
    a->started = 1;                     /* the constructor of the WaveformTransformators has run */
    for (int r = 0; r < a->n_events; r++) {
        gq_event *e = &bk->events[a->events[r]];
        if (e->end == 0) {
            e->valid = 0;               /* endBadly() */
        }
    }
}

/* new Event(...) followed by getDetectedEvents().add(0, event); returns the event's index or -1 */
static int32_t event_new(gq_bank *bk, gq_analysis *a, int32_t si, int64_t start, int64_t first_log_time,
                         int using_ratio) {
    int32_t idx;
    if (bk->n_free > 0) {
        idx = bk->free_list[--bk->n_free];
    } else {
        int moved = grow((void **)&bk->events, &bk->cap_events, bk->n_events + 1, sizeof(gq_event));
        if (moved < 0) {
            return -1;
        }
        if (moved) {
            bk->version++;
        }
        idx = bk->n_events++;
    }
    if (grow((void **)&a->events, &a->cap_events, a->n_events + 1, sizeof(int32_t)) < 0) {
        return -1;
    }
    gq_event *e = &bk->events[idx];
    e->start = start;
    e->end = 0;
    e->p_wave = 0;
    e->first_log_time = first_log_time;
    e->max_ratio = 0.0;
    e->max_velocity = 0.0;
    e->max_velocity_low = 0.0;
    e->max_velocity_ultra = 0.0;
    e->ultra_stepped = 0.0;
    e->updates_count = 1;
    e->next_p_wave_calc = -1;
    e->valid = 1;
    e->using_ratio = (int8_t)using_ratio;
    e->has_buffer = 1;
    e->log = (gq_wbuf *)malloc(sizeof(gq_wbuf));
    if (e->log == NULL) {
        return -1;
    }
    /* extract(start - 90 s, start): the station's log from its first sample after start - 90 s up to the
       trigger. The trigger sample itself is not logged yet; the first event_log() adds it. */
    int count = 0;
    if (!wbuf_is_empty(&a->log)) {
        for (int n = wbuf_closest(&a->log, start - 90000); n != a->log.next && wbuf_time(&a->log, n) <= start;
             n = (n + 1) % a->log.size) {
            count++;
        }
    }
    if (wbuf_init(e->log, count + 1) < 0) {
        free(e->log);
        e->log = NULL;
        return -1;
    }
    if (count > 0) {
        for (int n = wbuf_closest(&a->log, start - 90000); n != a->log.next && wbuf_time(&a->log, n) <= start;
             n = (n + 1) % a->log.size) {
            wbuf_log(e->log, wbuf_time(&a->log, n), a->log.ratio[n], a->log.medium[n], a->log.special[n]);
        }
    }
    memmove(a->events + 1, a->events, (size_t)a->n_events * sizeof(int32_t));
    a->events[0] = idx;
    a->n_events++;
    journal_add(bk, si, idx, 0);
    return idx;
}

/* BetterAnalysis.nextSample(); bit 0 of the result: event created, bit 1: the station was reset */
static int next_sample(gq_bank *bk, int32_t si, int v, int64_t l, int64_t now) {
    gq_analysis *a = &bk->st[si];
    int flags = 0;
    double fs = a->def.sample_rate;
    a->sample_time = l;
    if (!a->started || l < a->latest_log_time) {
        int first = !a->started;
        analysis_reset(bk, si);
        report_state(a, GQ_INACTIVE, l);
        if (bk->trace && !first) {       /* the numpy detector does not report the very first sample either */
            bk->trace(si, a);
        }
        return first ? 0 : 2;
    }
    a->latest_log_time = l;

    if (a->status == GQ_INIT) {
        double progress = (double)a->init_progress;
        if (progress <= 4.0 * fs) {
            a->init_offset_sum += (double)v;
            a->init_offset_cnt++;
            if (progress >= 4.0 * fs * 0.25) {
                double d = a->init_offset_sum / (double)a->init_offset_cnt;
                tf_accept(&a->def, (double)v - d);
                tf_accept(&a->low, (double)v - d);
                tf_accept(&a->ultra, (double)v - d);
                a->init_ratio_sum += fabs(a->def.current_value);
                a->init_ratio_cnt++;
                a->long_avg = a->init_ratio_sum / (double)a->init_ratio_cnt;
            }
        } else if (progress <= 14.0 * fs) {
            double d = a->init_offset_sum / (double)a->init_offset_cnt;
            tf_accept(&a->def, (double)v - d);
            tf_accept(&a->low, (double)v - d);
            tf_accept(&a->ultra, (double)v - d);
            a->long_avg -= (a->long_avg - fabs(a->def.current_value)) / (fs * 6.0);
        } else {
            a->initial_offset = a->init_offset_sum / (double)a->init_offset_cnt;
            a->short_avg = a->long_avg;
            a->medium_avg = a->long_avg;
            a->special_avg = a->long_avg * 2.5;
            a->third_avg = a->long_avg;
            a->long_avg *= 0.75;
            a->status = GQ_IDLE;
        }
        a->init_progress++;
        report_state(a, GQ_INACTIVE, l);
        if (bk->trace) {
            bk->trace(si, a);
        }
        return 0;
    }

    tf_accept(&a->def, (double)v - a->initial_offset);
    tf_accept(&a->low, (double)v - a->initial_offset);
    tf_accept(&a->ultra, (double)v - a->initial_offset);

    double abs_filtered = fabs(a->def.current_value);
    a->short_avg -= (a->short_avg - abs_filtered) / (fs * 0.5);
    a->medium_avg -= (a->medium_avg - abs_filtered) / (fs * 6.0);
    a->third_avg -= (a->third_avg - abs_filtered) / (fs * 30.0);
    if (abs_filtered > a->special_avg) {
        a->special_avg = abs_filtered;
    } else {
        a->special_avg -= (a->special_avg - abs_filtered) / (fs * 40.0);
    }
    if (a->short_avg / a->long_avg < 4.0) {
        a->long_avg -= (a->long_avg - abs_filtered) / (fs * 200.0);
    }
    double ratio = a->short_avg / a->long_avg;

    if (a->status == GQ_IDLE && !wbuf_is_empty(&a->log) && !a->disabled) {
        int cond1 = a->short_avg / a->long_avg >= EVENT_THRESHOLD * 1.3 && l - a->event_timer > 200;
        int cond2 = a->short_avg / a->long_avg >= EVENT_THRESHOLD * 2.05 && l - a->event_timer > 100;
        int cond_main = a->short_avg / a->third_avg > 3.0;
        if (cond_main && (cond1 || cond2)) {
            /* extract(l - 90 s, l): from the first sample after l - 90 s (or the oldest one) up to l */
            int64_t first = wbuf_time(&a->log, wbuf_closest(&a->log, l - 90000));
            if (first <= l) {
                a->status = GQ_EVENT;
                if (event_new(bk, a, si, l, first, !a->sensitivity_valid) >= 0) {
                    flags |= 1;
                } else {
                    a->status = GQ_IDLE;
                }
            }
        }
    }
    if (a->short_avg / a->long_avg < EVENT_THRESHOLD) {
        a->event_timer = l;
    }

    if (a->status == GQ_EVENT && a->n_events > 0) {
        gq_event *event = &bk->events[a->events[0]];
        int64_t from_start = l - event->start;
        if ((double)from_start >= 7000.0 && a->medium_avg < a->third_avg * 0.95) {
            a->status = GQ_IDLE;
            event->end = l;              /* end() */
            event->updates_count++;
        }
        if ((double)from_start >= 300000.0) {
            analysis_reset(bk, si);      /* the event ran for the 5-minute maximum */
            report_state(a, GQ_INACTIVE, l);
            if (bk->trace) {
                bk->trace(si, a);
            }
            return flags | 2;
        }
        if (from_start >= 1000 &&
            (((double)from_start < 7500.0 && a->short_avg < a->long_avg * 1.25) ||
             a->short_avg < a->medium_avg * 0.12)) {
            a->status = GQ_IDLE;
            event->valid = 0;            /* endBadly() */
        }
    }

    double velocity = fabs(tf_velocity(&a->def));
    double velocity_low = fabs(tf_velocity(&a->low));
    double velocity_ultra = fabs(tf_velocity(&a->ultra));

    if (velocity > a->max_velocity) {
        a->max_velocity = velocity;
    }
    if (ratio > a->max_ratio || a->max_ratio_reset) {
        a->max_ratio = ratio * 1.25;
        if (a->max_ratio_reset) {
            a->max_velocity = velocity;
        }
        a->max_ratio_reset = 0;
    }

    if (l - now < 10000 && now - l < bk->store_ms) {
        float long_value = (float)a->long_avg;
        float f_ratio = (float)a->short_avg / long_value;
        float f_medium = (float)a->medium_avg / long_value;
        float f_special = (float)a->special_avg / long_value;
        wbuf_log(&a->log, l, f_ratio, f_medium, f_special);
        for (int r = 0; r < a->n_events; r++) {
            gq_event *e = &bk->events[a->events[r]];
            if (!e->valid || (e->end != 0 && l - e->end >= 90000)) {
                continue;
            }
            event_log(bk, a, e, l, f_ratio, f_medium, f_special, ratio, velocity, velocity_low, velocity_ultra);
        }
    }
    report_state(a, GQ_ACTIVE, l);
    if (bk->trace) {
        bk->trace(si, a);
    }
    return flags;
}

/* ---------------------------------------------------------------- exported interface */

GQ_EXPORT gq_bank *gq_bank_create(double fs, int32_t log_seconds, int32_t store_minutes) {
    if (fs <= 0.0 || log_seconds <= 0) {
        return NULL;
    }
    gq_bank *bk = (gq_bank *)calloc(1, sizeof(gq_bank));
    if (bk == NULL) {
        return NULL;
    }
    bk->fs = fs;
    bk->log_size = (int32_t)ceil((double)log_seconds * fs);     /* (int) Math.ceil(n * sps) */
    bk->store_ms = (int64_t)store_minutes * 60000;
    return bk;
}

GQ_EXPORT void gq_bank_destroy(gq_bank *bk) {
    if (bk == NULL) {
        return;
    }
    for (int i = 0; i < bk->n; i++) {
        wbuf_free(&bk->st[i].log);
        free(bk->st[i].events);
        free(bk->st[i].intervals);
    }
    for (int32_t i = 0; i < bk->n_events; i++) {
        event_log_free(&bk->events[i]);
    }
    free(bk->st);
    free(bk->events);
    free(bk->free_list);
    free(bk->journal);
    free(bk->pk_sorted);
    free(bk);
}

/*
 * Add a station. ``sos`` holds the three band-passes (default, low, ultra-low), each with
 * ``sections`` rows of [b0, b1, b2, a1, a2, gain]. Returns the station index or -1.
 */
GQ_EXPORT int32_t gq_bank_add(gq_bank *bk, double sensitivity, int32_t input_type, int32_t sensitivity_valid,
                              int32_t disabled, const double *sos, int32_t sections) {
    int moved = grow((void **)&bk->st, &bk->cap, bk->n + 1, sizeof(gq_analysis));
    if (moved < 0) {
        return -1;
    }
    if (moved) {
        bk->version++;
    }
    gq_analysis *a = &bk->st[bk->n];
    memset(a, 0, sizeof(*a));
    if (wbuf_init(&a->log, bk->log_size) < 0) {
        return -1;
    }
    a->status = GQ_IDLE;                 /* the Analysis constructor; the transformators do not exist yet */
    a->disabled = (int8_t)(disabled != 0);
    a->sensitivity_valid = (int8_t)(sensitivity_valid != 0);
    tf_init(&a->def, sos, sections, sensitivity, bk->fs, input_type);
    tf_init(&a->low, sos + sections * 6, sections, sensitivity, bk->fs, input_type);
    tf_init(&a->ultra, sos + sections * 12, sections, sensitivity, bk->fs, input_type);
    return bk->n++;
}

/*
 * Feed one record, as BetterAnalysis.analyse() -> decode() does: nextSample() for every sample,
 * sample k dated start + (long) (k * 1000 / fs). The very first sample of a station only creates
 * the transformators. Returns the bits of next_sample() or -1 on a bad argument.
 */
GQ_EXPORT int gq_bank_next(gq_bank *bk, int32_t si, const int32_t *samples, int32_t n, int64_t start, int64_t now) {
    if (bk == NULL || si < 0 || si >= bk->n || samples == NULL || n < 0) {
        return -1;
    }
    double step = 1000.0 / bk->fs;
    int flags = 0;
    for (int32_t k = 0; k < n; k++) {
        flags |= next_sample(bk, si, samples[k], start + (int64_t)((double)k * step), now);
    }
    return flags;
}

/* BetterAnalysis.reset() from outside (a gap, or a changed sample rate) */
GQ_EXPORT void gq_bank_reset(gq_bank *bk, int32_t si) {
    if (bk != NULL && si >= 0 && si < bk->n) {
        analysis_reset(bk, si);
    }
}

/* The 1-second maintenance of every station: AbstractStation.second() and BetterAnalysis.second() */
GQ_EXPORT void gq_bank_second(gq_bank *bk, int64_t now) {
    if (bk == NULL) {
        return;
    }
    for (int32_t si = 0; si < bk->n; si++) {
        gq_analysis *a = &bk->st[si];
        if (a->max_ratio > 0.0) {
            a->hist[a->hist_pos] = a->max_ratio;
            a->hist_pos = (a->hist_pos + 1) % GQ_HIST;
            if (a->hist_len < GQ_HIST) {
                a->hist_len++;
            }
            a->max_ratio_reset = 1;
        }
        int32_t kept = 0;
        for (int32_t r = 0; r < a->n_events; r++) {
            int32_t idx = a->events[r];
            gq_event *e = &bk->events[idx];
            if (e->end == 0 && e->valid) {
                a->events[kept++] = idx;
                continue;
            }
            event_remove_buffer(e);     /* removeBuffer() */
            int64_t age = now - e->end;
            if (e->valid && age < 2400000) {
                a->events[kept++] = idx;
                continue;
            }
            journal_add(bk, si, idx, 1);
            if (grow((void **)&bk->free_list, &bk->cap_free, bk->n_free + 1, sizeof(int32_t)) == 1 ||
                bk->cap_free > bk->n_free) {
                bk->free_list[bk->n_free++] = idx;
            }
        }
        a->n_events = kept;
    }
}

/* AbstractStation.getStateAt(): 1 active, 0 inactive, -1 unknown */
GQ_EXPORT int32_t gq_bank_state_at(gq_bank *bk, int32_t si, int64_t l) {
    if (bk == NULL || si < 0 || si >= bk->n) {
        return GQ_UNKNOWN;
    }
    const gq_analysis *a = &bk->st[si];
    for (int32_t i = 0; i < a->n_intervals; i++) {
        if (l < a->intervals[i].start || l >= a->intervals[i].end) {
            continue;
        }
        return a->intervals[i].state;
    }
    return GQ_UNKNOWN;
}

/* AbstractStation.getEventAt(): the event's index in the bank's table, or -1 */
GQ_EXPORT int32_t gq_bank_event_at(gq_bank *bk, int32_t si, int64_t l, int64_t tolerance) {
    if (bk == NULL || si < 0 || si >= bk->n) {
        return -1;
    }
    const gq_analysis *a = &bk->st[si];
    for (int32_t r = 0; r < a->n_events; r++) {
        int32_t idx = a->events[r];
        const gq_event *e = &bk->events[idx];
        int64_t earliest = e->p_wave - tolerance;
        if (!e->valid || l < earliest || (e->end != 0 && l >= e->end - tolerance)) {
            continue;
        }
        return idx;
    }
    return -1;
}

GQ_EXPORT void *gq_bank_analysis_ptr(gq_bank *bk) {
    return bk->st;
}

GQ_EXPORT void *gq_bank_events_ptr(gq_bank *bk) {
    return bk->events;
}

GQ_EXPORT int32_t gq_bank_count(gq_bank *bk) {
    return bk->n;
}

GQ_EXPORT int32_t gq_bank_capacity(gq_bank *bk) {
    return bk->cap;
}

GQ_EXPORT int32_t gq_bank_event_capacity(gq_bank *bk) {
    return bk->cap_events;
}

GQ_EXPORT int32_t gq_bank_version(gq_bank *bk) {
    return bk->version;
}

/* Events created or removed since the last gq_journal_clear(): pairs (station * 4 + kind, event) */
GQ_EXPORT const int32_t *gq_bank_journal(gq_bank *bk) {
    return bk->journal;
}

GQ_EXPORT int32_t gq_bank_journal_count(gq_bank *bk) {
    return bk->n_journal / 2;
}

GQ_EXPORT void gq_journal_clear(gq_bank *bk) {
    bk->n_journal = 0;
}

/* Optional: called with (station, gq_analysis *) after every nextSample() */
GQ_EXPORT void gq_bank_set_trace(gq_bank *bk, gq_trace_fn fn) {
    bk->trace = fn;
}

GQ_EXPORT size_t gq_sizeof_transformator(void) {
    return sizeof(gq_transformator);
}

GQ_EXPORT size_t gq_sizeof_event(void) {
    return sizeof(gq_event);
}

GQ_EXPORT size_t gq_sizeof_analysis(void) {
    return sizeof(gq_analysis);
}

GQ_EXPORT size_t gq_offset_hist(void) {
    return offsetof(gq_analysis, hist);
}
