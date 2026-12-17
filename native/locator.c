/* The hypocenter search's hot loop, for the single-station and multi-station paths.
 *
 * Locator.scan_area in Python evaluates thousands of candidate points, each with a ternary
 * search over depth and a median over the stations' origin times. The arithmetic is small
 * but the Python-level orchestration competes with the engine thread for the GIL, and the
 * wall time of a location grows to seconds during a busy minute. This file does the same
 * per-candidate work in C, called through ctypes (which releases the GIL for the call).
 *
 * scan_area() writes one row per candidate: correct arrivals, summed squared error, origin
 * and depth. The caller folds them exactly as Locator.scan_area does.
 *
 * Build: python tools/build_native.py  (native/ *.c -> gqproxy/_native/ *.so|*.dll)
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#define PI 3.14159265358979323846
#define MAX_DEPTH 750.0
#define NO_ARRIVAL (-999.0)
#define ANGLE_MIN 0.0
#define ANGLE_MAX 150.0
#define MAX_EVENTS 256
#define UNKNOWN_ORIGIN INT64_MIN
/* geo.py's constants, kept exactly: GlobalQuake's 6379 km radius against a 40082 km
 * circumference (the two do not cancel, and the locator's tie-breaks feel it). */
#define EARTH_RADIUS 6379.0
#define EARTH_CIRCUMFERENCE 40082.0

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

/* GlobalQuake's getPWaveTravelTimeFast: bilinear on the P table, NO_ARRIVAL outside. */
static double travel_time(const float *table, int nx, int ny, double depth, double angle)
{
    double x = (depth / MAX_DEPTH) * (nx - 1);
    double y = ((angle - ANGLE_MIN) / (ANGLE_MAX - ANGLE_MIN)) * (ny - 1);
    if (x < 0.0 || y < 0.0 || x > (double)(nx - 1) || y > (double)(ny - 1))
        return NO_ARRIVAL;
    int x0 = (int)x, y0 = (int)y;
    int x1 = x0 == nx - 1 ? x0 : x0 + 1;
    int y1 = y0 == ny - 1 ? y0 : y0 + 1;
    double tx = x - x0, ty = y - y0;
    double q00 = table[(size_t)x0 * ny + y0];
    double q10 = table[(size_t)x1 * ny + y0];
    double q01 = table[(size_t)x0 * ny + y1];
    double q11 = table[(size_t)x1 * ny + y1];
    return (1.0 - tx) * (1.0 - ty) * q00 + tx * (1.0 - ty) * q10
         + (1.0 - tx) * ty * q01 + tx * ty * q11;
}

/* Central angle in degrees, from the same haversine as geo.gcd + to_angle. */
static double central_angle(double lat1, double lon1, double lat2, double lon2)
{
    double p1 = lat1 * PI / 180.0, l1 = lon1 * PI / 180.0;
    double p2 = lat2 * PI / 180.0, l2 = lon2 * PI / 180.0;
    double sp = sin((p2 - p1) / 2.0), sl = sin((l2 - l1) / 2.0);
    double a = sp * sp + cos(p1) * cos(p2) * sl * sl;
    if (a < 0.0) a = 0.0;
    if (a > 1.0) a = 1.0;
    double km = EARTH_RADIUS * 2.0 * atan2(sqrt(a), sqrt(1.0 - a));
    return (km / EARTH_CIRCUMFERENCE) * 360.0;
}

/* quickselect: the k-th smallest of values[0..n), reordering the array. */
static int64_t select_kth(int64_t *values, int n, int k)
{
    if (n <= 0)
        return 0;
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        int64_t pivot = values[(lo + hi) / 2];
        int i = lo, j = hi;
        while (i <= j) {
            while (values[i] < pivot) i++;
            while (values[j] > pivot) j--;
            if (i <= j) {
                int64_t tmp = values[i];
                values[i] = values[j];
                values[j] = tmp;
                i++;
                j--;
            }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else break;
    }
    return values[k];
}

/* Locator._evaluate for one candidate at one depth. */
static void evaluate(const float *table, int nx, int ny, int n_events,
                     const double *angle, const double *corr, const int64_t *p_wave,
                     double depth, double inaccuracy,
                     double *out_correct, double *out_err, int64_t *out_origin)
{
    int64_t origins[MAX_EVENTS];
    int64_t scratch[MAX_EVENTS] = {0};
    for (int j = 0; j < n_events; j++) {
        double tt = travel_time(table, nx, ny, depth, angle[j]);
        if (tt == NO_ARRIVAL)
            origins[j] = UNKNOWN_ORIGIN;
        else
            origins[j] = p_wave[j] - (int64_t)((tt + corr[j]) * 1000.0);
        scratch[j] = origins[j];
    }
    int64_t median = select_kth(scratch, n_events, (n_events - 1) / 2);
    if (median == UNKNOWN_ORIGIN) {
        *out_correct = 0.0;
        *out_err = DBL_MAX;
        *out_origin = median;
        return;
    }
    int correct = 0;
    double err = 0.0;
    for (int j = 0; j < n_events; j++) {
        double diff;
        if (origins[j] == UNKNOWN_ORIGIN)
            diff = 1.0e12;                      /* no arrival there: a pick this depth cannot explain */
        else
            diff = fabs((double)(origins[j] - median));
        if (diff < inaccuracy) {
            correct++;
            double e = diff / 1000.0;
            err += e * e;
        } else {
            double e = ((diff - inaccuracy) * 0.2 + inaccuracy) / 1000.0;
            err += e * e;
        }
    }
    *out_correct = (double)correct;
    *out_err = err;
    *out_origin = median;
}

static double heuristic(double correct, double err)
{
    return (correct * correct) / (err * err);   /* 0/0 -> NaN, as in Java */
}

static int select_first(double c1, double e1, double c2, double e2)
{
    double h1 = heuristic(c1, e1);
    double h2 = heuristic(c2, e2);
    int first = c1 > (double)((int64_t)(c2 * 1.3));
    int second = c2 > (double)((int64_t)(c1 * 1.3));
    return first || (!second && h1 > h2);
}

/* Locator._depth_search for one candidate point. */
static void depth_search(const float *table, int nx, int ny, int n_events,
                         const double *angle, const double *corr, const int64_t *p_wave,
                         int iterations, double inaccuracy,
                         double *out_correct, double *out_err, int64_t *out_origin, double *out_depth)
{
    double lower = 0.0, upper = MAX_DEPTH;
    double h1c, h1e, h2c, h2e, c, e;
    int64_t h1o, h2o, o;
    evaluate(table, nx, ny, n_events, angle, corr, p_wave, lower + (upper - lower) / 3.0, inaccuracy,
             &h1c, &h1e, &h1o);
    evaluate(table, nx, ny, n_events, angle, corr, p_wave, lower + (upper - lower) * (2.0 / 3.0), inaccuracy,
             &h2c, &h2e, &h2o);
    double best_c = 0.0, best_e = INFINITY, best_d = 0.0;
    int64_t best_o = 0;
    for (int i = 0; i < iterations; i++) {
        int go_up = select_first(h1c, h1e, h2c, h2e);
        /* Java swaps its two references before narrowing the range */
        double tc = h1c, te = h1e;
        int64_t to = h1o;
        h1c = h2c; h1e = h2e; h1o = h2o;
        h2c = tc;  h2e = te;  h2o = to;
        if (go_up) upper = (upper + lower) / 2.0;
        else       lower = (upper + lower) / 2.0;
        double depth = go_up ? lower + (upper - lower) / 3.0 : lower + (upper - lower) * (2.0 / 3.0);
        evaluate(table, nx, ny, n_events, angle, corr, p_wave, depth, inaccuracy, &c, &e, &o);
        if (go_up) { h1c = c; h1e = e; h1o = o; }
        else       { h2c = c; h2e = e; h2o = o; }
        if (select_first(c, e, best_c, best_e)) {
            best_c = c; best_e = e; best_o = o; best_d = depth;
        }
    }
    for (int extra = 0; extra < 2; extra++) {
        double depth = extra == 0 ? 0.0 : 10.0;
        evaluate(table, nx, ny, n_events, angle, corr, p_wave, depth, inaccuracy, &c, &e, &o);
        if (select_first(c, e, best_c, best_e)) {
            best_c = c; best_e = e; best_o = o; best_d = depth;
        }
    }
    *out_correct = best_c;
    *out_err = best_e;
    *out_origin = best_o;
    *out_depth = best_d;
}

EXPORT void scan_area(int n_points, int n_events, int iterations, double inaccuracy,
               const double *point_lat, const double *point_lon,
               const double *event_lat, const double *event_lon, const double *corr,
               const int64_t *p_wave,
               const float *table, int nx, int ny,
               double *out_correct, double *out_err, int64_t *out_origin, double *out_depth)
{
    if (n_events <= 0 || n_events > MAX_EVENTS)
        return;
    double angle[MAX_EVENTS];
    for (int i = 0; i < n_points; i++) {
        for (int j = 0; j < n_events; j++)
            angle[j] = central_angle(point_lat[i], point_lon[i], event_lat[j], event_lon[j]);
        depth_search(table, nx, ny, n_events, angle, corr, p_wave, iterations, inaccuracy,
                     &out_correct[i], &out_err[i], &out_origin[i], &out_depth[i]);
    }
}
