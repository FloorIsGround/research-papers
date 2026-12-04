#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Deterministic xoshiro256** PRNG for reproducible standalone C baseline */
static inline uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

typedef struct {
    uint64_t s[4];
} rng_t;

static void rng_seed(rng_t *r, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; ++i) r->s[i] = splitmix64(&x);
}

static inline uint64_t rng_next(rng_t *r) {
    const uint64_t result = rotl64(r->s[1] * 5, 7) * 9;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl64(r->s[3], 45);
    return result;
}

static inline double rng_uniform01(rng_t *r) {
    return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

static inline int rng_int(rng_t *r, int bound) {
    return (int)(rng_next(r) % (uint64_t)bound);
}

static inline double calc_aux(double sum1, double sum2, int M, int J, double w_ov, double w_mean) {
    double m = sum1 / (double)J;
    double ov = (sum2 / (double)J) / fmax(1e-9, m * m);
    double dm = (m - 0.50 * (double)M) / (double)M;
    return w_ov * (ov - 1.0) + w_mean * dm * dm;
}

static int cmp_i64(const void *a, const void *b) {
    int64_t va = *(const int64_t *)a;
    int64_t vb = *(const int64_t *)b;
    return (va > vb) - (va < vb);
}

void sa_optimize_c(
    int M,
    int J,
    int n_swaps,
    uint64_t seed,
    double w_ov,
    double w_mean,
    int64_t *out_subset
) {
    rng_t rng;
    rng_seed(&rng, seed);

    uint8_t *in_set = (uint8_t *)calloc((size_t)(M + 1), sizeof(uint8_t));
    int32_t *sum_cnt = (int32_t *)calloc((size_t)(2 * M + 2), sizeof(int32_t));
    int32_t *diff_cnt = (int32_t *)calloc((size_t)(M + 1), sizeof(int32_t));
    int *cur = (int *)malloc((size_t)J * sizeof(int));
    int *best_cur = (int *)malloc((size_t)J * sizeof(int));

    int count = 0;
    while (count < J) {
        int cand = 1 + rng_int(&rng, M);
        if (!in_set[cand]) {
            in_set[cand] = 1;
            cur[count++] = cand;
        }
    }

    int64_t cur_4cyc = 0;
    double s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < J; ++i) {
        int xi = cur[i];
        s1 += (double)xi;
        s2 += (double)xi * (double)xi;
        cur_4cyc += sum_cnt[2 * xi];
        sum_cnt[2 * xi] += 1;
        for (int j = i + 1; j < J; ++j) {
            int xj = cur[j];
            int s = xi + xj;
            int d = xi > xj ? (xi - xj) : (xj - xi);
            cur_4cyc += sum_cnt[s] + diff_cnt[d];
            sum_cnt[s] += 1;
            diff_cnt[d] += 1;
        }
    }

    double cur_e = (double)cur_4cyc + calc_aux(s1, s2, M, J, w_ov, w_mean);
    double best_e = cur_e;
    memcpy(best_cur, cur, (size_t)J * sizeof(int));

    int denom = n_swaps > 1 ? n_swaps : 1;
    for (int step = 0; step < n_swaps; ++step) {
        int pos = rng_int(&rng, J);
        int old_x = cur[pos];
        int new_x = 1 + rng_int(&rng, M);
        if (in_set[new_x]) continue;

        int64_t delta = 0;
        sum_cnt[2 * old_x] -= 1;
        delta -= sum_cnt[2 * old_x];
        for (int k = 0; k < J; ++k) {
            if (k == pos) continue;
            int xk = cur[k];
            int s = old_x + xk;
            int d = old_x > xk ? (old_x - xk) : (xk - old_x);
            sum_cnt[s] -= 1;
            diff_cnt[d] -= 1;
            delta -= sum_cnt[s] + diff_cnt[d];
        }

        delta += sum_cnt[2 * new_x];
        sum_cnt[2 * new_x] += 1;
        for (int k = 0; k < J; ++k) {
            if (k == pos) continue;
            int xk = cur[k];
            int s = new_x + xk;
            int d = new_x > xk ? (new_x - xk) : (xk - new_x);
            delta += sum_cnt[s] + diff_cnt[d];
            sum_cnt[s] += 1;
            diff_cnt[d] += 1;
        }

        int64_t new_4cyc = cur_4cyc + delta;
        double ns1 = s1 - (double)old_x + (double)new_x;
        double ns2 = s2 - (double)old_x * (double)old_x + (double)new_x * (double)new_x;
        double new_e = (double)new_4cyc + calc_aux(ns1, ns2, M, J, w_ov, w_mean);

        double temp = 6.0 * (1.0 - (double)step / (double)denom);
        if (temp < 0.05) temp = 0.05;
        if (new_e <= cur_e || rng_uniform01(&rng) < exp((cur_e - new_e) / temp)) {
            in_set[old_x] = 0;
            in_set[new_x] = 1;
            cur[pos] = new_x;
            cur_4cyc = new_4cyc;
            s1 = ns1;
            s2 = ns2;
            cur_e = new_e;
            if (cur_e < best_e) {
                best_e = cur_e;
                memcpy(best_cur, cur, (size_t)J * sizeof(int));
            }
        } else {
            sum_cnt[2 * new_x] -= 1;
            for (int k = 0; k < J; ++k) {
                if (k == pos) continue;
                int xk = cur[k];
                int d = new_x > xk ? (new_x - xk) : (xk - new_x);
                sum_cnt[new_x + xk] -= 1;
                diff_cnt[d] -= 1;
            }
            sum_cnt[2 * old_x] += 1;
            for (int k = 0; k < J; ++k) {
                if (k == pos) continue;
                int xk = cur[k];
                int d = old_x > xk ? (old_x - xk) : (xk - old_x);
                sum_cnt[old_x + xk] += 1;
                diff_cnt[d] += 1;
            }
        }
    }

    for (int i = 0; i < J; ++i) out_subset[i] = (int64_t)best_cur[i];
    qsort(out_subset, (size_t)J, sizeof(int64_t), cmp_i64);

    free(in_set);
    free(sum_cnt);
    free(diff_cnt);
    free(cur);
    free(best_cur);
}
