/*
 * Single-threaded kernels with very different power and performance behaviour:
 * from pure arithmetic, where speed scales with clock frequency, to pointer
 * chasing through DRAM, where it barely does.
 *
 *   work <name> [rounds]
 *
 * Data is set up first; the simulated region of interest starts afterwards.
 * Each kernel runs until the simulator's instruction limit (or `rounds`).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_SIM
#include "sim_api.h"
#else
#define SimRoiStart() ((void)0)
#define SimRoiEnd() ((void)0)
#endif

#define KI 1024u
#define MI (1024u * 1024u)

static uint64_t seed = 0x9e3779b97f4a7c15ull;
static inline uint64_t rnd(void)
{
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return seed;
}

static void *alloc(size_t bytes)
{
    void *p = malloc(bytes);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    memset(p, 1, bytes);
    return p;
}

/* ---- compute bound ---- */
static uint64_t int_mix(uint64_t s, unsigned n)
{
    uint64_t a = s | 1, b = 0x1234567, c = 7, d = 99;
    for (unsigned i = 0; i < n; i++) {
        a = a * 0x5851f42d4c957f2dull + i;
        b ^= (a >> 17) + (b << 3);
        c += b ^ (c >> 5);
        d = (d << 7 | d >> 57) + a;
    }
    return a ^ b ^ c ^ d;
}

static uint64_t fp_poly(uint64_t s, unsigned n)
{
    double x0 = 0.5 + (s & 7) * 0.01, x1 = 0.25, x2 = 0.75, x3 = 0.125;
    for (unsigned i = 0; i < n; i++) {
        x0 = x0 * 0.999999 + 0.000001;
        x1 = (x1 * x1 + 0.5) * 0.7;
        x2 = x2 * 0.5 + x0 * 0.25 + 0.1;
        x3 = (x3 + x2) * 0.4999;
    }
    return (uint64_t)((x0 + x1 + x2 + x3) * 1e9);
}

/* a dependent chain of divides: long latency, low power, scales with clock */
static uint64_t divide(uint64_t s, unsigned n)
{
    uint64_t v = s | 0x100000001ull;
    for (unsigned i = 0; i < n; i++)
        v = 0xfffffffffffull / ((v & 0xffff) + 3) + i;
    return v;
}

/* ---- branches ---- */
static uint64_t branchy(uint64_t s, unsigned n)
{
    for (unsigned i = 0; i < n; i++) {
        uint64_t r = rnd();
        if (r & 1)
            s += r >> 3;
        else if (r & 2)
            s ^= r << 1;
        else if (r & 4)
            s -= i;
        else
            s = s * 3 + 1;
    }
    return s;
}

/* ---- pointer chasing over a chosen footprint ---- */
typedef struct node { struct node *next; char pad[56]; } node_t;

static node_t *make_ring(size_t bytes)
{
    size_t n = bytes / sizeof(node_t);
    node_t *m = alloc(n * sizeof(node_t));
    uint32_t *order = alloc(n * sizeof(uint32_t));
    for (size_t i = 0; i < n; i++)
        order[i] = i;
    for (size_t i = n - 1; i > 0; i--) {
        size_t j = rnd() % (i + 1);
        uint32_t t = order[i];
        order[i] = order[j];
        order[j] = t;
    }
    for (size_t i = 0; i < n; i++)
        m[order[i]].next = &m[order[(i + 1) % n]];
    free(order);
    return m;
}

static uint64_t chase(node_t **p, unsigned n)
{
    node_t *q = *p;
    for (unsigned i = 0; i < n; i++)
        q = q->next;
    *p = q;
    return (uintptr_t)q & 0xfff;
}

/* ---- streaming, tables, matrices ---- */
static uint64_t triad(double *a, const double *b, const double *c, size_t *at, size_t len, unsigned n)
{
    size_t i = *at;
    for (unsigned k = 0; k < n; k++) {
        a[i] = b[i] + 3.0 * c[i];
        if (++i == len)
            i = 0;
    }
    *at = i;
    return (uint64_t)a[0];
}

static uint64_t lookups(const uint64_t *t, size_t mask, uint64_t s, unsigned n)
{
    for (unsigned i = 0; i < n; i++) {
        uint64_t r = rnd();
        s += t[r & mask] ^ (r >> 40);
    }
    return s;
}

static uint64_t crc(const uint8_t *buf, size_t mask, size_t *at, unsigned n)
{
    uint32_t c = 0xffffffffu;
    size_t i = *at;
    for (unsigned k = 0; k < n; k++, i++) {
        c ^= buf[i & mask];
        for (int b = 0; b < 4; b++)
            c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1)));
    }
    *at = i;
    return c;
}

static uint64_t matmul(const double *a, const double *b, double *c, int n, int block, int *row)
{
    /* one row block per call */
    int i0 = *row;
    for (int i = i0; i < i0 + 4 && i < n; i++)
        for (int jj = 0; jj < n; jj += block)
            for (int kk = 0; kk < n; kk += block)
                for (int j = jj; j < jj + block && j < n; j++) {
                    double t = 0;
                    for (int k = kk; k < kk + block && k < n; k++)
                        t += a[i * n + k] * b[k * n + j];
                    c[i * n + j] += t;
                }
    *row = (i0 + 4) % n;
    return (uint64_t)c[i0 * n];
}

static int cmp_u32(const void *x, const void *y)
{
    uint32_t a = *(const uint32_t *)x, b = *(const uint32_t *)y;
    return (a > b) - (a < b);
}

static uint64_t sort_some(uint32_t *v, size_t n)
{
    for (size_t i = 0; i < n; i++)
        v[i] = (uint32_t)rnd();
    qsort(v, n, sizeof *v, cmp_u32);
    return v[n / 2];
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <workload> [rounds]\n", argv[0]);
        return 2;
    }
    const char *w = argv[1];
    long rounds = argc > 2 ? atol(argv[2]) : 1000000;
    uint64_t s = 1;
    node_t *small = NULL, *big = NULL;
    double *x = NULL, *y = NULL, *z = NULL;
    uint64_t *table = NULL;
    uint8_t *bytes = NULL;
    uint32_t *keys = NULL;
    size_t at = 0, len = 0;
    int row = 0, n = 0;

#define IS(name) (strcmp(w, name) == 0)
    if (IS("chase_l2"))
        small = make_ring(160 * KI);
    else if (IS("chase_l3"))
        small = make_ring(3 * MI);
    else if (IS("chase_dram") || IS("phase_int_mem"))
        big = make_ring(32 * MI);
    if (IS("stream") || IS("phase_fp_stream")) {
        len = 2 * MI;
        x = alloc(len * 8);
        y = alloc(len * 8);
        z = alloc(len * 8);
    }
    if (IS("matmul_small") || IS("matmul_large")) {
        n = IS("matmul_small") ? 96 : 640;
        x = alloc((size_t)n * n * 8);
        y = alloc((size_t)n * n * 8);
        z = alloc((size_t)n * n * 8);
    }
    if (IS("lookup") || IS("phase_branch_lookup"))
        table = alloc(4 * MI * 8);
    if (IS("crc"))
        bytes = alloc(1 * MI);
    if (IS("sort"))
        keys = alloc(64 * KI * 4);

    SimRoiStart();
    for (long r = 0; r < rounds; r++) {
        /* phase workloads switch behaviour every few million instructions */
        int phase = (r / 40) & 1;
        if (IS("int_mix"))
            s += int_mix(s, 10000);
        else if (IS("fp_poly"))
            s += fp_poly(s, 10000);
        else if (IS("divide"))
            s += divide(s, 10000);
        else if (IS("branchy"))
            s = branchy(s, 5000);
        else if (IS("chase_l2") || IS("chase_l3"))
            s += chase(&small, 20000);
        else if (IS("chase_dram"))
            s += chase(&big, 5000);
        else if (IS("stream"))
            s += triad(x, y, z, &at, len, 10000);
        else if (IS("lookup"))
            s = lookups(table, 4 * MI - 1, s, 5000);
        else if (IS("crc"))
            s += crc(bytes, MI - 1, &at, 3000);
        else if (IS("matmul_small"))
            s += matmul(x, y, z, n, 32, &row);
        else if (IS("matmul_large"))
            s += matmul(x, y, z, n, n, &row);
        else if (IS("sort"))
            s += sort_some(keys, 2 * KI);
        else if (IS("phase_int_mem")) {
            /* a memory instruction costs far more time than an ALU one */
            if (phase)
                s += chase(&big, 2000);
            else
                s += int_mix(s, 10000);
        } else if (IS("phase_fp_stream"))
            s += phase ? triad(x, y, z, &at, len, 10000) : fp_poly(s, 8000);
        else if (IS("phase_branch_lookup"))
            s = phase ? lookups(table, 4 * MI - 1, s, 4000) : branchy(s, 4000);
        else {
            fprintf(stderr, "unknown workload %s\n", w);
            return 2;
        }
    }
    SimRoiEnd();
    printf("%s checksum %llu\n", w, (unsigned long long)s);
    return 0;
}
