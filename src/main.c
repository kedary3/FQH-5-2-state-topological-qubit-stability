#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.14159265358979323846
#define MAX_PATH_LEN 256

typedef enum {
    MODE_FIXED_AREA = 0,
    MODE_SCALED_AREA = 1
} LayoutMode;

typedef struct {
    int samples;
    int qmin;
    int qmax;
    int qmult;
    int noise_steps;
    double noise_min;
    double noise_max;
    LayoutMode mode;

    /* Geometry: lengths in units of magnetic length l_B. */
    double device_side;
    double internal_ratio;
    double corr_length;
    int field_modes;

    /* 5/2-state phenomenology: energies in units of the clean gap scale Delta0. */
    double xi_E;
    double xi_U;
    double split_prefactor;
    double braid_prefactor;
    double base_gap;
    double kappa;
    double llmix_coeff;
    double width_ratio;
    double width_coeff;
    double plateau_width;
    double fill_coupling;
    double disorder_gap_coeff;
    double crowding_coeff;
    double disorder_split_coeff;
    double edge_noise_coeff;

    /* Activated failure model. */
    double temp_base;
    double thermal_noise_coeff;
    double gate_time;
    double attempt_rate;

    uint64_t seed;
    char phase_output[MAX_PATH_LEN];
    char landscape_output[MAX_PATH_LEN];
    int landscape_qubits;
    double landscape_noise;
} Config;

typedef struct {
    double x;
    double y;
} Vec2;

typedef struct {
    Vec2 center;
    Vec2 anyon[4];
    double crowding_raw;
    double edge_exposure;
    double split_clean;
    double braid_clean;
} Qubit;

typedef struct {
    int qcount;
    int grid;
    int anyon_count;
    double side;
    double cell_side;
    double internal_spacing;
    Qubit *qubits;
    Vec2 *anyon_positions;
} Layout;

typedef struct {
    double avg_plateau;
    double avg_global_fill_shift;
    double avg_mean_gap;
    double avg_min_gap;
    double avg_mean_split;
    double avg_mean_braid;
    double avg_mean_local_noise;
    double avg_mean_barrier;
    double avg_min_barrier;
    double avg_per_qubit_fail;
    double avg_device_fail;
    double meltdown_fraction;
} SweepStats;

typedef struct {
    double local_noise;
    double gap;
    double split;
    double braid;
    double barrier;
    double fail_prob;
} LocalMetrics;

typedef struct {
    uint64_t state;
    uint64_t inc;
} Rng;

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [options]\n"
            "\n"
            "Sweeps topological-qubit count and noise strength for a phenomenological\\n"
            "nu=5/2 FQHE topological-qubit protection model.\\n"
            "\n"
            "Options:\n"
            "  --samples N              Monte Carlo samples per grid point (default 500)\n"
            "  --qmin N                 Minimum qubit count (default 1)\n"
            "  --qmax N                 Maximum qubit count (default 256)\n"
            "  --qmult N                Multiplicative qubit step (default 2)\n"
            "  --noise-min X            Minimum noise amplitude (default 0.00)\n"
            "  --noise-max X            Maximum noise amplitude (default 0.30)\n"
            "  --noise-steps N          Number of noise points (default 16)\n"
            "  --mode fixed-area|scaled-area\n"
            "                           Layout scaling mode (default fixed-area)\n"
            "  --device-side X          Device side for fixed-area mode, or cell side\\n"
            "                           for scaled-area mode, in l_B (default 64.0)\n"
            "  --internal-ratio X       Internal anyon spacing / cell side (default 0.32)\n"
            "  --corr-length X          Disorder correlation length in l_B (default 7.0)\n"
            "  --field-modes N          Number of random Fourier modes (default 24)\n"
            "  --kappa X                Landau-level mixing parameter (default 0.75)\n"
            "  --plateau-width X        Effective 5/2 plateau half-width in filling-factor\\n"
            "                           units (default 0.012)\n"
            "  --seed N                 RNG seed (default 123456789)\n"
            "  --output FILE            Phase-diagram CSV (default phase_diagram.csv)\n"
            "  --landscape FILE         Per-qubit landscape CSV (default landscape.csv)\n"
            "  --landscape-qubits N     Qubit count for landscape dump (default 16)\n"
            "  --landscape-noise X      Noise for landscape dump (default 0.15)\n"
            "  --help                   Show this message\n",
            prog);
}

static void config_defaults(Config *cfg) {
    cfg->samples = 500;
    cfg->qmin = 1;
    cfg->qmax = 256;
    cfg->qmult = 2;
    cfg->noise_steps = 16;
    cfg->noise_min = 0.0;
    cfg->noise_max = 0.30;
    cfg->mode = MODE_FIXED_AREA;

    cfg->device_side = 64.0;
    cfg->internal_ratio = 0.32;
    cfg->corr_length = 7.0;
    cfg->field_modes = 24;

    cfg->xi_E = 2.3;
    cfg->xi_U = 2.7;
    cfg->split_prefactor = 0.40;
    cfg->braid_prefactor = 0.25;
    cfg->base_gap = 1.0;
    cfg->kappa = 0.75;
    cfg->llmix_coeff = 0.35;
    cfg->width_ratio = 0.35;
    cfg->width_coeff = 0.10;
    cfg->plateau_width = 0.012;
    cfg->fill_coupling = 0.020;
    cfg->disorder_gap_coeff = 0.55;
    cfg->crowding_coeff = 0.060;
    cfg->disorder_split_coeff = 0.45;
    cfg->edge_noise_coeff = 0.18;

    cfg->temp_base = 0.030;
    cfg->thermal_noise_coeff = 0.35;
    cfg->gate_time = 1.0;
    cfg->attempt_rate = 0.020;

    cfg->seed = 123456789ULL;
    snprintf(cfg->phase_output, sizeof(cfg->phase_output), "phase_diagram.csv");
    snprintf(cfg->landscape_output, sizeof(cfg->landscape_output), "landscape.csv");
    cfg->landscape_qubits = 16;
    cfg->landscape_noise = 0.15;
}

static int parse_int(const char *s, int *out) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || errno == ERANGE) {
        return 0;
    }
    *out = (int)v;
    return 1;
}

static int parse_u64(const char *s, uint64_t *out) {
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (end == s || *end != '\0' || errno == ERANGE) {
        return 0;
    }
    *out = (uint64_t)v;
    return 1;
}

static int parse_double(const char *s, double *out) {
    char *end = NULL;
    double v = strtod(s, &end);
    if (end == s || *end != '\0' || errno == ERANGE) {
        return 0;
    }
    *out = v;
    return 1;
}

static int parse_args(int argc, char **argv, Config *cfg) {
    int i;
    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--samples") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], &cfg->samples)) return -1;
        } else if (strcmp(argv[i], "--qmin") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], &cfg->qmin)) return -1;
        } else if (strcmp(argv[i], "--qmax") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], &cfg->qmax)) return -1;
        } else if (strcmp(argv[i], "--qmult") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], &cfg->qmult)) return -1;
        } else if (strcmp(argv[i], "--noise-min") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], &cfg->noise_min)) return -1;
        } else if (strcmp(argv[i], "--noise-max") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], &cfg->noise_max)) return -1;
        } else if (strcmp(argv[i], "--noise-steps") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], &cfg->noise_steps)) return -1;
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            ++i;
            if (strcmp(argv[i], "fixed-area") == 0) {
                cfg->mode = MODE_FIXED_AREA;
            } else if (strcmp(argv[i], "scaled-area") == 0) {
                cfg->mode = MODE_SCALED_AREA;
            } else {
                return -1;
            }
        } else if (strcmp(argv[i], "--device-side") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], &cfg->device_side)) return -1;
        } else if (strcmp(argv[i], "--internal-ratio") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], &cfg->internal_ratio)) return -1;
        } else if (strcmp(argv[i], "--corr-length") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], &cfg->corr_length)) return -1;
        } else if (strcmp(argv[i], "--field-modes") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], &cfg->field_modes)) return -1;
        } else if (strcmp(argv[i], "--kappa") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], &cfg->kappa)) return -1;
        } else if (strcmp(argv[i], "--plateau-width") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], &cfg->plateau_width)) return -1;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            if (!parse_u64(argv[++i], &cfg->seed)) return -1;
        } else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            ++i;
            snprintf(cfg->phase_output, sizeof(cfg->phase_output), "%s", argv[i]);
        } else if (strcmp(argv[i], "--landscape") == 0 && i + 1 < argc) {
            ++i;
            snprintf(cfg->landscape_output, sizeof(cfg->landscape_output), "%s", argv[i]);
        } else if (strcmp(argv[i], "--landscape-qubits") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], &cfg->landscape_qubits)) return -1;
        } else if (strcmp(argv[i], "--landscape-noise") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], &cfg->landscape_noise)) return -1;
        } else {
            return -1;
        }
    }

    if (cfg->samples <= 0 || cfg->qmin <= 0 || cfg->qmax < cfg->qmin ||
        cfg->qmult <= 0 || cfg->noise_steps <= 0 || cfg->device_side <= 0.0 ||
        cfg->internal_ratio <= 0.0 || cfg->internal_ratio >= 0.95 ||
        cfg->corr_length <= 0.0 || cfg->field_modes <= 0 ||
        cfg->plateau_width <= 0.0) {
        return -1;
    }
    return 1;
}

static uint64_t splitmix64_next(uint64_t *x) {
    uint64_t z;
    *x += 0x9e3779b97f4a7c15ULL;
    z = *x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rng_seed(Rng *rng, uint64_t seed) {
    uint64_t sm = seed;
    rng->state = 0U;
    rng->inc = (splitmix64_next(&sm) << 1u) | 1u;
    (void)splitmix64_next(&sm);
    rng->state = splitmix64_next(&sm);
}

static uint32_t rng_u32(Rng *rng) {
    uint64_t oldstate = rng->state;
    uint32_t xorshifted;
    uint32_t rot;
    rng->state = oldstate * 6364136223846793005ULL + rng->inc;
    xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
    rot = (uint32_t)(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
}

static double rng_uniform(Rng *rng) {
    return ((double)rng_u32(rng) + 0.5) / 4294967296.0;
}

static double rng_normal(Rng *rng) {
    double u1 = rng_uniform(rng);
    double u2 = rng_uniform(rng);
    if (u1 < 1e-12) {
        u1 = 1e-12;
    }
    return sqrt(-2.0 * log(u1)) * cos(2.0 * PI * u2);
}

static double sqr(double x) { return x * x; }

static double clamp_double(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static double safe_exp(double x) {
    if (x > 700.0) return exp(700.0);
    if (x < -700.0) return exp(-700.0);
    return exp(x);
}

static int ceil_sqrt_int(int n) {
    int g = 1;
    while (g * g < n) {
        ++g;
    }
    return g;
}

static int layout_init(const Config *cfg, int qcount, Layout *layout) {
    int q;
    int aidx = 0;
    double cell_side;
    double side;
    int grid;

    memset(layout, 0, sizeof(*layout));
    layout->qcount = qcount;
    layout->grid = ceil_sqrt_int(qcount);
    grid = layout->grid;

    if (cfg->mode == MODE_FIXED_AREA) {
        side = cfg->device_side;
        cell_side = side / (double)grid;
    } else {
        cell_side = cfg->device_side;
        side = cell_side * (double)grid;
    }

    layout->side = side;
    layout->cell_side = cell_side;
    layout->internal_spacing = cfg->internal_ratio * cell_side;
    layout->anyon_count = 4 * qcount;
    layout->qubits = (Qubit *)calloc((size_t)qcount, sizeof(Qubit));
    layout->anyon_positions = (Vec2 *)calloc((size_t)layout->anyon_count, sizeof(Vec2));
    if (!layout->qubits || !layout->anyon_positions) {
        return 0;
    }

    for (q = 0; q < qcount; ++q) {
        int row = q / grid;
        int col = q % grid;
        double cx = ((double)col + 0.5) * cell_side;
        double cy = ((double)row + 0.5) * cell_side;
        double h = 0.5 * layout->internal_spacing;
        double edge_dist;
        Qubit *qb = &layout->qubits[q];

        qb->center.x = cx;
        qb->center.y = cy;
        qb->anyon[0].x = cx - h; qb->anyon[0].y = cy - h;
        qb->anyon[1].x = cx + h; qb->anyon[1].y = cy - h;
        qb->anyon[2].x = cx - h; qb->anyon[2].y = cy + h;
        qb->anyon[3].x = cx + h; qb->anyon[3].y = cy + h;

        qb->split_clean = cfg->split_prefactor * safe_exp(-layout->internal_spacing / cfg->xi_E);
        qb->braid_clean = cfg->braid_prefactor * safe_exp(-layout->internal_spacing / cfg->xi_U);

        edge_dist = fmin(fmin(cx, side - cx), fmin(cy, side - cy));
        qb->edge_exposure = safe_exp(-edge_dist / fmax(1.5 * cell_side, 1e-6));

        layout->anyon_positions[aidx++] = qb->anyon[0];
        layout->anyon_positions[aidx++] = qb->anyon[1];
        layout->anyon_positions[aidx++] = qb->anyon[2];
        layout->anyon_positions[aidx++] = qb->anyon[3];
    }

    for (q = 0; q < qcount; ++q) {
        int j;
        double raw = 0.0;
        const double decay = fmax(1.25 * cell_side, 1e-6);
        for (j = 0; j < qcount; ++j) {
            double dx;
            double dy;
            double dist;
            if (j == q) continue;
            dx = layout->qubits[q].center.x - layout->qubits[j].center.x;
            dy = layout->qubits[q].center.y - layout->qubits[j].center.y;
            dist = sqrt(dx * dx + dy * dy);
            raw += safe_exp(-dist / decay);
        }
        layout->qubits[q].crowding_raw = raw;
    }

    return 1;
}

static void layout_free(Layout *layout) {
    free(layout->qubits);
    free(layout->anyon_positions);
    memset(layout, 0, sizeof(*layout));
}

static double clean_gap(const Config *cfg) {
    double ll = safe_exp(-cfg->llmix_coeff * cfg->kappa);
    double wd = safe_exp(-cfg->width_coeff * cfg->width_ratio);
    return cfg->base_gap * ll * wd;
}

static void random_field_at_positions(const Config *cfg,
                                      const Layout *layout,
                                      double noise_sigma,
                                      Rng *rng,
                                      double *out_phi) {
    int m;
    int i;
    int M = cfg->field_modes;
    double norm = sqrt(2.0 / (double)M);
    double *kx = (double *)malloc((size_t)M * sizeof(double));
    double *ky = (double *)malloc((size_t)M * sizeof(double));
    double *amp = (double *)malloc((size_t)M * sizeof(double));
    double *phase = (double *)malloc((size_t)M * sizeof(double));
    if (!kx || !ky || !amp || !phase) {
        fprintf(stderr, "Allocation failure in random_field_at_positions\n");
        exit(1);
    }

    for (m = 0; m < M; ++m) {
        kx[m] = rng_normal(rng) / cfg->corr_length;
        ky[m] = rng_normal(rng) / cfg->corr_length;
        amp[m] = rng_normal(rng);
        phase[m] = 2.0 * PI * rng_uniform(rng);
    }

    for (i = 0; i < layout->anyon_count; ++i) {
        double x = layout->anyon_positions[i].x;
        double y = layout->anyon_positions[i].y;
        double phi = 0.0;
        for (m = 0; m < M; ++m) {
            phi += amp[m] * cos(kx[m] * x + ky[m] * y + phase[m]);
        }
        out_phi[i] = noise_sigma * norm * phi;
    }

    free(kx);
    free(ky);
    free(amp);
    free(phase);
}

static double local_fail_probability(const Config *cfg, double barrier, double local_noise) {
    double teff = cfg->temp_base + cfg->thermal_noise_coeff * local_noise;
    double exponent;
    double inner;
    if (teff < 1e-9) teff = 1e-9;
    exponent = -barrier / teff;
    if (exponent > 40.0) {
        return 1.0;
    }
    inner = cfg->attempt_rate * cfg->gate_time * safe_exp(exponent);
    if (inner > 40.0) {
        return 1.0;
    }
    return 1.0 - safe_exp(-inner);
}

static void evaluate_sample(const Config *cfg,
                            const Layout *layout,
                            double noise_sigma,
                            double gap_clean,
                            Rng *rng,
                            double *anyon_phi,
                            LocalMetrics *locals,
                            double *plateau_out,
                            double *global_fill_out,
                            double *device_fail_out) {
    int q;
    double global_mean_phi = 0.0;
    double low_freq_drift;
    double dnu;
    double plateau;
    double log_survive = 0.0;

    random_field_at_positions(cfg, layout, noise_sigma, rng, anyon_phi);

    for (q = 0; q < layout->anyon_count; ++q) {
        global_mean_phi += anyon_phi[q];
    }
    global_mean_phi /= (double)layout->anyon_count;

    low_freq_drift = 0.50 * noise_sigma * rng_normal(rng);
    dnu = cfg->fill_coupling * (global_mean_phi + low_freq_drift);
    plateau = safe_exp(-0.5 * sqr(dnu / cfg->plateau_width));
    plateau = clamp_double(plateau, 0.0, 1.0);

    for (q = 0; q < layout->qcount; ++q) {
        int a;
        double mean = 0.0;
        double rms = 0.0;
        double local_noise;
        double gap_q;
        double split_q;
        double braid_q;
        double barrier_q;
        double fail_q;
        int base = 4 * q;
        const Qubit *qb = &layout->qubits[q];

        for (a = 0; a < 4; ++a) {
            mean += anyon_phi[base + a];
        }
        mean /= 4.0;
        for (a = 0; a < 4; ++a) {
            double d = anyon_phi[base + a] - mean;
            rms += d * d;
        }
        rms = sqrt(rms / 4.0);
        local_noise = sqrt(mean * mean + rms * rms);

        gap_q = gap_clean * plateau
                - cfg->disorder_gap_coeff * local_noise
                - cfg->crowding_coeff * qb->crowding_raw;
        if (gap_q < 0.0) gap_q = 0.0;

        split_q = qb->split_clean + cfg->disorder_split_coeff * local_noise;
        braid_q = qb->braid_clean + cfg->edge_noise_coeff * local_noise * (1.0 + qb->edge_exposure);
        barrier_q = gap_q - split_q - braid_q;
        fail_q = local_fail_probability(cfg, barrier_q, local_noise);

        locals[q].local_noise = local_noise;
        locals[q].gap = gap_q;
        locals[q].split = split_q;
        locals[q].braid = braid_q;
        locals[q].barrier = barrier_q;
        locals[q].fail_prob = fail_q;

        if (fail_q >= 1.0) {
            log_survive = -INFINITY;
        } else if (isfinite(log_survive)) {
            log_survive += log1p(-fail_q);
        }
    }

    *plateau_out = plateau;
    *global_fill_out = dnu;
    if (!isfinite(log_survive)) {
        *device_fail_out = 1.0;
    } else {
        *device_fail_out = 1.0 - safe_exp(log_survive);
    }
}

static SweepStats sweep_case(const Config *cfg,
                             const Layout *layout,
                             double noise_sigma,
                             Rng *rng) {
    int s;
    int q;
    double gap0 = clean_gap(cfg);
    double *anyon_phi = (double *)calloc((size_t)layout->anyon_count, sizeof(double));
    LocalMetrics *locals = (LocalMetrics *)calloc((size_t)layout->qcount, sizeof(LocalMetrics));
    SweepStats stats;
    memset(&stats, 0, sizeof(stats));

    if (!anyon_phi || !locals) {
        fprintf(stderr, "Allocation failure in sweep_case\n");
        exit(1);
    }

    for (s = 0; s < cfg->samples; ++s) {
        double plateau;
        double global_fill;
        double device_fail;
        double mean_gap = 0.0;
        double mean_split = 0.0;
        double mean_braid = 0.0;
        double mean_noise = 0.0;
        double mean_barrier = 0.0;
        double mean_fail = 0.0;
        double min_gap = DBL_MAX;
        double min_barrier = DBL_MAX;

        evaluate_sample(cfg, layout, noise_sigma, gap0, rng, anyon_phi, locals,
                        &plateau, &global_fill, &device_fail);

        for (q = 0; q < layout->qcount; ++q) {
            mean_gap += locals[q].gap;
            mean_split += locals[q].split;
            mean_braid += locals[q].braid;
            mean_noise += locals[q].local_noise;
            mean_barrier += locals[q].barrier;
            mean_fail += locals[q].fail_prob;
            if (locals[q].gap < min_gap) min_gap = locals[q].gap;
            if (locals[q].barrier < min_barrier) min_barrier = locals[q].barrier;
        }

        mean_gap /= (double)layout->qcount;
        mean_split /= (double)layout->qcount;
        mean_braid /= (double)layout->qcount;
        mean_noise /= (double)layout->qcount;
        mean_barrier /= (double)layout->qcount;
        mean_fail /= (double)layout->qcount;

        stats.avg_plateau += plateau;
        stats.avg_global_fill_shift += global_fill;
        stats.avg_mean_gap += mean_gap;
        stats.avg_min_gap += min_gap;
        stats.avg_mean_split += mean_split;
        stats.avg_mean_braid += mean_braid;
        stats.avg_mean_local_noise += mean_noise;
        stats.avg_mean_barrier += mean_barrier;
        stats.avg_min_barrier += min_barrier;
        stats.avg_per_qubit_fail += mean_fail;
        stats.avg_device_fail += device_fail;
        stats.meltdown_fraction += (min_barrier < 0.0) ? 1.0 : 0.0;
    }

    stats.avg_plateau /= (double)cfg->samples;
    stats.avg_global_fill_shift /= (double)cfg->samples;
    stats.avg_mean_gap /= (double)cfg->samples;
    stats.avg_min_gap /= (double)cfg->samples;
    stats.avg_mean_split /= (double)cfg->samples;
    stats.avg_mean_braid /= (double)cfg->samples;
    stats.avg_mean_local_noise /= (double)cfg->samples;
    stats.avg_mean_barrier /= (double)cfg->samples;
    stats.avg_min_barrier /= (double)cfg->samples;
    stats.avg_per_qubit_fail /= (double)cfg->samples;
    stats.avg_device_fail /= (double)cfg->samples;
    stats.meltdown_fraction /= (double)cfg->samples;

    free(anyon_phi);
    free(locals);
    return stats;
}

static void dump_landscape(const Config *cfg, int qcount, double noise_sigma, uint64_t seed) {
    int s;
    int q;
    Layout layout;
    Rng rng;
    FILE *fp;
    double gap0 = clean_gap(cfg);
    double *anyon_phi;
    LocalMetrics *locals;
    double *sum_noise;
    double *sum_gap;
    double *sum_split;
    double *sum_braid;
    double *sum_barrier;
    double *sum_fail;

    if (!layout_init(cfg, qcount, &layout)) {
        fprintf(stderr, "Failed to initialize layout for landscape dump\n");
        exit(1);
    }

    rng_seed(&rng, seed ^ 0xa5a5a5a5ULL ^ (uint64_t)qcount);
    anyon_phi = (double *)calloc((size_t)layout.anyon_count, sizeof(double));
    locals = (LocalMetrics *)calloc((size_t)layout.qcount, sizeof(LocalMetrics));
    sum_noise = (double *)calloc((size_t)layout.qcount, sizeof(double));
    sum_gap = (double *)calloc((size_t)layout.qcount, sizeof(double));
    sum_split = (double *)calloc((size_t)layout.qcount, sizeof(double));
    sum_braid = (double *)calloc((size_t)layout.qcount, sizeof(double));
    sum_barrier = (double *)calloc((size_t)layout.qcount, sizeof(double));
    sum_fail = (double *)calloc((size_t)layout.qcount, sizeof(double));
    if (!anyon_phi || !locals || !sum_noise || !sum_gap || !sum_split ||
        !sum_braid || !sum_barrier || !sum_fail) {
        fprintf(stderr, "Allocation failure in dump_landscape\n");
        exit(1);
    }

    for (s = 0; s < cfg->samples; ++s) {
        double plateau;
        double global_fill;
        double device_fail;
        evaluate_sample(cfg, &layout, noise_sigma, gap0, &rng, anyon_phi, locals,
                        &plateau, &global_fill, &device_fail);
        for (q = 0; q < layout.qcount; ++q) {
            sum_noise[q] += locals[q].local_noise;
            sum_gap[q] += locals[q].gap;
            sum_split[q] += locals[q].split;
            sum_braid[q] += locals[q].braid;
            sum_barrier[q] += locals[q].barrier;
            sum_fail[q] += locals[q].fail_prob;
        }
    }

    fp = fopen(cfg->landscape_output, "w");
    if (!fp) {
        fprintf(stderr, "Could not open %s for writing\n", cfg->landscape_output);
        exit(1);
    }
    fprintf(fp,
            "qubit,row,col,x_lB,y_lB,cell_side_lB,internal_spacing_lB,crowding_raw,edge_exposure,split_clean,braid_clean,avg_local_noise,avg_gap,avg_split,avg_braid,avg_barrier,avg_fail_prob\n");
    for (q = 0; q < layout.qcount; ++q) {
        int row = q / layout.grid;
        int col = q % layout.grid;
        const Qubit *qb = &layout.qubits[q];
        fprintf(fp,
                "%d,%d,%d,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f\n",
                q,
                row,
                col,
                qb->center.x,
                qb->center.y,
                layout.cell_side,
                layout.internal_spacing,
                qb->crowding_raw,
                qb->edge_exposure,
                qb->split_clean,
                qb->braid_clean,
                sum_noise[q] / (double)cfg->samples,
                sum_gap[q] / (double)cfg->samples,
                sum_split[q] / (double)cfg->samples,
                sum_braid[q] / (double)cfg->samples,
                sum_barrier[q] / (double)cfg->samples,
                sum_fail[q] / (double)cfg->samples);
    }
    fclose(fp);

    free(anyon_phi);
    free(locals);
    free(sum_noise);
    free(sum_gap);
    free(sum_split);
    free(sum_braid);
    free(sum_barrier);
    free(sum_fail);
    layout_free(&layout);
}

static void write_phase_header(FILE *fp) {
    fprintf(fp,
            "num_qubits,noise_sigma,mode,device_side_lB,cell_side_lB,internal_spacing_lB,clean_gap,avg_plateau,avg_global_fill_shift,avg_mean_gap,avg_min_gap,avg_mean_split,avg_mean_braid,avg_mean_local_noise,avg_mean_barrier,avg_min_barrier,avg_per_qubit_fail,avg_device_fail,meltdown_fraction\n");
}

static int collect_qubit_counts(const Config *cfg, int *counts, int max_counts) {
    int n = 0;
    int q = cfg->qmin;
    while (q <= cfg->qmax && n < max_counts) {
        counts[n++] = q;
        if (cfg->qmult == 1) {
            ++q;
        } else {
            if (q > cfg->qmax / cfg->qmult) {
                if (q == cfg->qmax) {
                    break;
                }
                q = cfg->qmax;
            } else {
                q *= cfg->qmult;
            }
        }
    }
    return n;
}

int main(int argc, char **argv) {
    Config cfg;
    Rng rng;
    FILE *phase_fp;
    int parse_status;
    int idx;
    int qidx;
    int qcounts[256];
    int qn;

    config_defaults(&cfg);
    parse_status = parse_args(argc, argv, &cfg);
    if (parse_status == 0) {
        return 0;
    }
    if (parse_status < 0) {
        fprintf(stderr, "Invalid arguments. Use --help for usage.\n");
        return 1;
    }

    phase_fp = fopen(cfg.phase_output, "w");
    if (!phase_fp) {
        fprintf(stderr, "Could not open %s for writing\n", cfg.phase_output);
        return 1;
    }
    write_phase_header(phase_fp);

    rng_seed(&rng, cfg.seed);

    printf("Running sweep: q=[%d,%d], noise=[%.3f, %.3f], samples=%d, mode=%s\n",
           cfg.qmin, cfg.qmax, cfg.noise_min, cfg.noise_max, cfg.samples,
           cfg.mode == MODE_FIXED_AREA ? "fixed-area" : "scaled-area");
    printf("Outputs: %s and %s\n", cfg.phase_output, cfg.landscape_output);
    printf("\n%-8s %-10s %-12s %-12s %-12s %-12s %-12s\n",
           "Qubits", "Noise", "MeanGap", "MeanSplit", "Barrier", "DevFail", "MeltFrac");

    qn = collect_qubit_counts(&cfg, qcounts, 256);
    for (qidx = 0; qidx < qn; ++qidx) {
        int q = qcounts[qidx];
        Layout layout;
        if (!layout_init(&cfg, q, &layout)) {
            fprintf(stderr, "Failed to initialize layout for q=%d\n", q);
            fclose(phase_fp);
            return 1;
        }

        for (idx = 0; idx < cfg.noise_steps; ++idx) {
            double t = (cfg.noise_steps == 1) ? 0.0 : (double)idx / (double)(cfg.noise_steps - 1);
            double noise = cfg.noise_min + t * (cfg.noise_max - cfg.noise_min);
            SweepStats stats = sweep_case(&cfg, &layout, noise, &rng);
            fprintf(phase_fp,
                    "%d,%.8f,%s,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f\n",
                    q,
                    noise,
                    cfg.mode == MODE_FIXED_AREA ? "fixed-area" : "scaled-area",
                    layout.side,
                    layout.cell_side,
                    layout.internal_spacing,
                    clean_gap(&cfg),
                    stats.avg_plateau,
                    stats.avg_global_fill_shift,
                    stats.avg_mean_gap,
                    stats.avg_min_gap,
                    stats.avg_mean_split,
                    stats.avg_mean_braid,
                    stats.avg_mean_local_noise,
                    stats.avg_mean_barrier,
                    stats.avg_min_barrier,
                    stats.avg_per_qubit_fail,
                    stats.avg_device_fail,
                    stats.meltdown_fraction);
            printf("%-8d %-10.3f %-12.4f %-12.4f %-12.4f %-12.4f %-12.4f\n",
                   q,
                   noise,
                   stats.avg_mean_gap,
                   stats.avg_mean_split,
                   stats.avg_mean_barrier,
                   stats.avg_device_fail,
                   stats.meltdown_fraction);
        }

        layout_free(&layout);
    }

    fclose(phase_fp);
    dump_landscape(&cfg, cfg.landscape_qubits, cfg.landscape_noise, cfg.seed + 0x1234567ULL);
    return 0;
}
