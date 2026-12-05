#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum {
    SP_TEL_NODE_CAP = 128,
    SP_TEL_PATH_CAP = 1024,
    SP_TEL_LINE_CAP = 512
};

typedef struct {
    unsigned long long total;
    unsigned long long idle;
    bool valid;
} sp_cpu_sample_t;

typedef struct {
    double total_mib;
    double avail_mib;
    double used_mib;
    double used_pct;
    double swap_total_mib;
    double swap_used_mib;
} sp_mem_sample_t;

typedef struct {
    double max_c;
    double avg_c;
    int count;
} sp_thermal_sample_t;

static volatile sig_atomic_t g_stop = 0;

static void handle_signal(int signo) { (void)signo; g_stop = 1; }

static sp_cpu_sample_t read_cpu_sample(void) {
    sp_cpu_sample_t out;
    FILE *fp = fopen("/proc/stat", "r");
    char line[SP_TEL_LINE_CAP];
    unsigned long long vals[10];
    int n;

    memset(&out, 0, sizeof(out));
    memset(vals, 0, sizeof(vals));
    if (!fp) return out;
    if (fgets(line, (int)sizeof(line), fp) != NULL && strncmp(line, "cpu ", sizeof("cpu ") - 1) == 0) {
        n = sscanf(line + sizeof("cpu ") - 1, "%llu %llu %llu %llu %llu %llu %llu %llu %llu %llu",
            &vals[0], &vals[1], &vals[2], &vals[3], &vals[4],
            &vals[5], &vals[6], &vals[7], &vals[8], &vals[9]);
        if (n >= 4) {
            unsigned long long tot = 0;
            for (int i = 0; i < n; i++) tot += vals[i];
            out.total = tot;
            out.idle = vals[3] + (n > 4 ? vals[4] : 0ULL);
            out.valid = true;
        }
    }
    fclose(fp);
    return out;
}

static double compute_cpu_pct(const sp_cpu_sample_t *prev, const sp_cpu_sample_t *cur) {
    if (!prev->valid || !cur->valid || cur->total <= prev->total) return 0.0;
    unsigned long long dt = cur->total - prev->total;
    unsigned long long di = cur->idle >= prev->idle ? (cur->idle - prev->idle) : 0ULL;
    return di > dt ? 0.0 : 100.0 * (double)(dt - di) / (double)dt;
}

static void read_loadavg(double *l1, double *l5, double *l15) {
    FILE *fp = fopen("/proc/loadavg", "r");
    *l1 = 0.0;
    *l5 = 0.0;
    *l15 = 0.0;
    if (!fp) {
        return;
    }
    if (fscanf(fp, "%lf %lf %lf", l1, l5, l15) != 3) {
        *l1 = 0.0;
        *l5 = 0.0;
        *l15 = 0.0;
    }
    fclose(fp);
}

static sp_mem_sample_t read_meminfo(void) {
    sp_mem_sample_t m;
    FILE *fp = fopen("/proc/meminfo", "r");
    char line[SP_TEL_LINE_CAP];
    double swap_free_mib = 0.0;

    memset(&m, 0, sizeof(m));
    if (!fp) {
        return m;
    }
    while (fgets(line, (int)sizeof(line), fp) != NULL) {
        char key[64];
        double kib = 0.0;
        if (sscanf(line, "%63[^:]: %lf", key, &kib) == 2) {
            if (strcmp(key, "MemTotal") == 0) {
                m.total_mib = kib / 1024.0;
            } else if (strcmp(key, "MemAvailable") == 0) {
                m.avail_mib = kib / 1024.0;
            } else if (strcmp(key, "SwapTotal") == 0) {
                m.swap_total_mib = kib / 1024.0;
            } else if (strcmp(key, "SwapFree") == 0) {
                swap_free_mib = kib / 1024.0;
            }
        }
    }
    fclose(fp);
    m.used_mib = m.total_mib > m.avail_mib ? (m.total_mib - m.avail_mib) : 0.0;
    m.used_pct = m.total_mib > 0.0 ? (100.0 * m.used_mib / m.total_mib) : 0.0;
    m.swap_used_mib = m.swap_total_mib > swap_free_mib ? (m.swap_total_mib - swap_free_mib) : 0.0;
    return m;
}

static sp_thermal_sample_t read_thermal(void) {
    sp_thermal_sample_t t;
    DIR *dir = opendir("/sys/class/thermal");
    struct dirent *ent;
    double sum = 0.0;

    memset(&t, 0, sizeof(t));
    if (!dir) {
        return t;
    }
    while ((ent = readdir(dir)) != NULL) {
        char path[SP_TEL_PATH_CAP];
        FILE *fp;
        double raw = 0.0;
        if (strncmp(ent->d_name, "thermal_zone", sizeof("thermal_zone") - 1) != 0) {
            continue;
        }
        if (snprintf(path, sizeof(path), "/sys/class/thermal/%s/temp", ent->d_name) >= (int)sizeof(path)) {
            continue;
        }
        fp = fopen(path, "r");
        if (!fp) {
            continue;
        }
        if (fscanf(fp, "%lf", &raw) == 1) {
            if (raw > 1000.0) {
                raw /= 1000.0;
            }
            if (t.count == 0 || raw > t.max_c) {
                t.max_c = raw;
            }
            sum += raw;
            t.count++;
        }
        fclose(fp);
    }
    closedir(dir);
    if (t.count > 0) {
        t.avg_c = sum / (double)t.count;
    }
    return t;
}

static void format_utc_now(char *buf, size_t cap) {
    time_t now = time(NULL);
    struct tm g;
    memset(&g, 0, sizeof(g));
    (void)gmtime_r(&now, &g);
    (void)strftime(buf, cap, "%Y-%m-%dT%H:%M:%SZ", &g);
}

static int ensure_dir(const char *dir) {
    struct stat st;
    if (stat(dir, &st) == 0 && S_ISDIR(st.st_mode)) {
        return 0;
    }
    if (mkdir(dir, 0755) == 0 || errno == EEXIST) {
        return 0;
    }
    return -1;
}

static bool is_valid_node_name(const char *name) {
    if (!name || !name[0] || !strcmp(name, ".") || !strcmp(name, "..") || strstr(name, "..")) return false;
    for (const unsigned char *p = (const unsigned char *)name; *p; ++p)
        if (!isalnum(*p) && *p != '.' && *p != '_' && *p != '-') return false;
    return true;
}

static void json_escape_node(const char *src, char *dst, size_t cap) {
    size_t w = 0;
    for (size_t i = 0; src[i]; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') {
            if (w + 2 >= cap) break;
            dst[w++] = '\\'; dst[w++] = (char)c;
        } else if (c < 0x20u) {
            if (w + 6 >= cap) break;
            w += (size_t)snprintf(dst + w, cap - w, "\\u%04x", (unsigned)c);
        } else {
            if (w + 1 >= cap) break;
            dst[w++] = (char)c;
        }
    }
    dst[w] = '\0';
}

static void print_usage(FILE *fp) {
    fprintf(fp, "usage: sparkpipe_telemetryd [--node <name>] [--interval <sec>] [--duration <sec>] [--out-dir <dir|->] [--once]\n");
}

static bool parse_sec_arg(const char *s, bool allow_zero, double max_v, double *out) {
    char *end = NULL;
    double v;
    if (!s || s[0] == '\0') return false;
    errno = 0;
    v = strtod(s, &end);
    if (end == s || *end != '\0' || errno == ERANGE || !isfinite(v) || (allow_zero ? (v < 0.0) : (v <= 0.0)) || v > max_v) return false;
    *out = v;
    return true;
}

int main(int argc, char **argv) {
    char node[SP_TEL_NODE_CAP];
    char out_dir[SP_TEL_PATH_CAP];
    char out_path[SP_TEL_PATH_CAP + SP_TEL_NODE_CAP + 16];
    double interval_sec = 5.0;
    double duration_sec = 0.0;
    bool once = false;
    FILE *out_fp = stdout;
    struct sigaction sa;
    sp_cpu_sample_t prev_cpu;
    time_t start_time;

    if (gethostname(node, sizeof(node) - 1) != 0) snprintf(node, sizeof(node), "unknown");
    node[sizeof(node) - 1] = '\0';
    snprintf(out_dir, sizeof(out_dir), "-");

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--node") == 0 && i + 1 < argc) {
            snprintf(node, sizeof(node), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--interval") == 0 && i + 1 < argc) {
            if (!parse_sec_arg(argv[++i], false, 86400.0, &interval_sec)) {
                fprintf(stderr, "sparkpipe_telemetryd: invalid --interval '%s'\n", argv[i]);
                print_usage(stderr);
                return 2;
            }
        } else if (strcmp(argv[i], "--duration") == 0 && i + 1 < argc) {
            if (!parse_sec_arg(argv[++i], true, 315360000.0, &duration_sec)) {
                fprintf(stderr, "sparkpipe_telemetryd: invalid --duration '%s'\n", argv[i]);
                print_usage(stderr);
                return 2;
            }
        } else if (strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) {
            snprintf(out_dir, sizeof(out_dir), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--once") == 0) {
            once = true;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(stdout);
            return 0;
        } else {
            fprintf(stderr, "sparkpipe_telemetryd: unknown option %s\n", argv[i]);
            print_usage(stderr);
            return 2;
        }
    }

    if (!is_valid_node_name(node)) {
        fprintf(stderr, "sparkpipe_telemetryd: invalid --node name '%s'\n", node);
        return 2;
    }

    if (strcmp(out_dir, "-") != 0) {
        if (ensure_dir(out_dir) != 0) {
            fprintf(stderr, "sparkpipe_telemetryd: cannot create %s: %s\n", out_dir, strerror(errno));
            return 1;
        }
        if (snprintf(out_path, sizeof(out_path), "%s/%s.jsonl", out_dir, node) >= (int)sizeof(out_path)) {
            fprintf(stderr, "sparkpipe_telemetryd: output path too long\n");
            return 1;
        }
        out_fp = fopen(out_path, "a");
        if (!out_fp) {
            fprintf(stderr, "sparkpipe_telemetryd: cannot open %s: %s\n", out_path, strerror(errno));
            return 1;
        }
    }

    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_signal;
    sigemptyset(&sa.sa_mask);
    (void)sigaction(SIGINT, &sa, NULL);
    (void)sigaction(SIGTERM, &sa, NULL);

    prev_cpu = read_cpu_sample();
    start_time = time(NULL);
    {
        char node_json[SP_TEL_NODE_CAP * 2];
        int write_failed = 0;
        json_escape_node(node, node_json, sizeof(node_json));
        while (!g_stop) {
            char ts[32];
            sp_cpu_sample_t cur_cpu = read_cpu_sample();
            double cpu_pct = compute_cpu_pct(&prev_cpu, &cur_cpu);
            double l1 = 0.0;
            double l5 = 0.0;
            double l15 = 0.0;
            sp_mem_sample_t mem = read_meminfo();
            sp_thermal_sample_t therm = read_thermal();
            struct timespec req;

            prev_cpu = cur_cpu;
            read_loadavg(&l1, &l5, &l15);
            format_utc_now(ts, sizeof(ts));

            if (fprintf(out_fp,
                "{\"ts\":\"%s\",\"node\":\"%s\",\"cpu_pct\":%.2f,\"load1\":%.2f,\"load5\":%.2f,\"load15\":%.2f,"
                "\"mem_total_mib\":%.2f,\"mem_available_mib\":%.2f,\"mem_used_mib\":%.2f,\"mem_used_pct\":%.2f,"
                "\"swap_total_mib\":%.2f,\"swap_used_mib\":%.2f,\"temp_max_c\":%.2f,\"temp_avg_c\":%.2f,\"temp_count\":%d}\n",
                ts, node_json, cpu_pct, l1, l5, l15,
                mem.total_mib, mem.avail_mib, mem.used_mib, mem.used_pct,
                mem.swap_total_mib, mem.swap_used_mib, therm.max_c, therm.avg_c, therm.count) < 0 ||
                fflush(out_fp) != 0) {
                fprintf(stderr, "sparkpipe_telemetryd: write failed: %s\n", strerror(errno));
                write_failed = 1;
                break;
            }

            if (once) {
                break;
            }
            if (duration_sec > 0.0 && difftime(time(NULL), start_time) >= duration_sec) {
                break;
            }
            req.tv_sec = (time_t)interval_sec;
            req.tv_nsec = (long)((interval_sec - (double)req.tv_sec) * 1e9);
            if (req.tv_nsec < 0) {
                req.tv_nsec = 0;
            } else if (req.tv_nsec >= 1000000000L) {
                req.tv_sec += req.tv_nsec / 1000000000L;
                req.tv_nsec %= 1000000000L;
            }
            (void)nanosleep(&req, NULL);
        }

        if (out_fp != stdout) {
            if (fclose(out_fp) != 0) {
                write_failed = 1;
            }
        }
        return write_failed ? 1 : 0;
    }
}
