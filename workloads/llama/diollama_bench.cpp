// DioLlama measurement harness for llama.cpp. It uses only the public
// llama.h / ggml API, so llama.cpp itself stays unmodified: -t threads (one per core, default 1),
// greedy decoding, one ROI stats block per step (step 0 = prompt prefill
// plus the first sampled token, then one step per generated token) and,
// with --ops, one record per evaluated ggml graph node (cb_eval).
//
//   diollama-bench -m model.gguf [-n n_predict] [-p prompt] [--ngl N] [-t threads]
//                    [-f FILE --n-prompt L [--offset K]]
//                    [--ops] [--records FILE] [--no-roi]
//
// With -f the prompt is tokens K .. K+L of FILE, tokenized with the model's
// tokenizer, the first of them replaced by BOS when the model adds one: one
// chunk as llama-perplexity -c L reads it (K = chunk * L).
//
// Records go to FILE (default diollama_records.tsv) after the ROI ends, one
// tab-separated line each: kind step node cycle instret op backend shape name
//   M  meta (name = key=value)    S/E  step start/end
//   N  node finished (cb_eval)    T    sampled token (node = id, name = piece)
// profiler/llama_breakdown.py turns them into the per-op breakdown.

#include "ggml-backend.h"
#include "llama.h"
#include "diollama_roi.h"

// DIO_INSTRUMENTATION=1: the DioLlama SDK (docs/diollama-sdk.md) replaces diollama_roi_begin/end and the
// per-step diollama_roi_mark with dio_roi_begin/end and dio_step/dio_mark/dio_metric events. Without it
// this file is the legacy harness.
#if defined(DIO_INSTRUMENTATION) && DIO_INSTRUMENTATION
#include "diollama.h"
#define DIOLLAMA_BENCH_DIO 1
#else
#define DIOLLAMA_BENCH_DIO 0
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Record {
    char        kind;
    int         step;
    int         node;
    uint64_t    cycle;
    uint64_t    instret;
    const char *op;
    const char *backend;
    char        shape[48];
    char        name[GGML_MAX_NAME];
};

struct Recorder {
    std::vector<Record> records;
    int                 step = 0;
    int                 node = 0;
    bool                roi  = true;
    // DIOLLAMA_ROI_LAYER=L: the ROI (and the runner's switch to the timed CPU) begins after the first node
    // of layer L in step 0 instead of before the first decode; -1 keeps the usual ROI.
    int                 roi_layer = -1;
    bool                roi_begun = false;
    // Segments (docs/llama-measurement.md, workloads/llama/segments.py). An event is the first node of
    // a layer in a step, numbered step * 256 + layer. --checkpoints a,b,... asks for a checkpoint at
    // each of those events, and the run ends after the last one. A segment run reads
    // system.init_param = 1 << 32 | (start + 1) << 16 | (end + 1): its ROI begins at event start (start -1:
    // where it usually does) and it exits at event end (end -1: at the program's end), its records
    // in <records>.seg<start>.
    std::vector<int>    checkpoints;
    int                 layer_seen = -1;
    std::string         path;
    int                 n_prompt = 0;
    bool                ops = false;

    Record &add(char kind, int node_id) {
        records.push_back(Record{kind, step, node_id, diollama_cycle(), diollama_instret(), "-", "-", "-", "-"});
        return records.back();
    }
};

Recorder g_rec;

void put_field(FILE *f, const char *s);

bool write_records(const std::string &path) {
    FILE *f = fopen(path.c_str(), "w");
    if (f == nullptr) {
        fprintf(stderr, "error: cannot write %s\n", path.c_str());
        return false;
    }
    fprintf(f, "M\t-1\t-1\t0\t0\t-\t-\t-\tn_prompt=%d\n", g_rec.n_prompt);
    fprintf(f, "M\t-1\t-1\t0\t0\t-\t-\t-\tops=%d\n", g_rec.ops ? 1 : 0);
    for (const Record &r : g_rec.records) {
        fprintf(f, "%c\t%d\t%d\t%llu\t%llu\t%s\t%s\t%s\t", r.kind, r.step, r.node, (unsigned long long) r.cycle,
                (unsigned long long) r.instret, r.op, r.backend, r.shape);
        put_field(f, r.name);
        fputc('\n', f);
    }
    fclose(f);
    return true;
}

struct Segment {
    bool on;
    int  start, end;
};

Segment segment() {
    const uint64_t p = diollama_init_param();
    return {p != 0, int((p >> 16) & 0xffff) - 1, int(p & 0xffff) - 1};
}

void begin_roi() {
    if (g_rec.roi && !g_rec.roi_begun) {
#if DIOLLAMA_BENCH_DIO
        dio_roi_begin();
#else
        diollama_roi_begin();
#endif
        g_rec.roi_begun = true;
    }
}

// After the first node of each layer of each step.
void on_layer(int step, int layer) {
    const int event = step * 256 + layer;
    const auto [on, start, end] = segment();
    if (!on) {
        for (int at : g_rec.checkpoints) {
            if (at == event) {
                diollama_checkpoint();
                // A run restored from here has its segment in init_param and goes on.
                if (event == g_rec.checkpoints.back() && !segment().on) {
                    diollama_exit();
                }
            }
        }
        if (step == 0 && layer == g_rec.roi_layer) {
            begin_roi();
        }
        return;
    }
    if (event == start) {
        begin_roi();
    }
    if (event == end) {
        write_records(g_rec.path + ".seg" + std::to_string(start));
        diollama_exit();
    }
}

bool on_node(struct ggml_tensor *t, bool ask, void *) {
    if (ask) {
        return true;
    }
    Record &r = g_rec.add('N', g_rec.node++);
    r.op      = ggml_op_desc(t);
    r.backend = t->buffer ? ggml_backend_buffer_name(t->buffer) : "-";
    snprintf(r.shape, sizeof(r.shape), "%lldx%lldx%lldx%lld", (long long) t->ne[0], (long long) t->ne[1],
             (long long) t->ne[2], (long long) t->ne[3]);
    snprintf(r.name, sizeof(r.name), "%s", t->name[0] ? t->name : "-");
    const char *dash = strrchr(t->name, '-');
    if (dash != nullptr && dash[1] >= '0' && dash[1] <= '9') {
        const int layer = atoi(dash + 1);
        if (layer > g_rec.layer_seen) {
            g_rec.layer_seen = layer;
            on_layer(g_rec.step, layer);
        }
    }
    return true;
}

void put_field(FILE *f, const char *s) {
    for (; *s; ++s) {
        switch (*s) {
            case '\t': fputs("\\t", f); break;
            case '\n': fputs("\\n", f); break;
            case '\\': fputs("\\\\", f); break;
            default: fputc(*s, f);
        }
    }
}

void usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s -m model.gguf [-n n_predict] [-p prompt | -f FILE --n-prompt L [--offset K]] [--ngl N] [-t threads]\n"
            "       [--ops] [--records FILE] [--no-roi] [--request FILE] [--checkpoints E,E,...]\n",
            argv0);
}

bool tokenize(const llama_vocab *vocab, const std::string &text, std::vector<llama_token> &out) {
    const int n = -llama_tokenize(vocab, text.c_str(), text.size(), nullptr, 0, true, true);
    out.resize(n);
    return llama_tokenize(vocab, text.c_str(), text.size(), out.data(), out.size(), true, true) >= 0;
}

// Tokens offset .. offset+n of the file. Only a prefix is tokenized (the whole
// file would cost minutes on the simulated core), grown until it holds the
// slice and a margin, so the tokens near the cut are the ones a whole read gives.
bool read_slice(const llama_vocab *vocab, const std::string &path, int offset, int n,
                std::vector<llama_token> &out) {
    FILE *f = fopen(path.c_str(), "rb");
    if (f == nullptr) {
        fprintf(stderr, "error: cannot read %s\n", path.c_str());
        return false;
    }
    std::string text;
    char        buf[1 << 16];
    for (size_t got; (got = fread(buf, 1, sizeof(buf), f)) > 0;) {
        text.append(buf, got);
    }
    fclose(f);
    const size_t wanted = (size_t) offset + n + 64;
    std::vector<llama_token> tokens;
    for (size_t bytes = wanted * 8;; bytes *= 2) {
        const bool whole = bytes >= text.size();
        if (!tokenize(vocab, whole ? text : text.substr(0, bytes), tokens)) {
            fprintf(stderr, "error: failed to tokenize %s\n", path.c_str());
            return false;
        }
        if (tokens.size() >= wanted || whole) {
            break;
        }
    }
    if (tokens.size() < (size_t) offset + n) {
        fprintf(stderr, "error: %s has %zu tokens, fewer than %d + %d\n", path.c_str(), tokens.size(), offset, n);
        return false;
    }
    out.assign(tokens.begin() + offset, tokens.begin() + offset + n);
    if (llama_vocab_get_add_bos(vocab)) {
        out[0] = llama_vocab_bos(vocab);
    }
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    std::string model_path;
    std::string prompt       = "Once upon a time";
    std::string records_path = "diollama_records.tsv";
    std::string prompt_file;
    int         n_file       = 0;
    int         offset       = 0;
    int         n_predict    = 16;
    int         ngl          = 99;
    int         threads      = 1;
    bool        ops          = false;
    std::string request_path;

    // The command line, then (with --request) the request file: arguments ended by NUL bytes.
    auto parse = [&](const std::vector<std::string> &args) {
        for (size_t i = 0; i < args.size(); ++i) {
            const std::string &a        = args[i];
            const bool         has_next = i + 1 < args.size();
            if (a == "-m" && has_next) {
                model_path = args[++i];
            } else if (a == "--request" && has_next) {
                request_path = args[++i];
            } else if (a == "--checkpoints" && has_next) {
                g_rec.checkpoints.clear();
                const std::string list = args[++i];
                for (size_t at = 0; at < list.size(); at = list.find(',', at) + 1) {
                    g_rec.checkpoints.push_back(std::atoi(list.c_str() + at));
                    if (list.find(',', at) == std::string::npos) {
                        break;
                    }
                }
            } else if (a == "-n" && has_next) {
                n_predict = std::atoi(args[++i].c_str());
            } else if (a == "-p" && has_next) {
                prompt = args[++i];
            } else if (a == "-f" && has_next) {
                prompt_file = args[++i];
            } else if (a == "--n-prompt" && has_next) {
                n_file = std::atoi(args[++i].c_str());
            } else if (a == "--offset" && has_next) {
                offset = std::atoi(args[++i].c_str());
            } else if (a == "-t" && has_next) {
                threads = std::atoi(args[++i].c_str());
            } else if (a == "--ngl" && has_next) {
                ngl = std::atoi(args[++i].c_str());
            } else if (a == "--records" && has_next) {
                records_path = args[++i];
            } else if (a == "--ops") {
                ops = true;
            } else if (a == "--no-roi") {
                g_rec.roi = false;
            } else {
                return false;
            }
        }
        return true;
    };
    const auto valid = [&] {
        return !model_path.empty() && n_predict >= 1 && n_predict <= 255 && threads >= 1 &&
               (prompt_file.empty() || (n_file >= 1 && offset >= 0));
    };
    if (!parse(std::vector<std::string>(argv + 1, argv + argc)) || !valid()) {
        usage(argv[0]);
        return 2;
    }

    ggml_backend_load_all();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers       = ngl;
    // read() the weights into their buffers: gem5 SE copies a read on the host, while a copy out
    // of an mmap is simulated memcpy, instruction by instruction, before the measured steps.
    model_params.use_mmap           = false;
    llama_model *model              = llama_model_load_from_file(model_path.c_str(), model_params);
    if (model == nullptr) {
        fprintf(stderr, "error: unable to load model %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab *vocab = llama_model_get_vocab(model);

    // A loaded model is the same for every run of this program, model and system: the runner
    // checkpoints it here, and each run restored from it reads what it is asked to do now.
    if (!request_path.empty()) {
        diollama_checkpoint();
        FILE *f = fopen(request_path.c_str(), "r");
        if (f == nullptr) {
            fprintf(stderr, "error: cannot read %s\n", request_path.c_str());
            return 1;
        }
        std::string text;
        char        buf[1 << 16];
        for (size_t got; (got = fread(buf, 1, sizeof(buf), f)) > 0;) {
            text.append(buf, got);
        }
        fclose(f);
        std::vector<std::string> args;
        for (size_t at = 0, end; (end = text.find('\0', at)) != std::string::npos; at = end + 1) {
            args.push_back(text.substr(at, end - at));
        }
        if (!parse(args) || !valid()) {
            fprintf(stderr, "error: bad request in %s\n", request_path.c_str());
            return 2;
        }
    }

    std::vector<llama_token> prompt_tokens;
    if (!prompt_file.empty()) {
        if (!read_slice(vocab, prompt_file, offset, n_file, prompt_tokens)) {
            return 1;
        }
        prompt = "[" + prompt_file + " tokens " + std::to_string(offset) + ".." + std::to_string(offset + n_file) + "]";
    } else if (!tokenize(vocab, prompt, prompt_tokens)) {
        fprintf(stderr, "error: failed to tokenize the prompt\n");
        return 1;
    }
    const int n_prompt = (int) prompt_tokens.size();

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx                = n_prompt + n_predict;
    ctx_params.n_batch              = n_prompt;
    ctx_params.n_threads            = threads;
    ctx_params.n_threads_batch      = threads;
    ctx_params.no_perf              = false;
    if (ops) {
        ctx_params.cb_eval           = on_node;
        ctx_params.cb_eval_user_data = nullptr;
    }
    llama_context *ctx = llama_init_from_model(model, ctx_params);
    if (ctx == nullptr) {
        fprintf(stderr, "error: failed to create the llama_context\n");
        return 1;
    }

    llama_sampler *smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    g_rec.records.reserve(ops ? 4096 * (size_t) (n_predict + 1) : 64 + 3 * (size_t) n_predict);
    std::string text;
    llama_batch batch = llama_batch_get_one(prompt_tokens.data(), prompt_tokens.size());

    if (const char *layer = getenv("DIOLLAMA_ROI_LAYER")) {
        g_rec.roi_layer = atoi(layer);
    }
    g_rec.path     = records_path;
    g_rec.n_prompt = n_prompt;
    g_rec.ops      = ops;
#if DIOLLAMA_BENCH_DIO
    dio_version(DIO_SDK_VERSION);
#endif
    // A checkpointing run leaves the ROI to the runs restored from its checkpoints.
    if (g_rec.roi_layer < 0 && (g_rec.checkpoints.empty() || segment().on)) {
        begin_roi();
    }
    for (int step = 0; step < n_predict; ++step) {
        g_rec.step       = step;
        g_rec.node       = 0;
        g_rec.layer_seen = -1;
        g_rec.add('S', -1);
#if DIOLLAMA_BENCH_DIO
        dio_step((uint32_t) step);
#endif
        if (llama_decode(ctx, batch)) {
            fprintf(stderr, "error: llama_decode failed at step %d\n", step);
            return 1;
        }
        llama_token id = llama_sampler_sample(smpl, ctx, -1);
#if DIOLLAMA_BENCH_DIO
        dio_mark("llama.token");
        dio_metric("llama.token_id", (int64_t) id);
#endif
        char        piece[128];
        const int   n = llama_vocab_is_eog(vocab, id) ? 0 : llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true);
        g_rec.add('E', -1);
#if !DIOLLAMA_BENCH_DIO
        if (g_rec.roi) {
            diollama_roi_mark();
        }
#endif
        Record &t = g_rec.add('T', id);
        snprintf(t.name, sizeof(t.name), "%.*s", n < 0 ? 0 : n, piece);
        if (n <= 0) {
            break;
        }
        text.append(piece, n);
        batch = llama_batch_get_one(&id, 1);
    }
    if (g_rec.roi) {
#if DIOLLAMA_BENCH_DIO
        dio_roi_end();
#else
        diollama_roi_end();
#endif
    }

    printf("%s%s\n", prompt.c_str(), text.c_str());
    llama_perf_context_print(ctx);

    const Segment seg = segment();
    if (!write_records(seg.on ? records_path + ".seg" + std::to_string(seg.start) : records_path)) {
        return 1;
    }

    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
