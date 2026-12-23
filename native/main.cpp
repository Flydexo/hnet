#include "arc/decode.h"
#include "benchmark.h"
#include "graph.h"
#include "training.h"
#include "weights.h"
#include <ATen/Context.h>
#include <ATen/Parallel.h>

namespace hn {
Progress initialize(Model &m, std::string path) {
    if (path.empty())
        return {};
    if (fs::path(path).extension() == ".safetensors") {
        load_safe(path, m);
        return {};
    }
    return restore(path, m);
}

void train(Model &m, const Config &cfg, Options &o, const Corpus &data, const Corpus &val,
           std::string out, std::string init) {
    std::string resume = o.get("resume");
    double graph = o.real("graph", "0", 0, 1);
    check(!graph || (m.bf16 && cfg.micro == cfg.batch),
          "graph requires CUDA BF16 with micro=batch");
    GraphStep step(graph ? std::max(cfg.batch, int(std::ceil(graph * context * cfg.batch))) : 0);
    int until = o.integer("until", cfg.steps, 1, cfg.steps);
    o.finish();
    check(init.empty() || resume.empty(), "Choose init or resume");
    check(data.rows > 0, "Set train=FILE");
    check(cfg.repeat || uint64_t(cfg.steps) <= (data.rows + cfg.batch - 1) / cfg.batch,
          "Not enough rows for repeat=0");
    std::string signature = data.id + "|" + val.id;
    for (auto key :
         {"batch",  "micro",        "lr",    "steps", "seed",     "shuffle_seed", "shuffle",
          "repeat", "warmup",       "decay", "beta1", "beta2",    "weight_decay", "clip",
          "ratio",  "ratio_weight", "graph", "bf16",  "prepared", "verify"})
        signature += "|" + std::string(key) + "=" + o.resolved.at(key);
    if (context != 512 || window != 256)
        signature += "|context=" + std::to_string(context) + "|window=" + std::to_string(window);
    Adam adam(m);
    Progress s;
    if (!resume.empty())
        s = restore(resume, m, &adam, signature);
    else
        initialize(m, init);
    check(s.step < until, "Already reached requested step");
    o.resolved["#train_id"] = data.id;
    o.resolved["#train_rows"] = std::to_string(data.rows);
    Run run(out, o, !resume.empty());
    std::signal(SIGINT, [](int) { interrupted = 1; });
    std::signal(SIGTERM, [](int) { interrupted = 1; });
    Sampler sampler{data, cfg.shuffle, m.device.is_cuda(), cfg.seed, -1, {}};
    auto fetch = [&](uint64_t cursor) {
        int n = cfg.repeat ? cfg.batch : std::min<size_t>(data.rows - cursor, size_t(cfg.batch));
        return std::async(std::launch::async, [&, cursor, n] { return sampler.get(cursor, n); });
    };
    auto future = fetch(s.cursor);
    int64_t valid = 0, inputs = 0, rows = 0;
    int last = s.step;
    auto start = Clock::now();
    auto sums = at::zeros({4}, m.rope.options());
    while (s.step < until) {
        auto batch = future.get();
        int n = batch.host.size(0);
        s.cursor += n;
        s.tokens += batch.inputs;
        if (s.step + 1 < until)
            future = fetch(s.cursor);
        auto lr = cfg.rate(s.step);
        sums += step(m, cfg, batch);
        auto norm = adam.update(cfg, lr);
        ++s.step;
        rows += n;
        valid += batch.valid;
        inputs += batch.inputs;
        bool done = interrupted || s.step == until;
        bool eval =
            val.rows && (s.step == cfg.steps || (cfg.eval_every && s.step % cfg.eval_every == 0));
        bool save = done || (cfg.save_every && s.step % cfg.save_every == 0);
        if (save || eval || s.step % cfg.log_every == 0 || s.step == 1) {
            auto host = sums.cpu();
            auto a = host.data_ptr<float>();
            double ce = a[0] / valid, r = a[1] / rows, grad = norm.item<double>();
            double elapsed = seconds(start);
            run.emit(s.step, {{"train/loss", ce + cfg.coefficient * r},
                              {"train/cross_entropy", ce},
                              {"train/ratio_loss", r},
                              {"train/compression", inputs / a[2]},
                              {"train/grad_norm", grad},
                              {"train/lr", lr},
                              {"train/input_tokens", double(s.tokens)},
                              {"train/graph_fallbacks", double(step.fallbacks)},
                              {"train/targets", double(valid)},
                              {"train/tokens_per_s", inputs / elapsed},
                              {"train/ms_per_step", 1e3 * elapsed / (s.step - last)}});
            if (eval && !interrupted) {
                double score = evaluate(m, cfg, val, run, s.step);
                if (score < s.best) {
                    s.best = score;
                    save_safe((run.dir / "best.safetensors").string(), canonical(m));
                }
            }
            if (save || interrupted)
                checkpoint(run.dir / "last.pt", m, adam, s, signature);
            if (done || interrupted)
                break;
            sums.zero_();
            valid = inputs = rows = 0;
            last = s.step;
            start = Clock::now();
        }
    }
    if (!interrupted)
        save_safe((run.dir / "model.safetensors").string(), canonical(m));
}

void generate(Model &m, Options &o, bool scores) {
    check(m.vocab == 256, "Generation expects raw bytes");
    std::string prompt = o.get("prompt"), dest = o.get("output");
    std::string input = o.get("input");
    if (!input.empty()) {
        check(prompt.empty() && fs::file_size(input) <= size_t(context),
              "Choose prompt or input within context_len");
        std::ifstream file(input, std::ios::binary);
        prompt.assign(std::istreambuf_iterator<char>(file), {});
    }
    auto n = scores ? 0 : o.integer("new", 64, 1, context);
    auto temp = o.real("temperature", "1", 0, 100);
    o.finish();
    check(!prompt.empty() && prompt.size() + n <= size_t(context + 1),
          "Need a nonempty prompt and prompt + new <= context_len + 1");
    check(!dest.empty() && !fs::exists(dest), "Specify an unused output path");
    at::NoGradGuard guard;
    m.inference();
    Decode cache;
    auto bytes = at::from_blob(prompt.data(), {1, (int64_t)prompt.size()}, at::kByte)
                     .to(m.device, at::kLong);
    auto result = m.forward(bytes, {}, scores ? nullptr : &cache);
    if (scores) {
        save_safe(
            dest,
            {{"logits", result.logits}, {"probabilities", result.p}, {"boundaries", result.b}});
        return;
    }
    auto logits = result.logits.select(1, prompt.size() - 1).to(at::kFloat);
    for (int i = 0; i < n; ++i) {
        if (i)
            logits = m.next((uint8_t)prompt.back(), cache);
        int token = temp == 0 ? logits.argmax().item<int>()
                              : at::multinomial((logits / temp).softmax(-1), 1).item<int>();
        prompt.push_back(static_cast<char>(token));
    }
    std::ofstream file(dest, std::ios::binary);
    file << prompt;
    file.close();
    check(file.good(), "Generation write failed");
}

// Deterministic diagnostics for tests against the Python implementation.
void probe(Model &m, Options &o) {
    int t = o.integer("length", 37, 2, context);
    std::string out = o.get("out");
    bool cache = o.integer("cache", 0, 0, 1);
    o.finish();
    check(!out.empty(), "Set out");
    fs::create_directories(out);
    auto ids = at::randint(m.vocab, {3, t}, at::kLong);
    ids[0].zero_();
    ids = ids.to(m.device);
    auto [logits, p, b] = m.forward(ids);
    auto x = logits.to(at::kFloat);
    auto loss = at::cross_entropy_loss(x.flatten(0, 1), ids.roll({-1}, {1}).flatten());
    auto prob = p.mean(1), freq = b.to(at::kFloat).mean(1);
    loss = loss + .03 * 1.5 * (2 * prob * freq + (1 - prob) * (1 - freq)).mean();
    loss.backward();
    save_safe(out + "/grad.safetensors", canonical(m, true));
    State values{{"ids", ids}, {"logits", x}, {"p", p}, {"b", b}, {"loss", loss}};
    if (cache) {
        at::NoGradGuard guard;
        Decode c;
        std::vector<Tensor> seq;
        auto row = ids[1].cpu();
        int prefix = t / 2;
        seq.push_back(
            m.forward(ids.narrow(0, 1, 1).narrow(1, 0, prefix), {}, &c).logits.squeeze(0));
        for (int i = prefix; i < t; ++i)
            seq.push_back(m.next(row[i].item<int>(), c));
        values["cached"] = at::cat(seq);
    }
    save_safe(out + "/probe.safetensors", values);
    Adam adam(m);
    Options defaults(0, nullptr);
    Config cfg(defaults);
    adam.update(cfg, cfg.lr);
    save_safe(out + "/updated.safetensors", canonical(m));
}

int main_impl(int argc, char **argv) {
    if (argc < 2 || std::string(argv[1]) == "--help") {
        std::cout
            << "hnet train|eval|bench|predict|generate|prepare|export|probe [@file.cfg] key=value "
               "...\n"
               "  train train=corpus.bin val=heldout.bin out=run batch=32 lr=0.005 steps=1000\n"
               "  eval val=heldout.bin init=run/model.safetensors out=test\n"
               "  generate init=run/last.pt prompt=Hello new=64 output=sample.bin\n"
               "  export init=run/last.pt output=model.safetensors\n";
        return argc < 2 ? 1 : 0;
    }
    std::string mode = argv[1];
    Options o(argc, argv);
    if (mode == "prepare") {
        prepare(o);
        return 0;
    }
    context = o.integer("context_len", 4096, 2, 4096);
    window = o.integer("window_size", context, 1, context);
    at::set_num_threads(o.integer("threads", 4, 1, 256));
    at::manual_seed(o.integer("seed", 0));
#ifdef HNET_CUDA
    auto dev = o.get("device", "cuda");
#else
    auto dev = o.get("device", "cpu");
    check(dev == "cpu", "Rebuild with HNET_CUDA=ON for CUDA");
#endif
    check(dev == "cuda" || dev == "cpu", "device=cpu or cuda");
    bool bf16 = o.integer("bf16", dev == "cuda", 0, 1);
    check(!bf16 || dev == "cuda", "BF16 requires CUDA");
    int vocab = o.integer("vocab", 256, 2, 1048576);
    auto scale = o.real("scale", "0.0625", 1e-8, 100);
    auto init = o.get("init");
#ifdef HNET_CUDA
    std::optional<c10::cuda::CUDAStreamGuard> guard;
    if (dev == "cuda")
        guard.emplace(c10::cuda::getStreamFromPool());
#endif
    auto arch = o.get("arch", "hnet");
    check(arch == "hnet" || arch == "transformer", "Invalid architecture");
    Model model(at::Device(dev), vocab, bf16, scale, arch == "transformer");
    if (mode == "train" || mode == "eval") {
        Config cfg(o);
        bool prepared = o.integer("prepared", 0, 0, 1), verify = o.integer("verify", 0, 0, 1);
        auto out = o.get("out");
        Corpus val(o.get("val"), prepared, vocab, verify);
        o.resolved["#val_id"] = val.id;
        o.resolved["#val_rows"] = std::to_string(val.rows);
        if (mode == "train") {
            Corpus data(o.get("train"), prepared, vocab, verify);
            train(model, cfg, o, data, val, out, init);
        } else {
            o.finish();
            check(val.rows && !init.empty(), "Evaluation needs val and init");
            auto s = initialize(model, init);
            model.inference();
            Run run(out, o, false);
            evaluate(model, cfg, val, run, s.step);
        }
    } else {
        initialize(model, init);
        if (mode == "arc") {
            check(!init.empty(), "Set init");
            arc_decode(model, o);
        } else if (mode == "generate" || mode == "predict") {
            check(!init.empty(), "Set init");
            generate(model, o, mode == "predict");
        } else if (mode == "bench")
            benchmark(model, o);
        else if (mode == "probe")
            probe(model, o);
        else if (mode == "export") {
            auto dest = o.get("output");
            o.finish();
            check(!dest.empty() && !fs::exists(dest), "Specify unused output");
            save_safe(dest, canonical(model));
        } else
            throw std::runtime_error("Unknown command " + mode);
    }
    return interrupted ? 130 : 0;
}
} // namespace hn
int main(int argc, char **argv) {
    try {
        return hn::main_impl(argc, argv);
    } catch (const c10::Error &e) {
        std::cerr << "hnet: " << e.what_without_backtrace() << "\n";
    } catch (const std::exception &e) {
        std::cerr << "hnet: " << e.what() << "\n";
    }
    return 1;
}
