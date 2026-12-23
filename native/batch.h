#pragma once
#include "data.h"
#include "model.h"
#include <memory>

namespace hn {
// A raw file is one sequence. A prepared dataset can contain independent
// records (no loss between documents). Both representations are mmap-backed.
struct Shard {
    std::unique_ptr<Dataset> records;
    const uint8_t *raw = nullptr;
    size_t size = 0, rows = 0;
    uint64_t hash = Header{}.hash;
    Shard(std::string path, bool prepared, int vocab, bool verify) {
        if (prepared) {
            records = std::make_unique<Dataset>(path);
            auto h = *records->header;
            check(h.context == unsigned(context) && h.vocab == unsigned(vocab),
                  "Dataset context/vocab mismatch");
            if (verify)
                records->verify();
            rows = h.rows;
            hash = h.hash;
            return;
        }
        check(vocab == 256, "Raw bytes require vocab=256");
        int fd = open(path.c_str(), O_RDONLY);
        check(fd >= 0, "Cannot open " + path);
        struct stat st{};
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 2) {
            close(fd);
            throw std::runtime_error("Need a regular file of >=2 bytes: " + path);
        }
        size = st.st_size;
        raw = (const uint8_t *)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        check(raw != MAP_FAILED, "Cannot mmap " + path);
        rows = (size - 2) / context + 1;
        // Quick identity for large corpora. verify=1 hashes every byte.
        hash ^= size;
        size_t stride = verify ? 4096 : std::max(size_t(4096), size / 64);
        for (size_t start = 0; start < size; start += stride)
            for (size_t j = start; j < std::min(size, start + 4096); ++j)
                hash = (hash ^ raw[j]) * 1099511628211ULL;
        hash = (hash ^ raw[size - 1]) * 1099511628211ULL;
    }
    ~Shard() {
        if (raw)
            munmap((void *)raw, size);
    }
    int read(size_t row, int64_t *x, int64_t *y) const {
        auto record = raw ? nullptr : (*records)[row];
        int n = raw ? std::min(size - row * context, size_t(context + 1)) : record[0];
        auto get = [&](int i) -> int64_t { return raw ? raw[row * context + i] : record[i + 1]; };
        for (int i = 0; i < context; ++i) {
            x[i] = i < n ? get(i) : 0;
            y[i] = i + 1 < n ? get(i + 1) : -100;
        }
        return n;
    }
};
struct Corpus {
    std::vector<std::unique_ptr<Shard>> shards;
    std::vector<size_t> ends;
    size_t rows = 0;
    std::string id;
    Corpus(std::string paths, bool prepared, int vocab, bool verify) {
        std::vector<std::string> files;
        if (paths[0] == '@') {
            std::ifstream manifest(paths.substr(1));
            std::string line;
            while (std::getline(manifest, line))
                if (!line.empty())
                    files.push_back(line);
            check(manifest.eof(), "Cannot read manifest " + paths);
        } else if (!paths.empty())
            files.push_back(paths);
        for (auto &path : files) {
            auto &s = *shards.emplace_back(std::make_unique<Shard>(path, prepared, vocab, verify));
            rows += s.rows;
            ends.push_back(rows);
            id += std::to_string(s.hash) + "/" + std::to_string(s.rows) + ",";
        }
    }
    int read(size_t index, int64_t *x, int64_t *y) const {
        size_t j = std::upper_bound(ends.begin(), ends.end(), index) - ends.begin();
        return shards.at(j)->read(index - (j ? ends[j - 1] : 0), x, y);
    }
};
struct Batch {
    Tensor host;
    int64_t valid = 0, inputs = 0;
    bool padded = false;
};
struct Sampler {
    const Corpus &data;
    bool shuffle, pin;
    int seed;
    int64_t epoch = -1;
    std::vector<size_t> order;
    Batch get(uint64_t cursor, int n) {
        Batch batch;
        batch.host = at::empty({n, 2 * context + 1},
                               at::TensorOptions().dtype(at::kLong).pinned_memory(pin));
        for (int i = 0; i < n; ++i, ++cursor) {
            size_t row = cursor % data.rows;
            if (shuffle) {
                int64_t pass = cursor / data.rows;
                if (epoch != pass) {
                    epoch = pass;
                    order.resize(data.rows);
                    std::iota(order.begin(), order.end(), 0);
                    std::mt19937_64 rng(uint64_t(seed) + pass);
                    // Explicit Fisher-Yates for identical restart order across STL implementations.
                    for (size_t j = order.size(); j > 1; --j)
                        std::swap(order[j - 1], order[rng() % j]);
                }
                row = order[row];
            }
            auto ptr = batch.host.data_ptr<int64_t>() + i * (2 * context + 1);
            int length = data.read(row, ptr, ptr + context);
            ptr[2 * context] = std::min(length, context);
            batch.valid += length - 1;
            batch.inputs += ptr[2 * context];
            batch.padded |= length < context;
        }
        return batch;
    }
};
} // namespace hn
