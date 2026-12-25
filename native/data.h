#pragma once
#include "options.h"
#include <algorithm>
#include <array>
#include <fcntl.h>
#include <filesystem>
#include <numeric>
#include <random>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hn {
namespace fs = std::filesystem;
constexpr char bases[] = "-ATCGN";
inline int base_id(char c) {
    auto i = std::string_view(bases).find(std::toupper(static_cast<unsigned char>(c)));
    check(i != std::string_view::npos && i > 0, "Invalid base in DNA: " + std::string(1, c));
    return i;
}
// Each row stores its true length, up to context inputs and one lookahead.
// Overlap the last token at a context break to score each transition once.
struct Header {
    uint64_t magic = 0x31415441444e48ULL, rows = 0, hash = 14695981039346656037ULL;
    uint32_t context = 0, vocab = 0;
};
inline uint64_t digest(uint64_t h, const uint32_t *row, size_t count) {
    for (size_t j = 0; j < count; ++j)
        h = (h ^ row[j]) * 1099511628211ULL;
    return h;
}
inline void prepare(Options &o) {
    auto format = o.get("format", "bytes"), input = o.get("input", "-"), path = o.get("output");
    Header h;
    h.context = o.integer("context_len", 4096, 2, 4096);
    h.vocab = o.integer("vocab", format == "bytes" ? 256 : 6, 2);
    o.finish();
    check(format == "dna" || format == "fasta" || format == "ids" || format == "bytes",
          "Unknown data format");
    check(!path.empty() && !fs::exists(path) && !fs::exists(path + ".tmp"),
          "Specify an unused output path");
    std::ifstream file;
    if (input != "-") {
        file.open(input, std::ios::binary);
        check(file.good(), "Cannot open " + input);
    }
    std::istream &in = input == "-" ? std::cin : file;
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path + ".tmp", std::ios::binary);
    try {
        out.write((char *)&h, sizeof(h));
        std::vector<uint32_t> row(h.context + 2);
        auto flush = [&] {
            if (row[0] >= 2) {
                std::fill(row.begin() + 1 + row[0], row.end(), 0);
                out.write((char *)row.data(), row.size() * sizeof(uint32_t));
                h.hash = digest(h.hash, row.data(), row.size());
                ++h.rows;
            }
            row[0] = 0;
        };
        auto append = [&](uint32_t token) {
            check(token < h.vocab, "Token outside vocabulary");
            row[++row[0]] = token;
            if (row[0] == h.context + 1) {
                flush();
                row[1] = token;
                row[0] = 1;
            }
        };
        if (format == "bytes") {
            char c;
            while (in.get(c))
                append((unsigned char)c);
        } else {
            std::string line;
            while (std::getline(in, line)) {
                if (format == "fasta" && line[0] == '>') {
                    flush();
                    continue;
                }
                if (format == "ids") {
                    std::istringstream stream(line);
                    std::string token;
                    while (stream >> token)
                        append(number<uint32_t>(token));
                } else
                    for (char c : line)
                        if (!std::isspace((unsigned char)c))
                            append(base_id(c));
                if (format != "fasta")
                    flush();
            }
        }
        check(in.eof() && !in.bad(), "Read failed");
        flush();
        check(h.rows > 0, "No next-token pairs in dataset");
        out.seekp(0);
        out.write((char *)&h, sizeof(h));
        out.close();
        fs::rename(path + ".tmp", path);
        std::cerr << h.rows << " rows, fingerprint " << h.hash << "\n";
    } catch (...) {
        fs::remove(path + ".tmp");
        throw;
    }
}

struct Dataset {
    const Header *header;
    size_t bytes;
    Dataset(const Dataset &) = delete;
    explicit Dataset(const std::string &path) {
        int fd = open(path.c_str(), O_RDONLY);
        check(fd >= 0, "Cannot open dataset " + path);
        struct stat st{};
        if (fstat(fd, &st) || st.st_size < (off_t)sizeof(Header)) {
            close(fd);
            throw std::runtime_error("Invalid dataset");
        }
        bytes = st.st_size;
        header = (const Header *)mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        check(header != MAP_FAILED, "mmap failed");
        auto h = *header;
        if (h.magic != Header{}.magic || !h.rows || !h.context || h.context > 1048576 ||
            h.vocab < 2 || h.vocab > 1000000000 || h.rows > (bytes - sizeof(Header)) / 4 ||
            bytes != sizeof(Header) + h.rows * (h.context + 2) * 4) {
            munmap((void *)header, bytes);
            throw std::runtime_error("Invalid dataset header");
        }
    }
    ~Dataset() { munmap((void *)header, bytes); }
    const uint32_t *operator[](size_t i) const {
        auto p = reinterpret_cast<const uint32_t *>(header + 1) + i * (header->context + 2);
        check(p[0] >= 2 && p[0] <= header->context + 1, "Bad record length");
        return p;
    }
    void verify() const {
        uint64_t hash = Header{}.hash;
        for (size_t i = 0; i < header->rows; ++i) {
            auto row = (*this)[i];
            for (unsigned j = 1; j <= row[0]; ++j)
                check(row[j] < header->vocab, "Invalid token ID");
            hash = digest(hash, row, header->context + 2);
        }
        check(hash == header->hash, "Dataset fingerprint mismatch");
    }
};
} // namespace hn
