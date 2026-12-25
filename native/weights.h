#pragma once
#include "model.h"
#include "options.h"
#include <filesystem>
#include <json-c/json.h>
#include <memory>

namespace hn {
using State = std::map<std::string, Tensor>;
// Views into the native storage, using the original HNet.state_dict() keys.
// This same mapping is used in both directions and for gradient diagnostics.
inline State canonical(Model &model, bool gradients = false) {
    State out = gradients ? State{} : model.unused;
    auto get = [&](std::string k) {
        auto &w = model.weights.at(k);
        return gradients ? w.grad() : w.detach();
    };
    if (model.flat) {
        out["embedding.weight"] = get("embedding");
        out["lm_head.weight"] = get("lm");
    } else {
        out["encoder_sequence_model.embedding.weight"] = get("embedding");
        out["decoder_sequence_model.lm_head.weight"] = get("lm");
        out["increase_dim.vector"] = get("increase");
        out["decoder.linear.weight"] = get("skip");
        auto qk = get("router").chunk(2, 0);
        out["encoder.q.weight"] = qk[0];
        out["encoder.k.weight"] = qk[1];
    }
    for (std::string s : {"enc", "core", "dec"}) {
        std::string name = s == "core"  ? "transformer."
                           : s == "enc" ? "encoder_sequence_model."
                                        : "decoder_sequence_model.";
        if (model.flat && s != "core")
            continue;
        if (model.flat)
            name = "";
        out[name + "norm.weight"] = get(s + "_norm");
        int active = 8 * (s == "core" ? inner : outer) / 3;
        for (int i = 0; i < (model.flat ? 10 : s == "core" ? 8 : 4); ++i) {
            auto k = s + "_" + std::to_string(i) + "_",
                 prefix = name + "layers." + std::to_string(i) + ".layers.";
            out[prefix + "0.norm.weight"] = get(k + "n1");
            out[prefix + "0.mla.qkv.weight"] = get(k + "qkv");
            out[prefix + "0.mla.w.weight"] = get(k + "out");
            out[prefix + "1.norm.weight"] = get(k + "n2");
            auto halves = get(k + "up").chunk(2, 0);
            out[prefix + "1.ffn.w.weight"] = halves[0].slice(0, 0, active);
            out[prefix + "1.ffn.v.weight"] = halves[1].slice(0, 0, active);
            out[prefix + "1.ffn.w2.weight"] = get(k + "down").slice(1, 0, active);
        }
    }
    return out;
}
inline void save_safe(const std::string &path, State state) {
    // Keys are internal fixed names. All serialized tensors are contiguous F32.
    std::ostringstream json;
    json << "{";
    uint64_t offset = 0;
    for (auto &[key, t] : state) {
        t = t.detach().to(at::kCPU, at::kFloat).contiguous();
        if (offset)
            json << ",";
        json << "\"" << key << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (int i = 0; i < t.dim(); ++i)
            json << (i ? "," : "") << t.size(i);
        json << "],\"data_offsets\":[" << offset << "," << offset + t.nbytes() << "]}";
        offset += t.nbytes();
    }
    json << "}";
    std::string header = json.str();
    header.resize((header.size() + 7) / 8 * 8, ' ');
    uint64_t n = header.size();
    std::ofstream file;
    file.open(path + ".tmp", std::ios::binary);
    check(file.good(), "Cannot open " + path + ".tmp");
    file.write((char *)&n, 8);
    file.write(header.data(), n);
    for (auto &[k, t] : state)
        file.write((char *)t.data_ptr<float>(), t.nbytes());
    file.close();
    if (!file.good()) {
        std::filesystem::remove(path + ".tmp");
        throw std::runtime_error("Weights write failed. Check free space at " + path);
    }
    std::filesystem::rename(path + ".tmp", path);
}
inline void load_safe(const std::string &path, Model &model) {
    std::ifstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path, std::ios::binary);
    uint64_t n;
    file.read((char *)&n, 8);
    auto bytes = std::filesystem::file_size(path);
    check(n > 0 && n <= 1 << 24 && n <= bytes - 8, "Invalid safetensors header");
    std::string header(n, ' ');
    file.read(header.data(), n);
    std::unique_ptr<json_object, decltype(&json_object_put)> root(
        json_tokener_parse(header.c_str()), json_object_put);
    check(json_object_is_type(root.get(), json_type_object), "Invalid safetensors JSON");
    auto dict = canonical(model);
    check(size_t(json_object_object_length(root.get())) ==
              dict.size() + (json_object_object_get(root.get(), "__metadata__") != nullptr),
          "Unexpected number of HNet tensors");
    std::map<uint64_t, uint64_t> intervals;
    for (auto &[key, t] : dict) {
        auto obj = json_object_object_get(root.get(), key.c_str());
        auto field = [&](const char *k, json_type kind) {
            auto f = json_object_object_get(obj, k);
            check(json_object_is_type(f, kind), "Bad or missing tensor " + key);
            return f;
        };
        auto shape = field("shape", json_type_array);
        check(json_object_array_length(shape) == size_t(t.dim()), "Bad rank: " + key);
        for (int i = 0; i < t.dim(); ++i)
            check(json_object_get_int64(json_object_array_get_idx(shape, i)) == t.size(i),
                  "Bad shape: " + key);
        std::string dtype = json_object_get_string(field("dtype", json_type_string));
        check(dtype == "F32" || dtype == "F16" || dtype == "BF16", "Unsupported dtype: " + dtype);
        auto data = at::empty(t.sizes(), dtype == "F32"   ? at::kFloat
                                         : dtype == "F16" ? at::kHalf
                                                          : at::kBFloat16);
        auto offsets = field("data_offsets", json_type_array);
        check(json_object_array_length(offsets) == 2, "Invalid offsets");
        uint64_t start = json_object_get_int64(json_object_array_get_idx(offsets, 0)),
                 end = json_object_get_int64(json_object_array_get_idx(offsets, 1));
        check(start < end && end <= bytes - 8 - n && end - start == data.nbytes() &&
                  intervals.emplace(start, end).second,
              "Invalid range: " + key);
        file.seekg(8 + n + start);
        file.read((char *)data.data_ptr(), data.nbytes());
        t.copy_(data);
    }
    uint64_t prev = 0;
    for (auto [begin, end] : intervals) {
        check(begin == prev, "Overlapping or missing weight data");
        prev = end;
    }
    check(prev == bytes - 8 - n, "Unexpected trailing weight data");
}
} // namespace hn
