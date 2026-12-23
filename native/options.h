#pragma once
#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace hn {
inline void check(bool ok, const std::string &msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
template <class T> T number(const std::string &s) {
    T n{};
    auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    check(ec == std::errc{} && end == s.data() + s.size(), "Invalid integer: " + s);
    return n;
}
struct Options {
    std::map<std::string, std::string> opts, resolved;
    void add(std::string s) {
        auto pos = s.find('=');
        check(pos != s.npos && pos > 0, "Expected key=value: " + s);
        opts[s.substr(0, pos)] = s.substr(pos + 1);
    }
    Options(int argc, char **argv) {
        for (int i = 2; i < argc; ++i) {
            std::string s = argv[i];
            if (s[0] != '@') {
                add(s);
                continue;
            }
            std::ifstream in(s.substr(1));
            check(in.good(), "Cannot open " + s);
            while (std::getline(in, s)) {
                s = s.substr(0, s.find('#'));
                auto first = s.find_first_not_of(" \r\t");
                if (first != s.npos)
                    add(s.substr(first, s.find_last_not_of(" \r\t") - first + 1));
            }
        }
    }
    std::string get(std::string k, std::string def = "") {
        auto it = opts.find(k);
        if (it != opts.end()) {
            def = it->second;
            opts.erase(it);
        }
        check(def.find_first_of("\r\n") == def.npos, "Invalid option " + k);
        return resolved[k] = def;
    }
    int integer(std::string k, int def, int lo = 0, int hi = 1000000000) {
        int v = number<int>(get(k, std::to_string(def)));
        check(v >= lo && v <= hi, "Out of range: " + k);
        return v;
    }
    double real(std::string k, std::string def, double lo = 0, double hi = 1e6) {
        auto s = get(k, def);
        size_t n;
        double d = std::stod(s, &n);
        check(n == s.size() && std::isfinite(d) && d >= lo && d <= hi, "Invalid " + k);
        return d;
    }
    void finish() {
        if (!opts.empty())
            throw std::runtime_error("Unknown option: " + opts.begin()->first);
    }
};
} // namespace hn
