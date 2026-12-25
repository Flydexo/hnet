#pragma once
#include "../weights.h"
#include <ATen/core/grad_mode.h>
#include <fstream>

namespace hn {
// One prompt per line, no target data. Generate dimensions before cell bytes.
inline void arc_decode(Model &m, Options &o) {
    std::ifstream in(o.get("input"));
    std::ofstream out(o.get("output"));
    int batch = o.integer("batch", 64, 1, 512);
    bool raw = o.integer("raw", 0, 0, 1);
    o.finish();
    check(in.good() && out.good() && m.vocab == 256, "Invalid ARC files or vocab");
    at::NoGradGuard guard;
    m.inference();
    std::string line;
    while (in.peek() != EOF) {
        std::vector<std::vector<int64_t>> rows;
        while (int(rows.size()) < batch && std::getline(in, line)) {
            std::istringstream ss(line);
            auto &r = rows.emplace_back();
            int x;
            while (ss >> x) {
                check(x >= 0 && x < 256, "Bad token");
                r.push_back(x);
            }
            check(!r.empty(), "Empty prompt");
        }
        int n = rows.size();
        std::vector<std::vector<int>> result(n);
        std::vector<int> cells(n, 0);
        std::vector<int> active;
        for (int i = 0; i < n; ++i)
            active.push_back(i);
        for (int step = 0; !active.empty(); ++step) {
            int t = 0;
            for (int i : active)
                t = std::max(t, std::min(context, int(rows[i].size())));
            auto input = at::zeros({int(active.size()), t}, at::kLong);
            auto last = at::empty({int(active.size())}, at::kLong);
            for (size_t j = 0; j < active.size(); ++j) {
                auto &r = rows[active[j]];
                int len = std::min(t, int(r.size()));
                std::copy(r.end() - len, r.end(), input.data_ptr<int64_t>() + j * t);
                last.data_ptr<int64_t>()[j] = j * t + len - 1;
            }
            auto logits = m.forward(input.to(m.device))
                              .logits.flatten(0, 1)
                              .index_select(0, last.to(m.device))
                              .to(at::kFloat)
                              .cpu();
            std::vector<int> next;
            for (size_t j = 0; j < active.size(); ++j) {
                int i = active[j];
                bool single = !raw && step >= 2 && cells[i] == 1;
                int lo = step < 2 ? 110
                         : single ? 100
                                  : 0,
                    hi = step < 2 ? 140
                         : raw ? 10
                         : single ? 110
                                  : 100;
                auto p = logits.data_ptr<float>() + j * 256;
                int token = std::max_element(p + lo, p + hi) - p;
                rows[i].push_back(token);
                result[i].push_back(token);
                if (step == 1)
                    cells[i] = (result[i][0] - 109) * (token - 109);
                if (step >= 2)
                    cells[i] -= (raw || single) ? 1 : 2;
                if (step == 0 || cells[i] > 0)
                    next.push_back(i);
            }
            active.swap(next);
        }
        for (auto &r : result) {
            for (int x : r)
                out << x << " ";
            out << "\n";
        }
    }
    out.close();
    check(out.good(), "Failed to write ARC predictions");
}
} // namespace hn
