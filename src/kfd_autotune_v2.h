#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace kfd_v2 {

struct TuneEntry {
    int winner_idx = 0;
    double winner_us = 0.0;
    double baseline_us = 0.0;
    std::string winner_label;
};

// General multi-candidate persistent autotuner (replaces the 4 hardcoded binary TUNE_* knobs).
// Automatically invalidated whenever hw_fingerprint or model_key changes.
// Enforces hysteresis (default 2%) so noisy micro-diffs never flip-flop.
class AutotunerV2 {
public:
    AutotunerV2(std::string hw_fp, std::string model_key, std::string cache_path = "")
        : hw_fp_(std::move(hw_fp)),
          model_key_(std::move(model_key)),
          cache_path_(std::move(cache_path)) {}

    // Returns true if cached winner exists for `tune_key`.
    bool lookup(const std::string& tune_key, TuneEntry& out) const {
        auto it = entries_.find(tune_key);
        if (it == entries_.end()) return false;
        out = it->second;
        return true;
    }

    // Probes N candidate launch lambdas (each returns GPU duration in microseconds).
    // Requires `warmup_fn` to be called once before probing when DPM is `auto`.
    template <typename Fn>
    TuneEntry probe_and_store(const std::string& tune_key,
                              const std::vector<std::string>& labels,
                              const std::vector<Fn>& measure_us_fns,
                              int reps = 5,
                              double hysteresis = 0.02) {
        const size_t n = measure_us_fns.size();
        TuneEntry best;
        if (n == 0) return best;

        std::vector<double> medians(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            // 1 warmup + median of `reps`
            (void)measure_us_fns[i]();
            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(std::max(1, reps)));
            for (int r = 0; r < std::max(1, reps); ++r) {
                samples.push_back(measure_us_fns[i]());
            }
            std::sort(samples.begin(), samples.end());
            medians[i] = samples[samples.size() / 2];
        }

        // Candidate 0 is the safe baseline; switch only if strictly faster by > hysteresis.
        size_t win = 0;
        double win_us = medians[0];
        for (size_t i = 1; i < n; ++i) {
            if (medians[i] > 0.0 && medians[i] < win_us * (1.0 - hysteresis)) {
                win = i;
                win_us = medians[i];
            }
        }
        best.winner_idx = static_cast<int>(win);
        best.winner_us = win_us;
        best.baseline_us = medians[0];
        best.winner_label = (win < labels.size()) ? labels[win] : std::to_string(win);
        entries_[tune_key] = best;
        return best;
    }

    // Minimal zero-dependency persistence format (key=idx|win_us|base_us|label)
    // Header line stores hw_fp & model_key — mismatch invalidates cleanly.
    bool save() const {
        if (cache_path_.empty()) return false;
        std::ofstream f(cache_path_, std::ios::trunc);
        if (!f) return false;
        f << "HEADER " << hw_fp_ << " " << model_key_ << "\n";
        for (const auto& kv : entries_) {
            f << kv.first << "\t" << kv.second.winner_idx << "\t"
              << kv.second.winner_us << "\t" << kv.second.baseline_us << "\t"
              << kv.second.winner_label << "\n";
        }
        return static_cast<bool>(f);
    }

    bool load() {
        entries_.clear();
        if (cache_path_.empty()) return false;
        std::ifstream f(cache_path_);
        if (!f) return false;
        std::string tag, fp, mk;
        if (!(f >> tag >> fp >> mk)) return false;
        if (tag != "HEADER" || fp != hw_fp_ || mk != model_key_) {
            return false; // Automatic invalidation on HW or model change!
        }
        std::string line;
        std::getline(f, line); // consume newline
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            size_t p1 = line.find('\t');
            size_t p2 = (p1 == std::string::npos) ? p1 : line.find('\t', p1 + 1);
            size_t p3 = (p2 == std::string::npos) ? p2 : line.find('\t', p2 + 1);
            size_t p4 = (p3 == std::string::npos) ? p3 : line.find('\t', p3 + 1);
            if (p4 == std::string::npos) continue;
            std::string key = line.substr(0, p1);
            TuneEntry e;
            e.winner_idx = std::stoi(line.substr(p1 + 1, p2 - p1 - 1));
            e.winner_us = std::stod(line.substr(p2 + 1, p3 - p2 - 1));
            e.baseline_us = std::stod(line.substr(p3 + 1, p4 - p3 - 1));
            e.winner_label = line.substr(p4 + 1);
            entries_[key] = e;
        }
        return true;
    }

    size_t size() const noexcept { return entries_.size(); }

private:
    std::string hw_fp_;
    std::string model_key_;
    std::string cache_path_;
    std::unordered_map<std::string, TuneEntry> entries_;
};

} // namespace kfd_v2
