#include "../src/kfd_autotune_v2.h"
#include "../src/kfd_hw_profile.h"
#include "../src/kfd_layout.h"
#include "../src/kfd_model_spec.h"
#include "../src/kfd_planner.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace kfd_v2;

int main() {
    const KfdHwProfile hw = KfdHwProfile::strix_halo_default();

    // 1. KFD_REPACK layout sizing + lossless pad/unpack round-trip
    const uint64_t n_rows = 128;
    KfdTensorLayout L4096 = compute_repack_layout(hw, 4096, n_rows, /*bf16*/ 30, true, 128);
    assert(L4096.is_padded());
    assert(L4096.padded_row_bytes == 4352);
    assert(L4096.alloc_bytes == 4352 * n_rows);

    KfdTensorLayout L2176 = compute_repack_layout(hw, 2176, n_rows, /*q8_0*/ 8, true, 128);
    assert(!L2176.is_padded());
    assert(L2176.padded_row_bytes == 2176);

    std::vector<uint8_t> raw(4096 * n_rows), padded(L4096.alloc_bytes, 0xCC), back(4096 * n_rows, 0);
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = uint8_t((i * 131u) & 0xffu);
    pack_rows_padded(raw.data(), padded.data(), 4096, L4096.padded_row_bytes, n_rows);
    // Verify padding tail zeroed cleanly
    for (uint64_t r = 0; r < n_rows; ++r) {
        assert(padded[r * 4352 + 4096] == 0);
        assert(padded[r * 4352 + 4351] == 0);
    }
    unpack_rows_padded(padded.data(), back.data(), 4096, L4096.padded_row_bytes, n_rows);
    assert(back == raw);

    // Registry lookup & range erase
    KfdLayoutRegistry reg;
    reg.register_layout(0x100000, L4096);
    KfdTensorLayout got;
    assert(reg.find(0x100000, got) && got.padded_row_bytes == 4352);
    reg.erase_range(0x110000, 0x120000);
    assert(reg.size() == 0);

    // 2. ModelSpec deduplication, dual residency & key sensitivity
    KfdModelSpec ms("demo-model", hw);
    KfdKernelSpec g{"gemv", "q4_0", "STREAM_COLD", 2048, 0, 1152, 0, 0, 0, 4, "SINGLE_ROW"};
    ms.add_spec(g);
    ms.add_spec(g); // duplicate ignored
    assert(ms.specs().size() == 1);

    KfdKernelSpec fa{"fa", "q8_0", "MALL_PIN", 128, 0, 136, 0, 0, 0, 0, "SINGLE_ROW"};
    ms.add_dual_residency(fa);
    assert(ms.specs().size() == 3); // gemv + fa(MALL_PIN) + fa(STREAM_COLD)

    const std::string mk1 = ms.model_key_hex();
    KfdModelSpec ms2 = ms;
    ms2.add_spec({"elem_copy", "f32", "MALL_PIN", 1024, 0, 0, 0, 0, 0, 256, "SINGLE_ROW"});
    assert(ms2.model_key_hex() != mk1);
    assert(ms.to_json().find("\"model_key\"") != std::string::npos);

    // 3. AutotunerV2 hysteresis + persistence + automatic invalidation
    const std::string path = "/tmp/test_v2_autotune_cache.tsv";
    AutotunerV2 t1(hw.fingerprint_hex(), mk1, path);
    int call = 0;
    std::vector<std::function<double()>> fns = {
        [&]() { ++call; return 100.0; }, // baseline
        [&]() { ++call; return 99.0;  }, // -1% (inside 2% hysteresis -> keep 0!)
        [&]() { ++call; return 50.0;  }, // -50% (must win!)
    };
    TuneEntry win = t1.probe_and_store("op_a", {"base", "tiny", "fast"}, fns, 3, 0.02);
    assert(win.winner_idx == 2 && win.winner_label == "fast");
    assert(t1.save());

    // Matching key loads cleanly
    AutotunerV2 t2(hw.fingerprint_hex(), mk1, path);
    assert(t2.load());
    TuneEntry loaded;
    assert(t2.lookup("op_a", loaded) && loaded.winner_idx == 2 && loaded.winner_label == "fast");

    // Different hw_fingerprint invalidates automatically
    AutotunerV2 t3("deadbeefdeadbeef", mk1, path);
    assert(!t3.load() && t3.size() == 0);

    // Different model_key invalidates automatically
    AutotunerV2 t4(hw.fingerprint_hex(), "0000000000000000", path);
    assert(!t4.load() && t4.size() == 0);

    // Hysteresis test: -1% does NOT flip from baseline
    AutotunerV2 t5(hw.fingerprint_hex(), mk1, "");
    TuneEntry stay = t5.probe_and_store(
        "op_hyst", {"base", "noise"},
        std::vector<std::function<double()>>{[]() { return 100.0; }, []() { return 99.0; }},
        3, 0.02);
    assert(stay.winner_idx == 0);

    std::remove(path.c_str());
    std::printf("PASS test_v2_j2_core: repack=4096->4352 roundtrip OK, model_key=%s, autotune hysteresis & invalidation OK\n",
                mk1.c_str());
    return 0;
}
