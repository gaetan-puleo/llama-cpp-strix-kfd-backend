#pragma once

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

// Immutable backend configuration parsed once from GGML_KFD_* env vars on first access.
// Preserves backward compatibility for all kept knobs while eliminating scattered getenv() calls.
struct KfdConfig {
    bool no_wmma            = false;
    bool no_fuse            = false;
    bool deterministic      = false;
    bool strict_barrier     = false;
    bool no_sched           = false;
    bool trace              = false;
    bool timing             = false;
    int  ts_target          = -1;
    int  ts_last            = -1;

    bool no_replay          = false;
    int  replay_slots       = 128;
    bool zipf_dump          = false;
    const char* zipf_dump_path = nullptr;

    int  c11_mode           = -1;    // -1=auto (autotune), 0=NO_C11, 1=C11
    unsigned c11_k4096_wg   = 40u;
    int  c11_slc            = 1;     // 0=ca, 1=dlc (default), 2=slc, 3=slc|dlc
    bool no_e3s             = false;

    bool no_moe_fused_q8    = false;
    bool no_mfq8_m          = false;
    bool no_mfq8_alias      = false;
    bool no_moe_grp4        = false;
    bool no_moe_up_fuse     = false;
    bool no_moe_dn_regw     = false;
    bool no_moe_panel64     = false;
    bool moe_splitgu        = true;
    unsigned moe_grp_n      = 20u;

    bool hc_pre_tt1         = false;
    bool no_hc_f16_elide    = false;
    bool no_hc_pair_rn      = false;
    bool no_hc_triple       = false;
    bool side_prefetch      = false;
    unsigned side_pf_mask   = 7u;
    unsigned side_pf_limit  = 64u;
    int side_sync           = 0;

    bool moe_bn128          = false;
    bool no_moe_bn128       = false;
    bool no_moe_regw        = false;

    bool no_q8_dc           = false;
    bool no_regw_q8         = false;
    bool no_dc_tail         = false;

    bool no_mega            = false;
    bool no_mega_moe        = false;
    bool no_mega_moe_router = false;

    bool no_gdn_nt          = false;
    bool no_prefill_gdn_l2  = false;
    bool no_gdn_pad_fuse    = false;
    bool no_router_512      = false;
    bool no_f62             = false;
    bool no_f71             = false;
    bool no_sparse_fa       = false;
    bool no_ssm_conv_fuse   = false;
    bool no_ssm_conv_bounce = false;
    bool no_ssm_phased      = false;
    bool no_mm_act_fuse     = false;
    bool no_smallk_fuse     = false;
    bool no_mm_concat_fuse  = false;
    bool no_mm_concat_m1    = false;
    bool no_cat_m1_ser      = false;
    bool no_concat3         = false;
    bool no_mm_conv_fuse    = false;
    bool no_conv_f55        = false;
    bool li_filter          = false;

    bool elem_dbg           = false;
    bool mfq8_dbg           = false;
    bool f62_dbg            = false;
    bool conv_f55_dbg       = false;
    bool zip_log            = false;
    bool c11_log            = false;

    const char* v2_prefill_hsaco = nullptr;

    static bool env_flag(const char* name) {
        return std::getenv(name) != nullptr;
    }
    static bool env_nonzero(const char* name) {
        const char* e = std::getenv(name);
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }
    static int env_int(const char* name, int def) {
        const char* e = std::getenv(name);
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : def;
    }

    static KfdConfig load() {
        KfdConfig c{};
        c.no_wmma            = env_flag("GGML_KFD_NO_WMMA");
        c.no_fuse            = env_flag("GGML_KFD_NO_FUSE");
        c.deterministic      = env_flag("GGML_KFD_DETERMINISTIC");
        c.strict_barrier     = env_flag("GGML_KFD_STRICT_BARRIER");
        c.no_sched           = env_flag("GGML_KFD_NO_SCHED");
        c.trace              = env_flag("GGML_KFD_TRACE");
        c.timing             = env_flag("GGML_KFD_TIMING");
        const char* ts_env   = std::getenv("GGML_KFD_TS");
        c.ts_target          = ts_env ? (std::atoi(ts_env) > 1 ? std::atoi(ts_env) : 4) : -1;
        const char* dash     = ts_env ? std::strchr(ts_env, '-') : nullptr;
        c.ts_last            = dash ? std::max(std::atoi(dash + 1), c.ts_target) : c.ts_target;

        c.no_replay          = env_flag("GGML_KFD_NO_REPLAY");
        c.replay_slots       = std::clamp(env_int("GGML_KFD_REPLAY_SLOTS", 128), 1, 256);
        c.zipf_dump_path     = std::getenv("GGML_KFD_ZIPF_DUMP");
        c.zipf_dump          = c.zipf_dump_path != nullptr;

        c.c11_mode           = env_flag("GGML_KFD_NO_C11") ? 0 : (env_flag("GGML_KFD_C11") ? 1 : -1);
        const int wg4096     = env_int("GGML_KFD_C11_K4096_WG", 40);
        c.c11_k4096_wg       = (wg4096 >= 8 && wg4096 <= 80) ? static_cast<unsigned>(wg4096) : 40u;
        const char* cs       = std::getenv("GGML_KFD_C11_SLC");
        c.c11_slc            = (cs && cs[0]) ? std::clamp(std::atoi(cs), 0, 3) : 1;
        c.no_e3s             = env_nonzero("GGML_KFD_NO_E3S");

        c.no_moe_fused_q8    = env_flag("GGML_KFD_NO_MOE_FUSED_Q8");
        c.no_mfq8_m          = env_flag("GGML_KFD_NO_MFQ8_M");
        c.no_mfq8_alias      = env_flag("GGML_KFD_NO_MFQ8_ALIAS");
        c.no_moe_grp4        = env_flag("GGML_KFD_NO_MOE_GRP4");
        c.no_moe_up_fuse     = env_flag("GGML_KFD_NO_MOE_UP_FUSE");
        c.no_moe_dn_regw     = env_flag("GGML_KFD_NO_MOE_DN_REGW");
        c.no_moe_panel64     = env_flag("GGML_KFD_NO_MOE_PANEL64");
        const char* ms       = std::getenv("GGML_KFD_MOE_SPLITGU");
        c.moe_splitgu        = !(ms && std::strcmp(ms, "0") == 0);
        const char* mgn      = std::getenv("GGML_KFD_MOE_GRP_N");
        const int mgn_v      = mgn ? std::atoi(mgn) : 0;
        c.moe_grp_n          = (mgn_v > 0) ? static_cast<unsigned>(mgn_v) : 20u;

        c.hc_pre_tt1         = env_flag("GGML_KFD_HC_PRE_TT1");
        c.no_hc_f16_elide    = env_flag("GGML_KFD_NO_HC_F16_ELIDE");
        c.no_hc_pair_rn      = env_flag("GGML_KFD_NO_HC_PAIR_RN");
        c.no_hc_triple       = env_flag("GGML_KFD_NO_HC_TRIPLE");
        c.side_prefetch      = env_nonzero("GGML_KFD_SIDE_PREFETCH");
        c.side_pf_mask       = static_cast<unsigned>(std::clamp(env_int("GGML_KFD_SIDE_PF_MASK", 7), 0, 7));
        c.side_pf_limit      = static_cast<unsigned>(std::clamp(env_int("GGML_KFD_SIDE_PF_LIMIT", 64), 1, 64));
        c.side_sync          = std::clamp(env_int("GGML_KFD_SIDE_SYNC", 0), 0, 3);

        c.moe_bn128          = env_flag("GGML_KFD_MOE_BN128");
        c.no_moe_bn128       = env_flag("GGML_KFD_NO_MOE_BN128");
        c.no_moe_regw        = env_flag("GGML_KFD_NO_MOE_REGW");

        c.no_q8_dc           = env_flag("GGML_KFD_NO_Q8_DC");
        c.no_regw_q8         = env_flag("GGML_KFD_NO_REGW_Q8");
        c.no_dc_tail         = env_flag("GGML_KFD_NO_DC_TAIL");

        c.no_mega            = env_flag("GGML_KFD_NO_MEGA");
        c.no_mega_moe        = env_flag("GGML_KFD_NO_MEGA_MOE");
        c.no_mega_moe_router = env_flag("GGML_KFD_MEGA_MOE_ROUTER_OFF");

        c.no_gdn_nt          = env_flag("GGML_KFD_NO_GDN_NT");
        c.no_prefill_gdn_l2  = env_flag("GGML_KFD_NO_PREFILL_GDN_L2");
        c.no_gdn_pad_fuse    = env_flag("GGML_KFD_NO_GDN_PAD_FUSE");
        c.no_router_512      = env_flag("GGML_KFD_NO_ROUTER_512");
        c.no_f62             = env_flag("GGML_KFD_NO_F62");
        c.no_f71             = env_flag("GGML_KFD_NO_F71");
        c.no_sparse_fa       = env_flag("GGML_KFD_NO_SPARSE_FA");
        c.no_ssm_conv_fuse   = env_flag("GGML_KFD_NO_SSM_CONV_FUSE");
        c.no_ssm_conv_bounce = env_flag("GGML_KFD_NO_SSM_CONV_BOUNCE");
        c.no_ssm_phased      = env_flag("GGML_KFD_NO_SSM_PHASED");
        c.no_mm_act_fuse     = env_flag("GGML_KFD_NO_MM_ACT_FUSE");
        c.no_smallk_fuse     = env_flag("GGML_KFD_NO_SMALLK_FUSE");
        c.no_mm_concat_fuse  = env_flag("GGML_KFD_NO_MM_CONCAT_FUSE");
        c.no_mm_concat_m1    = env_flag("GGML_KFD_NO_MM_CONCAT_M1");
        c.no_cat_m1_ser      = env_flag("GGML_KFD_NO_CAT_M1_SER");
        c.no_concat3         = env_flag("GGML_KFD_NO_CONCAT3");
        c.no_mm_conv_fuse    = env_flag("GGML_KFD_NO_MM_CONV_FUSE");
        c.no_conv_f55        = env_flag("GGML_KFD_NO_CONV_F55");
        c.li_filter          = env_nonzero("GGML_KFD_LI_FILTER");

        c.elem_dbg           = env_flag("GGML_KFD_ELEM_DBG");
        c.mfq8_dbg           = env_flag("GGML_KFD_MFQ8_DBG");
        c.f62_dbg            = env_flag("GGML_KFD_F62_DBG");
        c.conv_f55_dbg       = env_flag("GGML_KFD_CONV_F55_DBG");
        c.zip_log            = env_flag("GGML_KFD_ZIP_LOG");
        c.c11_log            = c.zip_log || env_flag("GGML_KFD_C11_LOG");

        c.v2_prefill_hsaco   = std::getenv("GGML_KFD_V2_PREFILL_HSACO");
        return c;
    }
};

inline const KfdConfig& kfd_config() {
    static const KfdConfig cfg = KfdConfig::load();
    return cfg;
}
