#pragma once
#include "dart.hpp"
#include <memory>
#include <mutex>

namespace storm_opp {

inline std::mutex& global_info_mtx() {
    static std::mutex m;
    return m;
}

struct OppBot {
    virtual ~OppBot() = default;
    virtual void init(const dart::GameInfo& gi) = 0;
    virtual dart::Action decide(const dart::Obs& o) = 0;
};

std::unique_ptr<OppBot> make_duet793();
std::unique_ptr<OppBot> make_live_v6();
std::unique_ptr<OppBot> make_astra507();
std::unique_ptr<OppBot> make_ref487();
std::unique_ptr<OppBot> make_astra_t();
std::unique_ptr<OppBot> make_astra11();
std::unique_ptr<OppBot> make_strong();
std::unique_ptr<OppBot> make_fable();
std::unique_ptr<OppBot> make_mid();

} // namespace storm_opp
