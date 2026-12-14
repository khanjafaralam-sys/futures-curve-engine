// Monte Carlo execution of a three-leg butterfly on three correlated limit order books.
//
// Each book gets random limit orders, market orders and cancellations. A hidden efficient
// price, correlated across legs, tilts that flow, so books trend toward it. That is what
// creates adverse selection: resting orders fill more often just before the price moves away.
#include "book.hpp"
#include <chrono>
#include <cmath>
#include <random>

#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

using namespace fce;

struct Flow {
    double limit_rate;    // limit orders per second per side at the best price
    double decay;         // arrival rate at distance d is limit_rate * d^-decay
    double market_rate;   // market orders per second per side
    double cancel_rate;   // cancellations per resting order per second
    double mean_size;     // average order size in lots
    double tilt;          // how strongly flow leans toward the efficient price
    double vol;           // efficient price volatility, ticks per sqrt(second)
    double corr;          // correlation of the efficient prices (one common factor)
};

namespace {

constexpr int DEPTH = 10;
constexpr double GRID = 0.1;   // seconds between efficient price updates

struct Market {
    Book book[3];
    double eff[3];
    double ladder[DEPTH + 1], ladder_sum = 0;
    double now = 0, next_grid = GRID;
    long long events = 0;
    Flow f;
    std::mt19937_64 rng;
    std::normal_distribution<double> gauss{0, 1};

    double u() { return (rng() >> 11) * 0x1.0p-53; }
    int size() { return 1 + (int)(-std::log(1 - u()) * (f.mean_size - 0.5)); }

    void init(const Flow& flow, uint64_t seed) {
        f = flow; rng.seed(seed); now = 0; next_grid = GRID; ladder_sum = 0; gauss.reset();
        for (int d = 1; d <= DEPTH; ++d) { ladder[d] = std::pow(d, -f.decay); ladder_sum += ladder[d]; }
        for (int k = 0; k < 3; ++k) {
            Book& b = book[k]; b.clear();
            int c = Book::N / 2;
            eff[k] = c + 0.5;
            for (int d = 1; d <= DEPTH; ++d) {
                int n = std::max(1, (int)std::lround(f.limit_rate * ladder[d] / f.cancel_rate));
                for (int i = 0; i < n; ++i) { b.limit(BUY, c + 1 - d, size()); b.limit(SELL, c + d, size()); }
            }
        }
    }

    double gap(int k) const { return std::clamp(eff[k] - book[k].mid(), -3.0, 3.0); }

    // Advances to time `until`, or returns early (true) when one of our orders is filled.
    bool run(double until) {
        while (true) {
            double up[3], dn[3], rate[3], tot = 0;
            for (int k = 0; k < 3; ++k) {
                up[k] = std::exp(f.tilt * gap(k)); dn[k] = 1 / up[k];
                rate[k] = f.limit_rate * ladder_sum * (up[k] + dn[k]) + f.market_rate * (up[k] + dn[k])
                        + f.cancel_rate * (book[k].live(BUY) * dn[k] + book[k].live(SELL) * up[k]);
                tot += rate[k];
            }
            double t = now - std::log(1 - u()) / tot;
            double stop = std::min(next_grid, until);
            if (t >= stop) {                    // rates are memoryless, so redraw after the stop
                now = stop;
                if (stop == next_grid) {
                    double z = gauss(rng), s = f.vol * std::sqrt(GRID);
                    for (int k = 0; k < 3; ++k)
                        eff[k] += s * (std::sqrt(f.corr) * z + std::sqrt(1 - f.corr) * gauss(rng));
                    next_grid += GRID;
                }
                if (now >= until) return false;
                continue;
            }
            now = t; ++events;
            double r = u() * tot; int k = 0;
            while (k < 2 && r >= rate[k]) r -= rate[k++];
            step(k, up[k], dn[k], rate[k]);
            if (!book[k].my_fills.empty()) return true;
        }
    }

    void step(int k, double up, double dn, double rate) {
        Book& b = book[k];
        double r = u() * rate;
        double lim = f.limit_rate * ladder_sum;
        if (r < lim * (up + dn)) {
            int side = r < lim * up ? BUY : SELL;
            double x = u() * ladder_sum; int d = 1;
            while (d < DEPTH && x >= ladder[d]) x -= ladder[d++];
            int ref = side == BUY ? (b.ask() < Book::N ? b.ask() : b.bid() + 1)
                                  : (b.bid() >= 0 ? b.bid() : b.ask() - 1);
            b.limit(side, side == BUY ? ref - d : ref + d, size());
            return;
        }
        r -= lim * (up + dn);
        if (r < f.market_rate * (up + dn)) {
            b.market(r < f.market_rate * up ? BUY : SELL, size());
        } else {
            r -= f.market_rate * (up + dn);
            int side = r < f.cancel_rate * b.live(BUY) * dn ? BUY : SELL;
            if (b.live(side)) b.cancel(b.live_id(side, std::min<size_t>(b.live(side) - 1, (size_t)(u() * b.live(side)))));
        }
        // Ambient flow must never leave a side empty.
        if (b.bid() < 0) b.limit(BUY, b.ask() - 1, size());
        if (b.ask() >= Book::N) b.limit(SELL, b.bid() + 1, size());
    }
};

}  // namespace

// policy: 0 cross every leg now; 1 rest the belly and hedge each fill by crossing the wings;
//         2 rest every leg. Whatever is left at `timeout` crosses.
// side[k] is +1 buy or -1 sell. tick_bp[k] is one tick of leg k per lot, in bp of total belly risk.
// out: [n_sims x 4] cost in bp vs arrival mid, passive share, seconds to finish, worst unhedged share
API long long fce_simulate(int n_sims, uint64_t seed, const Flow* flow, int policy, const int* side,
                           const int* qty, const double* tick_bp, const double* lot_risk,
                           double timeout, double* out) {
    long long events = 0;
    Market m;
    std::vector<Fill> fills;
    for (int s = 0; s < n_sims; ++s) {
        m.init(*flow, seed + 1000003ULL * s);
        m.run(20.0);                                     // warm-up to forget the starting book
        double t0 = m.now, mid[3], cost = 0, worst = 0;
        int done[3] = {0, 0, 0}, id[3] = {-1, -1, -1}, rested = 0, total = qty[0] + qty[1] + qty[2];
        for (int k = 0; k < 3; ++k) mid[k] = m.book[k].mid();
        double belly_risk = qty[1] * lot_risk[1];

        auto book_fill = [&](int k, int px, int q) {
            cost += side[k] * (px - mid[k]) * q * tick_bp[k];
            done[k] += q;
        };
        auto cross = [&](int k, int q) {
            if (q <= 0) return;
            fills.clear();
            int left = m.book[k].market(side[k] > 0 ? BUY : SELL, q, &fills);
            for (auto& x : fills) book_fill(k, x.px, x.qty);
            if (left > 0) {                              // book exhausted: charge the last level
                int px = fills.empty() ? (int)std::lround(mid[k]) : fills.back().px;
                book_fill(k, px, left);
            }
        };
        auto exposure = [&] {                            // net risk of what has filled so far
            double e = 0;
            for (int k = 0; k < 3; ++k) e += side[k] * done[k] * lot_risk[k];
            double full = 0;
            for (int k = 0; k < 3; ++k) full += side[k] * qty[k] * lot_risk[k];
            worst = std::max(worst, std::abs(e - full * done[1] / qty[1]) / belly_risk);
        };
        auto rest = [&](int k) {
            Book& b = m.book[k];
            int sd = side[k] > 0 ? BUY : SELL;
            id[k] = b.limit(sd, sd == BUY ? b.bid() : b.ask(), qty[k] - done[k], true);
        };

        if (policy == 0) {
            for (int k = 0; k < 3; ++k) cross(k, qty[k]);
        } else {
            if (policy == 1) rest(1); else for (int k = 0; k < 3; ++k) rest(k);
            while (m.now - t0 < timeout && (done[0] < qty[0] || done[1] < qty[1] || done[2] < qty[2])) {
                if (!m.run(std::min(t0 + timeout, m.now + 1.0))) {
                    // Once a second: follow the market if our price is no longer the best.
                    for (int k = 0; k < 3; ++k) {
                        if (id[k] < 0 || done[k] >= qty[k]) continue;
                        Book& b = m.book[k];
                        int best = side[k] > 0 ? b.bid() : b.ask();
                        if (b.order(id[k]).px != best) { b.cancel(id[k]); rest(k); }
                    }
                    continue;
                }
                for (int k = 0; k < 3; ++k) {
                    auto mine = m.book[k].my_fills;
                    m.book[k].my_fills.clear();
                    for (auto& x : mine) { book_fill(k, x.px, x.qty); rested += x.qty; }
                }
                exposure();
                if (policy == 1)
                    for (int k : {0, 2}) cross(k, (int)std::lround((double)qty[k] * done[1] / qty[1]) - done[k]);
            }
            for (int k = 0; k < 3; ++k) {
                if (id[k] >= 0 && done[k] < qty[k]) m.book[k].cancel(id[k]);
                cross(k, qty[k] - done[k]);
            }
        }
        double* o = out + 4 * s;
        o[0] = cost; o[1] = (double)rested / total; o[2] = m.now - t0; o[3] = worst;
        events += m.events; m.events = 0;
    }
    return events;
}

// Runs one market and reports: rms distance of mid from the efficient price, mean spread,
// mean depth at the best price, mid volatility per sqrt(second).
API void fce_market_stats(uint64_t seed, const Flow* flow, double seconds, double* out) {
    Market m; m.init(*flow, seed); m.run(20.0);
    double se = 0, sp = 0, dep = 0, dv = 0; int n = 0;
    double last = m.book[1].mid();
    for (double t = m.now + 1; n < (int)seconds; t += 1, ++n) {
        m.run(t);
        Book& b = m.book[1];
        se += std::pow(b.mid() - m.eff[1], 2); sp += b.ask() - b.bid();
        dep += b.depth(BUY, b.bid());
        if (n % 30 == 29) { dv += std::pow(b.mid() - last, 2); last = b.mid(); }
    }
    out[0] = std::sqrt(se / n); out[1] = sp / n; out[2] = dep / n; out[3] = std::sqrt(dv / (n / 30 * 30));
}

// Raw matching speed: operations per second on a random mix of limits, cancels and markets.
API double fce_benchmark(int n) {
    Book b; b.clear(); std::mt19937_64 r(1);
    for (int i = 0; i < 2000; ++i) b.limit(i & 1, (i & 1) ? 2049 + (int)(r() % 10) : 2048 - (int)(r() % 10), 5);
    auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) {
        uint64_t x = r(); int side = x & 1;
        switch ((x >> 1) % 10) {
            case 0: b.market(side, 1 + (x >> 8) % 8); break;
            case 1: case 2: case 3: case 4:
                if (b.live(side) > 200) { b.cancel(b.live_id(side, (x >> 8) % b.live(side))); break; }
                [[fallthrough]];
            default: b.limit(side, side ? 2049 + (int)((x >> 8) % 10) : 2048 - (int)((x >> 8) % 10), 1 + (x >> 16) % 9);
        }
    }
    return n / std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}
