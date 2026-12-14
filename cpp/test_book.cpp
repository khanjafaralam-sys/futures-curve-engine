// Matching engine tests: known cases, then random orders checked against a slow simple book.
#include "book.hpp"
#include <cstdio>
#include <cstdlib>
#include <list>
#include <map>
#include <random>
using namespace fce;
#define CHECK(x) do { if (!(x)) { std::printf("FAILED line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

struct Slow {                                  // obvious but slow reference implementation
    struct O { int tag, qty; };
    std::map<int, std::list<O>> s[2];
    int take(int side, int q, int lim, std::vector<std::pair<int,int>>& f) {
        auto& opp = s[1 - side];
        while (q > 0 && !opp.empty()) {
            auto it = side == BUY ? opp.begin() : std::prev(opp.end());
            if (side == BUY ? it->first > lim : it->first < lim) break;
            O& o = it->second.front(); int x = std::min(q, o.qty);
            f.push_back({o.tag, x}); q -= x; o.qty -= x;
            if (!o.qty) it->second.pop_front();
            if (it->second.empty()) opp.erase(it);
        }
        return q;
    }
};

int main() {
    Book b; b.clear();
    int a = b.limit(SELL, 101, 5), c = b.limit(SELL, 101, 7);
    b.limit(SELL, 102, 10); b.limit(BUY, 99, 4);
    CHECK(b.bid() == 99 && b.ask() == 101 && b.queue_ahead(c) == 5);
    std::vector<Fill> f;
    CHECK(b.market(BUY, 6, &f) == 0);
    CHECK(f.size() == 2 && f[0].id == a && f[0].qty == 5 && f[1].id == c && f[1].qty == 1);   // time priority
    f.clear();
    CHECK(b.limit(BUY, 101, 10, false, &f) >= 0);                                              // crosses, then rests
    CHECK(f.size() == 1 && f[0].qty == 6 && b.bid() == 101 && b.depth(BUY, 101) == 4 && b.ask() == 102);
    CHECK(b.market(SELL, 1000) == 1000 - 8);                                                   // sweeps the side
    CHECK(b.bid() == -1);

    std::mt19937_64 r(42); b.clear(); Slow s; std::map<int, int> tag; std::map<int, int> back; int next = 0;
    long long matched = 0;
    for (int i = 0; i < 400000; ++i) {
        uint64_t x = r(); int side = x & 1, q = 1 + (x >> 8) % 20, px = 2040 + (int)((x >> 16) % 17);
        std::vector<Fill> ff; std::vector<std::pair<int,int>> sf;
        int op = (x >> 4) % 10;
        if (op < 6) {
            int left = s.take(side, q, px, sf);
            int id = b.limit(side, px, q, false, &ff);
            CHECK((id >= 0) == (left > 0));
            for (auto& z : ff) matched += z.qty;
            CHECK(ff.size() == sf.size());
            for (size_t j = 0; j < ff.size(); ++j) CHECK(tag[ff[j].id] == sf[j].first && ff[j].qty == sf[j].second);
            if (id >= 0) { s.s[side][px].push_back({next, left}); tag[id] = next++; }
            continue;
        }
        if (op < 8) {
            int l1 = s.take(side, q, side == BUY ? 1 << 30 : -1, sf), l2 = b.market(side, q, &ff);
            CHECK(l1 == l2 && ff.size() == sf.size());
            for (size_t j = 0; j < ff.size(); ++j) CHECK(tag[ff[j].id] == sf[j].first && ff[j].qty == sf[j].second);
        } else if (b.live(side)) {
            int id = b.live_id(side, (x >> 24) % b.live(side)), p = b.order(id).px, t = tag[id];
            CHECK(b.cancel(id)); CHECK(!b.cancel(id));
            auto& l = s.s[side][p]; l.remove_if([&](auto& o) { return o.tag == t; });
            if (l.empty()) s.s[side].erase(p);
        }
        CHECK(b.bid() == (s.s[BUY].empty() ? -1 : s.s[BUY].rbegin()->first));
        CHECK(b.ask() == (s.s[SELL].empty() ? Book::N : s.s[SELL].begin()->first));
    }
    std::printf("order book: all checks passed, %lld lots matched against the reference book\n", matched);
}
