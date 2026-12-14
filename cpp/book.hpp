// Price-time priority limit order book for one instrument. Prices are integer ticks.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace fce {

enum Side : int { BUY = 0, SELL = 1 };

struct Fill { int64_t id; int px; int qty; };

class Book {
public:
    static constexpr int N = 4096;

    struct Order { int px, qty, side, prev, next, live_pos; bool mine, alive; };
    struct Level { int head = -1, tail = -1; int64_t qty = 0; };

    Book() : lv_{std::vector<Level>(N), std::vector<Level>(N)} {}

    void clear() {
        for (auto& s : lv_) std::fill(s.begin(), s.end(), Level{});
        pool_.clear(); free_.clear();
        live_[0].clear(); live_[1].clear(); my_fills.clear();
        bid_ = -1; ask_ = N;
    }

    int bid() const { return bid_; }
    int ask() const { return ask_; }
    bool two_sided() const { return bid_ >= 0 && ask_ < N; }
    double mid() const { return 0.5 * (bid_ + ask_); }
    int64_t depth(int side, int px) const { return lv_[side][px].qty; }
    size_t live(int side) const { return live_[side].size(); }
    int live_id(int side, size_t k) const { return live_[side][k]; }
    const Order& order(int id) const { return pool_[id]; }

    // Quantity resting ahead of an order at its own price.
    int64_t queue_ahead(int id) const {
        int64_t q = 0;
        for (int i = pool_[id].prev; i >= 0; i = pool_[i].prev) q += pool_[i].qty;
        return q;
    }

    // Takes liquidity up to a limit price. Returns the unfilled quantity.
    int take(int side, int qty, int limit, std::vector<Fill>* out = nullptr) {
        const int opp = 1 - side;
        while (qty > 0) {
            int px = side == BUY ? ask_ : bid_;
            if (side == BUY ? (px >= N || px > limit) : (px < 0 || px < limit)) break;
            int id = lv_[opp][px].head;
            Order& o = pool_[id];
            int f = std::min(qty, o.qty);
            qty -= f; o.qty -= f; lv_[opp][px].qty -= f;
            if (out) out->push_back({id, px, f});
            if (o.mine) my_fills.push_back({id, px, f});
            if (o.qty == 0) remove(id);
        }
        return qty;
    }

    int market(int side, int qty, std::vector<Fill>* out = nullptr) {
        return take(side, qty, side == BUY ? N : -1, out);
    }

    // Limit order: matches first, then rests at the back of the queue. Returns its id or -1.
    int limit(int side, int px, int qty, bool mine = false, std::vector<Fill>* out = nullptr) {
        if (px < 0 || px >= N) return -1;
        qty = take(side, qty, px, out);
        if (qty == 0) return -1;
        int id;
        if (free_.empty()) { id = (int)pool_.size(); pool_.push_back({}); }
        else { id = free_.back(); free_.pop_back(); }
        Level& l = lv_[side][px];
        pool_[id] = {px, qty, side, l.tail, -1, -1, mine, true};
        if (l.tail >= 0) pool_[l.tail].next = id; else l.head = id;
        l.tail = id; l.qty += qty;
        if (!mine) { pool_[id].live_pos = (int)live_[side].size(); live_[side].push_back(id); }
        if (side == BUY) bid_ = std::max(bid_, px); else ask_ = std::min(ask_, px);
        return id;
    }

    bool cancel(int id) {
        if (id < 0 || id >= (int)pool_.size() || !pool_[id].alive) return false;
        lv_[pool_[id].side][pool_[id].px].qty -= pool_[id].qty;
        remove(id);
        return true;
    }

    std::vector<Fill> my_fills;

private:
    void remove(int id) {
        Order& o = pool_[id];
        Level& l = lv_[o.side][o.px];
        if (o.prev >= 0) pool_[o.prev].next = o.next; else l.head = o.next;
        if (o.next >= 0) pool_[o.next].prev = o.prev; else l.tail = o.prev;
        if (o.live_pos >= 0) {
            auto& v = live_[o.side];
            int last = v.back();
            v[o.live_pos] = last; pool_[last].live_pos = o.live_pos; v.pop_back();
        }
        o.alive = false;
        // Ids of our own orders are never reused, so a stale id cannot hit someone else's order.
        if (!o.mine) free_.push_back(id);
        if (l.head < 0) {
            if (o.side == BUY) while (bid_ >= 0 && lv_[BUY][bid_].head < 0) --bid_;
            else while (ask_ < N && lv_[SELL][ask_].head < 0) ++ask_;
        }
    }

    std::vector<Level> lv_[2];
    std::vector<Order> pool_;
    std::vector<int> free_;
    std::vector<int> live_[2];
    int bid_ = -1, ask_ = N;
};

}  // namespace fce
