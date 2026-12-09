#!/usr/bin/env python3
"""Breadth-aware momentum bot for the pumpfun-replay 6-hour sprint.

Protocol agent-fun/replay/v2: the harness sends hello, then batch
messages (events, marks, fills, account) on stdin; the bot answers each
batch with one reply echoing its seq and carrying orders. A done message
ends the run. Every reply is deterministic: sorted iteration, no clock,
no randomness, standard library only.

Strategy, in one paragraph: the sprint window is short and the
guardrails ask for round trips on at least twenty distinct coins, so
breadth is a first-class goal next to profit. Tier A entries buy young
coins whose price is already climbing on broad buy flow (several
distinct buyers, buy-side SOL dominant, real reserves on the curve).
Tier B entries are smaller probes on weaker-but-real momentum, taken
only while the count of distinct coins traded is still below the
breadth target, and fresh mints always outrank re-entries. Exits are
quick: take-profit, stop-loss, a trailing give-back after a real run,
a sell-flow flip, a time stop, or a stale tape. Cash is the default.
"""

import json
import sys

LAMPORTS = 1_000_000_000

# ---- entry tuning (one slot is roughly 0.4 seconds) ----
# Tuned against the borrowed kit's dev replay: the first cut traded 296
# round trips and paid 0.87 SOL in fees for a -2.17 SOL result. Fees on
# this curve run about 2.5% a round trip before price impact, so the
# bot now trades far less: strong, broad, still-rising momentum only,
# a hard cap on total entries, and no re-entry into a mint whose last
# exit lost money.
MIN_AGE = 25            # slots after CreateEvent before a coin is buyable
MAX_AGE = 3000          # older than this the early move is gone
LOOKBACK = 300          # slots back for the momentum anchor price
MIN_HISTORY = 60        # fallback anchor distance for very young coins
RECENT = 60             # slots for the still-rising check
RECENT_MIN = 1.04       # price must still be climbing over RECENT slots
TIER_A_MOMENTUM = 1.45  # price / anchor needed for a full-size entry
TIER_B_MOMENTUM = 1.22  # weaker momentum allowed for breadth probes
MAX_MOMENTUM = 2.10     # above this the move is a blow-off; skip it
PEAK_PULLBACK = 0.94    # price must hold at least 94% of its window peak
FLOW_WINDOW = 300       # slots of trades counted for buy/sell flow
TIER_A_BUY_SOL = 1.50   # minimum buy-side SOL inside the flow window
TIER_B_BUY_SOL = 0.60
TIER_A_BUYERS = 6       # minimum distinct buyers inside the flow window
TIER_B_BUYERS = 4
TIER_A_BUY_SHARE = 0.72
TIER_B_BUY_SHARE = 0.65
MIN_REAL_SOL = 4.0      # real SOL reserves backing the curve
FRESH_TRADE_MAX = 100   # last trade must be this recent, in slots
TIER_A_SIZE = 0.18      # SOL per Tier A entry
TIER_B_SIZE = 0.05      # SOL per Tier B probe (guardrail floor is 0.01)
STRONG_SIZE = 0.25      # SOL when momentum and buyer breadth are both high
STRONG_MOMENTUM = 1.65
STRONG_BUYERS = 8
SELF_RESERVE_BPS = 300  # never take more than this share of real reserves
BREADTH_TARGET = 24     # distinct coins to trade; guardrail asks for 20
MAX_ENTRIES = 36        # hard cap on buys; fees punish churn
CASH_FLOOR = 0.4        # SOL kept back so fees never strand the account
REENTRY_COOLDOWN = 2400  # slots before a sold mint may be bought again

# ---- exit tuning ----
# Second dev-replay pass (-0.37 SOL over 47 round trips, 34% win rate):
# winners were being cut too early for a 34% hit rate to pay. The
# take-profit now sits higher and the trailing stop gives a running
# coin more room, so the few big moves can cover the many small losses.
TAKE_PROFIT = 1.70
STOP_LOSS = 0.88
TRAIL_ARM = 1.30        # trailing stop arms once price is 30% over entry
TRAIL_GIVEBACK = 0.92   # ...and fires on an 8% give-back from the peak
TIME_STOP = 2200        # slots; flat positions are cut here
TIME_STOP_GAIN = 1.06
FLIP_WINDOW = 200       # slots of flow checked for a sell-side flip
FLIP_RATIO = 1.6
FLIP_MIN_HOLD = 150
STALE_SLOTS = 1000      # no trades for this long: leave

BUY_SLIPPAGE_BPS = 300
SELL_SLIPPAGE_BPS = 500


def as_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def curve_price(quote_reserves, token_reserves):
    token = as_int(token_reserves)
    if token <= 0:
        return None
    return as_int(quote_reserves) / token


class Coin:
    __slots__ = ("mint", "born", "prices", "trades", "real_sol",
                 "last_trade", "complete")

    def __init__(self, mint, slot):
        self.mint = mint
        self.born = slot
        self.prices = []    # (slot, price), ascending, first point kept
        self.trades = []    # (slot, is_buy, sol_amount, user)
        self.real_sol = 0.0
        self.last_trade = slot
        self.complete = False

    def note_price(self, slot, price):
        if price is None or price <= 0:
            return
        if self.prices and self.prices[-1][0] == slot:
            self.prices[-1] = (slot, price)
        else:
            self.prices.append((slot, price))
        cutoff = slot - max(LOOKBACK, FLOW_WINDOW) - 60
        if len(self.prices) > 2:
            head = self.prices[0]
            self.prices = [head] + [p for p in self.prices[1:]
                                    if p[0] >= cutoff]

    def price_at(self, slot):
        best = None
        for s, p in self.prices:
            if s <= slot:
                best = p
            else:
                break
        return best

    def last_price(self):
        return self.prices[-1][1] if self.prices else None

    def peak_since(self, slot):
        vals = [p for s, p in self.prices if s >= slot]
        return max(vals) if vals else None

    def flow(self, now, window):
        buy_sol = 0.0
        sell_sol = 0.0
        buyers = set()
        for s, is_buy, sol, user in self.trades:
            if s < now - window:
                continue
            if is_buy:
                buy_sol += sol
                buyers.add(user)
            else:
                sell_sol += sol
        return buy_sol, sell_sol, buyers

    def prune(self, now):
        cutoff = now - max(FLOW_WINDOW, FLIP_WINDOW) - 60
        self.trades = [t for t in self.trades if t[0] >= cutoff]


class Bot:
    def __init__(self):
        self.caps = {}
        self.cash = 0
        self.coins = {}
        self.positions = {}     # mint -> (token_amount, cost_lamports)
        self.entry_slot = {}    # mint -> slot the position first appeared
        self.pending = {}       # client_id -> (mint, side)
        self.traded = set()     # mints ever bought (breadth accounting)
        self.last_exit = {}     # mint -> slot of the last sell decision
        self.exit_ratio = {}    # mint -> price/entry at the last sell
        self.entries = 0        # buys placed so far (churn cap)
        self.counter = 0

    # ---- harness plumbing ----
    def on_hello(self, msg):
        self.caps = msg.get("caps") or {}
        self.cash = as_int((msg.get("capital") or {}).get("lamports"))

    def next_id(self, tag):
        self.counter += 1
        return "%s-%d" % (tag, self.counter)

    def on_batch(self, msg):
        seq = msg.get("seq", 0)
        slot = as_int(msg.get("slot"))
        try:
            self.ingest(msg, slot)
            orders = self.decide(slot)
        except Exception:
            orders = []
        return {"type": "reply", "seq": seq, "orders": orders}

    def ingest(self, msg, slot):
        for fill in msg.get("fills") or []:
            self.pending.pop(fill.get("client_id"), None)
        account = msg.get("account") or {}
        self.cash = as_int(account.get("cash_lamports"), self.cash)
        held = {}
        for pos in account.get("positions") or []:
            held[pos.get("mint")] = (as_int(pos.get("token_amount")),
                                     as_int(pos.get("cost_lamports")))
        for mint in held:
            if mint not in self.positions:
                self.entry_slot[mint] = slot
        for mint in list(self.entry_slot):
            if mint not in held:
                del self.entry_slot[mint]
        self.positions = held

        for event in msg.get("events") or []:
            mint = event.get("mint")
            if not mint:
                continue
            ev_slot = as_int(event.get("slot"), slot)
            coin = self.coins.get(mint)
            if coin is None:
                coin = Coin(mint, ev_slot)
                self.coins[mint] = coin
            kind = event.get("event")
            if kind == "CreateEvent":
                coin.born = ev_slot
                coin.note_price(ev_slot, curve_price(
                    event.get("virtual_quote_reserves"),
                    event.get("virtual_token_reserves")))
            elif kind == "TradeEvent":
                coin.note_price(ev_slot, curve_price(
                    event.get("virtual_quote_reserves")
                    or event.get("virtual_sol_reserves"),
                    event.get("virtual_token_reserves")))
                coin.real_sol = as_int(
                    event.get("real_sol_reserves")) / LAMPORTS
                coin.last_trade = ev_slot
                coin.trades.append((
                    ev_slot, bool(event.get("is_buy")),
                    as_int(event.get("sol_amount")) / LAMPORTS,
                    event.get("user") or ""))
            elif kind == "CompleteEvent":
                coin.complete = True

        for mark in msg.get("marks") or []:
            coin = self.coins.get(mark.get("mint"))
            if coin is None:
                continue
            coin.note_price(as_int(mark.get("slot"), slot), curve_price(
                mark.get("virtual_quote_reserves"),
                mark.get("virtual_token_reserves")))
            coin.real_sol = as_int(
                mark.get("real_quote_reserves")) / LAMPORTS

        for coin in self.coins.values():
            coin.prune(slot)

    # ---- decisions ----
    def decide(self, slot):
        orders = []
        max_orders = as_int(self.caps.get("max_orders_per_batch"), 4) or 4
        pending_mints = {m for m, _s in self.pending.values()}
        # Only a pending sell blocks an exit. A pending buy for a mint
        # that already shows as a position must not strand the exit:
        # the fill and the position can land in the same batch, and a
        # stranded position rides the tape down with no way out.
        pending_sells = {m for m, s in self.pending.values() if s == "sell"}

        # Exits first: a freed position slot is worth more than a new buy.
        for mint in sorted(self.positions):
            if len(orders) >= max_orders:
                break
            if mint in pending_sells:
                continue
            token_amount, cost = self.positions[mint]
            if token_amount <= 0:
                continue
            coin = self.coins.get(mint)
            if coin is None or coin.complete:
                continue
            price = coin.last_price()
            if price is None:
                continue
            entry_price = cost / token_amount
            if entry_price <= 0:
                continue
            ratio = price / entry_price
            held_for = slot - self.entry_slot.get(mint, slot)
            peak = coin.peak_since(
                self.entry_slot.get(mint, slot)) or price
            buy_sol, sell_sol, _b = coin.flow(slot, FLIP_WINDOW)
            leave = (
                ratio >= TAKE_PROFIT
                or ratio <= STOP_LOSS
                or (peak >= entry_price * TRAIL_ARM
                    and price <= peak * TRAIL_GIVEBACK)
                or (held_for >= TIME_STOP and ratio < TIME_STOP_GAIN)
                or (sell_sol > buy_sol * FLIP_RATIO
                    and ratio < 1.04 and held_for >= FLIP_MIN_HOLD)
                or slot - coin.last_trade >= STALE_SLOTS
            )
            if leave:
                cid = self.next_id("sell")
                orders.append({
                    "side": "sell", "client_id": cid, "mint": mint,
                    "token_amount": str(token_amount),
                    "max_slippage_bps": SELL_SLIPPAGE_BPS,
                })
                self.pending[cid] = (mint, "sell")
                self.last_exit[mint] = slot
                self.exit_ratio[mint] = ratio
                pending_mints.add(mint)

        # Entries. Fresh mints outrank re-entries; Tier A outranks Tier B;
        # inside a tier, stronger momentum first, mint name breaks ties.
        max_positions = as_int(self.caps.get("max_open_positions"), 5) or 5
        open_count = len(self.positions) + sum(
            1 for _m, side in self.pending.values() if side == "buy")
        bps_cap = as_int(self.caps.get("max_order_bps_of_real_reserve"),
                         SELF_RESERVE_BPS)
        bps_cap = min(bps_cap or SELF_RESERVE_BPS, SELF_RESERVE_BPS)
        spendable = self.cash - int(CASH_FLOOR * LAMPORTS)
        need_breadth = len(self.traded) < BREADTH_TARGET

        candidates = []
        for mint in sorted(self.coins):
            if mint in self.positions or mint in pending_mints:
                continue
            coin = self.coins[mint]
            if coin.complete:
                continue
            age = slot - coin.born
            if age < MIN_AGE or age > MAX_AGE:
                continue
            if slot - coin.last_trade > FRESH_TRADE_MAX:
                continue
            exited = self.last_exit.get(mint)
            if exited is not None and slot - exited < REENTRY_COOLDOWN:
                continue
            if self.exit_ratio.get(mint, 1.0) < 1.0:
                continue  # last exit lost money; this mint is done
            price = coin.last_price()
            if price is None:
                continue
            anchor = coin.price_at(slot - LOOKBACK)
            if anchor is None:
                anchor = coin.price_at(slot - MIN_HISTORY)
            if anchor is None or anchor <= 0:
                continue
            momentum = price / anchor
            if momentum > MAX_MOMENTUM:
                continue
            recent_anchor = coin.price_at(slot - RECENT)
            if recent_anchor is None or recent_anchor <= 0:
                continue
            if price / recent_anchor < RECENT_MIN:
                continue  # the climb already stalled; buying late pays fees
            peak = coin.peak_since(slot - LOOKBACK) or price
            if price < peak * PEAK_PULLBACK:
                continue
            if coin.real_sol < MIN_REAL_SOL:
                continue
            buy_sol, sell_sol, buyers = coin.flow(slot, FLOW_WINDOW)
            total = buy_sol + sell_sol
            if total <= 0:
                continue
            share = buy_sol / total
            tier_a = (momentum >= TIER_A_MOMENTUM
                      and buy_sol >= TIER_A_BUY_SOL
                      and len(buyers) >= TIER_A_BUYERS
                      and share >= TIER_A_BUY_SHARE)
            tier_b = (need_breadth
                      and momentum >= TIER_B_MOMENTUM
                      and buy_sol >= TIER_B_BUY_SOL
                      and len(buyers) >= TIER_B_BUYERS
                      and share >= TIER_B_BUY_SHARE)
            if not tier_a and not tier_b:
                continue
            fresh = 0 if mint not in self.traded else 1
            tier = 0 if tier_a else 1
            candidates.append((tier, fresh, -momentum, mint, coin,
                               len(buyers), momentum))

        candidates.sort(key=lambda c: (c[0], c[1], c[2], c[3]))
        for tier, _fresh, _neg, mint, coin, n_buyers, momentum in candidates:
            if len(orders) >= max_orders or open_count >= max_positions:
                break
            if self.entries >= MAX_ENTRIES:
                break  # churn cap: every extra round trip pays ~2.5% fees
            if tier == 0 and momentum >= STRONG_MOMENTUM \
                    and n_buyers >= STRONG_BUYERS:
                size_sol = STRONG_SIZE
            elif tier == 0:
                size_sol = TIER_A_SIZE
            else:
                size_sol = TIER_B_SIZE
            size = int(size_sol * LAMPORTS)
            reserve_cap = int(coin.real_sol * LAMPORTS * bps_cap / 10000)
            size = min(size, reserve_cap)
            if size < 10_000_000 or size > spendable:
                continue  # under the 0.01 SOL round-trip floor, or no cash
            cid = self.next_id("buy")
            orders.append({
                "side": "buy", "client_id": cid, "mint": mint,
                "quote_lamports": str(size),
                "max_slippage_bps": BUY_SLIPPAGE_BPS,
            })
            self.pending[cid] = (mint, "buy")
            self.traded.add(mint)
            self.entries += 1
            spendable -= size
            open_count += 1
        return orders


def main():
    bot = Bot()
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type")
        if kind == "hello":
            bot.on_hello(msg)
        elif kind == "batch":
            reply = bot.on_batch(msg)
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
