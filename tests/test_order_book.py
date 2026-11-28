"""Order-level book: FIFO priority, O(1) cancel, best price maintenance, random comparison with a level book."""

from __future__ import annotations

import numpy as np
import pytest

from lob_research.order_book import OrderBook


def test_price_time_priority():
    book = OrderBook()
    book.add(1, is_bid=False, price=1001, size=2.0)
    book.add(2, is_bid=False, price=1001, size=3.0)
    book.add(3, is_bid=False, price=1000, size=1.0)  # better price, arrives last
    assert book.best_ask() == 1000
    fills = book.execute(is_bid_side=False, size=4.0)  # a buy market order takes asks
    assert fills == [(3, 1.0), (1, 2.0), (2, 1.0)]  # best price first, then first in line
    assert book.queue(False, 1001) == [2] and book.size_at(False, 1001) == 2.0
    assert book.best_ask() == 1001


def test_cancel_in_the_middle_keeps_order_of_others():
    book = OrderBook()
    for oid in (10, 11, 12):
        book.add(oid, is_bid=True, price=500, size=1.0)
    book.cancel(11)
    assert book.queue(True, 500) == [10, 12]
    assert book.size_at(True, 500) == 2.0


def test_partial_cancel_keeps_queue_position():
    book = OrderBook()
    book.add(1, True, 500, 5.0)
    book.add(2, True, 500, 1.0)
    book.reduce(1, 4.0)
    assert book.queue(True, 500) == [1, 2] and book.size_at(True, 500) == 2.0


def test_best_moves_when_level_empties():
    book = OrderBook()
    book.add(1, True, 500, 1.0)
    book.add(2, True, 498, 1.0)
    book.cancel(1)
    assert book.best_bid() == 498
    book.cancel(2)
    assert book.best_bid() is None


def test_duplicate_id_rejected():
    book = OrderBook()
    book.add(1, True, 500, 1.0)
    with pytest.raises(ValueError):
        book.add(1, False, 501, 1.0)


def test_random_messages_match_a_simple_level_book():
    """Aggregate the order book by price and compare with sizes tracked independently."""
    rng = np.random.default_rng(0)
    book, live, levels = OrderBook(), {}, ({}, {})
    next_id = 0
    for _ in range(20_000):
        action = rng.random()
        if action < 0.5 or not live:
            is_bid = bool(rng.random() < 0.5)
            price = int(rng.integers(990, 1000)) if is_bid else int(rng.integers(1000, 1010))
            size = float(rng.integers(1, 10))
            book.add(next_id, is_bid, price, size)
            live[next_id] = (is_bid, price, size)
            levels[is_bid][price] = levels[is_bid].get(price, 0.0) + size
            next_id += 1
        else:
            oid = int(rng.choice(list(live)))
            is_bid, price, size = live.pop(oid)
            book.cancel(oid)
            levels[is_bid][price] -= size
        for side in (False, True):
            nonzero = {p: s for p, s in levels[side].items() if s > 1e-9}
            expected_best = (max(nonzero) if side else min(nonzero)) if nonzero else None
            assert book.best[side] == expected_best
    for side in (False, True):
        for price, size in levels[side].items():
            assert book.size_at(side, price) == pytest.approx(size)
