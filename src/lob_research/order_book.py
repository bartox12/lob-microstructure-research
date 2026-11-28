"""Order-level (L3) limit order book: every resting order is tracked individually.

Exchanges such as NASDAQ (ITCH, LOBSTER data) publish each order with an id,
so a book can be rebuilt order by order. Binance only publishes total size per
price, so this structure is tested on synthetic messages, not on the project's data.

Structures and their cost:
    orders: dict  order id -> Order                      find any order in O(1)
    levels: dict  price tick -> {order id: None}          one FIFO queue per price
            (a dict keeps insertion order, so it is a queue with O(1) delete)
    level_size: dict price tick -> total size              O(1) depth at a price
    best price per side: max/min over non-empty levels, recomputed only when the
            best level empties (a heap would make this O(log n); levels are few)

Operations: add O(1), cancel/reduce O(1), execute against the front of the queue O(1)
per order filled. Prices are integer ticks to avoid float comparison bugs.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Order:
    order_id: int
    is_bid: bool
    price: int  # in ticks
    size: float


class OrderBook:
    def __init__(self) -> None:
        self.orders: dict[int, Order] = {}
        self.levels: tuple[dict[int, dict[int, None]], dict[int, dict[int, None]]] = ({}, {})  # (asks, bids)
        self.level_size: tuple[dict[int, float], dict[int, float]] = ({}, {})
        self.best: list[int | None] = [None, None]  # [best ask, best bid]

    # --- queries -------------------------------------------------------------
    def best_bid(self) -> int | None:
        return self.best[1]

    def best_ask(self) -> int | None:
        return self.best[0]

    def size_at(self, is_bid: bool, price: int) -> float:
        return self.level_size[is_bid].get(price, 0.0)

    def queue(self, is_bid: bool, price: int) -> list[int]:
        """Order ids at a price, first in line first."""
        return list(self.levels[is_bid].get(price, {}))

    # --- updates -------------------------------------------------------------
    def add(self, order_id: int, is_bid: bool, price: int, size: float) -> None:
        if order_id in self.orders:
            raise ValueError(f"duplicate order id {order_id}")
        self.orders[order_id] = Order(order_id, is_bid, price, size)
        self.levels[is_bid].setdefault(price, {})[order_id] = None  # joins the back of the queue
        self.level_size[is_bid][price] = self.level_size[is_bid].get(price, 0.0) + size
        best = self.best[is_bid]
        if best is None or (price > best if is_bid else price < best):
            self.best[is_bid] = price

    def reduce(self, order_id: int, size: float) -> None:
        """Partial cancel or partial fill: the order keeps its place in the queue."""
        order = self.orders[order_id]
        if size >= order.size:
            self.cancel(order_id)
            return
        order.size -= size
        self.level_size[order.is_bid][order.price] -= size

    def cancel(self, order_id: int) -> None:
        """Remove an order entirely, in O(1) thanks to the id map."""
        order = self.orders.pop(order_id)
        side, price = order.is_bid, order.price
        queue = self.levels[side][price]
        del queue[order_id]
        self.level_size[side][price] -= order.size
        if not queue:
            del self.levels[side][price]
            del self.level_size[side][price]
            if self.best[side] == price:
                prices = self.levels[side]
                self.best[side] = (max(prices) if side else min(prices)) if prices else None

    def execute(self, is_bid_side: bool, size: float) -> list[tuple[int, float]]:
        """A market order hits `size` on one side; fills go to the front of the best queue first.

        Returns (order id, filled size) for every resting order that traded.
        """
        fills = []
        while size > 1e-12 and self.best[is_bid_side] is not None:
            price = self.best[is_bid_side]
            first_id = next(iter(self.levels[is_bid_side][price]))
            order = self.orders[first_id]
            filled = min(size, order.size)
            fills.append((first_id, filled))
            self.reduce(first_id, filled)
            size -= filled
        return fills
