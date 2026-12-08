"""A deterministic global plan of unique batches, partitioned across ranks."""
from __future__ import annotations

import math
import random


def single_pass_plan(capacities, weights, *, world, batch, batches_per_rank, seed):
    """Return per-rank corpus schedules and per-corpus ordered row lists.

    Allocate fixed corpus quotas before training. Insufficient supply raises
    instead of changing the mixture or recycling an exhausted corpus.
    """
    if min(world, batch, batches_per_rank) < 1:
        raise ValueError('Positive world, batch and schedule length required')
    if not capacities or len(capacities) != len(weights):
        raise ValueError('Corpus capacities and weights must match')
    if any(n < 0 for n in capacities) or any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError('Nonnegative capacities and positive finite weights required')
    count = world * batches_per_rank
    exact = [count * w / sum(weights) for w in weights]
    quotas = [math.floor(n) for n in exact]
    for i in sorted(range(len(weights)), key=lambda i: (-(exact[i] - quotas[i]), i))[:count - sum(quotas)]:
        quotas[i] += 1
    for i, (n, q) in enumerate(zip(capacities, quotas)):
        if n < q * batch:
            raise ValueError(f'Corpus {i}: need {q * batch} distinct packs, have {n}; reuse forbidden')
    rng = random.Random(seed)
    order = [i for i, q in enumerate(quotas) for _ in range(q)]
    rng.shuffle(order)
    rows = [rng.sample(range(n), q * batch) for n, q in zip(capacities, quotas)]
    cursors = [0] * len(weights)
    schedules = [[] for _ in range(world)]
    docs = [[[] for _ in weights] for _ in range(world)]
    for position, corpus in enumerate(order):
        rank = position % world
        start = cursors[corpus]
        docs[rank][corpus].extend(rows[corpus][start:start + batch])
        schedules[rank].append(corpus)
        cursors[corpus] += batch
    return schedules, docs, quotas
