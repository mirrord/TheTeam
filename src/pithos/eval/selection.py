"""Select a stable, shared case set before starting any subject."""

from __future__ import annotations

import random
from collections import defaultdict
from itertools import islice
from typing import Iterable, Optional

from .models import TaskCase


def select_cases(
    cases: Iterable[TaskCase],
    *,
    seed: int,
    sample_size: Optional[int],
    limit: Optional[int],
) -> list[TaskCase]:
    if sample_size is None:
        selected = list(islice(cases, limit))
    else:
        # Reservoirs keep at most k candidates per stratum even for streamed data.
        k = min(sample_size, limit) if limit is not None else sample_size
        rng = random.Random(seed)
        groups: dict[str, list[TaskCase]] = defaultdict(list)
        seen: dict[str, int] = defaultdict(int)
        for case in cases:
            group = str(case.metadata.get("subject") or case.metadata.get("category", ""))
            pool = groups[group]
            seen[group] += 1
            if len(pool) < k:
                pool.append(case)
            else:
                index = rng.randrange(seen[group])
                if index < k:
                    pool[index] = case
        pools = list(groups.values())
        for pool in pools:
            rng.shuffle(pool)
        rng.shuffle(pools)
        selected = []
        while pools and len(selected) < k:
            for pool in pools:
                selected.append(pool.pop())
                if len(selected) == k:
                    break
            pools = [pool for pool in pools if pool]
    if not selected:
        raise ValueError("Dataset contains no usable cases")
    if len({case.case_id for case in selected if case.case_id}) != len(selected):
        raise ValueError("Case IDs must be nonempty and unique within each task")
    return selected
