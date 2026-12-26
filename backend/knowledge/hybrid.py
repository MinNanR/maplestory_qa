def rrf_fuse(
    ranked_lists: list[list[tuple[str, float]]],
    *,
    weights: list[float] | None = None,
    k: int = 60,
    top_k: int | None = None
) -> list[tuple[str, float]]:
    if weights is not None:
        if len(weights) != len(ranked_lists):
            raise ValueError("weights length must equal to ranked_lists")
    else:
        weights = [1.0] * len(ranked_lists)
    if k <= 0:
        raise ValueError("k must be positive")
    if top_k is not None and top_k <= 0:
        return []

    scores: dict[str, float] = {}
    for ranked, w in zip(ranked_lists, weights):
        seen: set[str] = set()
        rank = 0
        for cid, _ in ranked:
            if cid in seen:
                continue
            seen.add(cid)
            rank += 1
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)

    rrf_rank = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return rrf_rank[:top_k]
