"""Paired rank change for explicitly judged transitions."""


def paired_mrr(relevant_rank, nonrelevant_rank):
    """FollowIR Eq. 1, algebraically simplified; positive = correct demotion."""
    if relevant_rank < 1 or nonrelevant_rank < 1:
        raise ValueError("p-MRR requires positive exact ranks")
    return (nonrelevant_rank - relevant_rank) / max(relevant_rank, nonrelevant_rank)
