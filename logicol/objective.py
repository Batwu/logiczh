"""Qwen encoding and LogiCoL group objective, in rank-major [q,d,...] order."""
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
import torch.nn.functional as F

from .data import relations
from .losses import supercon_loss, subset_loss_asymmetric, exclusion_loss


def query_prefix(instruction):
    return f"Instruct: {instruction}\nQuery:" if instruction else ""


def inputs(groups, corpus, rng, instruction, *, return_ids=False):
    prefix = query_prefix(instruction)
    sampled = []
    texts = []
    for group in groups:
        for row in group.rows:
            query = prefix + row["nl_query"]
            doc_id = rng.choice(row["documents"])
            sampled.append(doc_id)
            texts.extend([query, corpus[doc_id]])
    return (texts, sampled) if return_ids else texts


def pool(hidden, mask):
    # Last non-pad token, including for right-padded input.
    positions = torch.arange(mask.size(1), device=mask.device)
    last = (positions * mask).amax(dim=1)
    vec = hidden[torch.arange(mask.size(0), device=mask.device), last]
    return F.normalize(vec.float(), dim=-1)


def encode(model, tokens):
    hidden = model(**tokens, use_cache=False, return_dict=True).last_hidden_state
    return pool(hidden, tokens["attention_mask"])


def gather(local, sizes):
    if len(sizes) == 1:
        return local
    padded = F.pad(local, (0, 0, 0, max(sizes) - len(local)))
    # Backward sums contributions on the originating rank; data parallelism
    # averages parameter gradients. No extra world-size divisor.
    shards = dist_nn.all_gather(padded.contiguous())
    return torch.cat([v[:n] for v, n in zip(shards, sizes)])


def masks(batch, device, sampled_by_rank=None):
    n = sum(len(g.rows) for shard in batch for g in shard)
    subset = torch.zeros(n, n)
    exclusion = torch.zeros_like(subset)
    offset = 0
    for shard in batch:
        for group in shard:
            for i, j, sub, exc in relations(group):
                subset[offset+i, offset+j] = sub
                exclusion[offset+i, offset+j] = exc
            offset += len(group.rows)
    pos = torch.zeros(2*n, 2*n)
    # Official subset-positive propagation. Each query has one sampled document.
    pos[::2, 1::2] = subset.T + torch.eye(n)
    if sampled_by_rank is not None:
        # Match upstream flip_false_negative_full within each rank's collated batch.
        # Union with propagated positives, including repeated document positions.
        offset = 0
        for shard, doc_ids in zip(batch, sampled_by_rank, strict=True):
            rows = [r for group in shard for r in group.rows]
            if len(doc_ids) != len(rows):
                raise ValueError("Expected exactly one sampled ID per query")
            for i, row in enumerate(rows):
                gold = set(row["documents"])
                if doc_ids[i] not in gold:
                    raise ValueError("Sampled document does not match query order")
                for j, doc_id in enumerate(doc_ids):
                    if doc_id in gold:
                        pos[2*(offset+i), 2*(offset+j)+1] = 1
            offset += len(rows)
    neg = torch.zeros_like(pos)
    neg[:, 1::2] = 1 - pos[:, 1::2]
    neg.fill_diagonal_(0)
    return tuple(x.to(device) for x in (pos, neg, subset, exclusion))


def objective(local, batch, subset_weight=0.2, exclusion_weight=0.1, *, sampled_ids=None, temperature=0.1):
    sizes = [2*sum(len(g.rows) for g in shard) for shard in batch]
    vectors = gather(local.float(), sizes)
    sampled_by_rank = None
    if sampled_ids is not None:
        sampled_by_rank = [sampled_ids]
        if len(batch) > 1:
            sampled_by_rank = [None] * len(batch)
            dist.all_gather_object(sampled_by_rank, sampled_ids)
    pos, neg, subset, exclusion = masks(batch, vectors.device, sampled_by_rank)
    q = torch.arange(0, len(vectors), 2, device=vectors.device)
    sup = supercon_loss(vectors, pos, neg, temperature=temperature)
    sub = subset_loss_asymmetric(vectors, q, q+1, subset, scale=0.5, margin=0.2)
    exc = exclusion_loss(vectors, q, q+1, exclusion, scale=0.5, margin=0.1)
    loss = sup + subset_weight * sub + exclusion_weight * exc
    return loss, torch.stack([loss, sup, sub, exc]).detach()
