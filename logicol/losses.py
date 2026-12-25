# Adapted from yanzhen4/LogiCoL @ c14edb2f772a7bddbbf0d8de493c705ed2675d80
import torch

def neg_inf(dtype):
    return torch.finfo(dtype).min

def small_val(dtype):
    return torch.finfo(dtype).tiny

def logsumexp(x, keep_mask=None, add_one=True, dim=1):
    if keep_mask is not None:
        x = x.masked_fill(~keep_mask, neg_inf(x.dtype))
    if add_one:
        zeros = torch.zeros(x.size(dim - 1), dtype=x.dtype, device=x.device).unsqueeze(
            dim
        )
        x = torch.cat([x, zeros], dim=dim)

    output = torch.logsumexp(x, dim=dim, keepdim=True)

    if keep_mask is not None:
        output = output.masked_fill(~torch.any(keep_mask, dim=dim, keepdim=True), 0)
    return output

def normalize_similarity(similarity_matrix):
    """
    Normalize a similarity matrix such that the most similar element per row is 1
    and the least similar element per row is 0 using min-max normalization.
    """
    min_values = similarity_matrix.min(dim=1, keepdim=True)[0]
    max_values = similarity_matrix.max(dim=1, keepdim=True)[0]
    normalized_matrix = (similarity_matrix - min_values) / (max_values - min_values + 1e-8)  # Avoid division by zero
    return normalized_matrix

def supercon_loss(doc_embeds, pos_mask, neg_mask, temperature = 0.1):
    """
    SuperCon Loss
    https://arxiv.org/abs/2004.11362

    Args:
        doc_embeds: [batch, embed_dim], document embeddings
        pos_mask: [batch, batch], mask indicating positive pairs
        temperature: float, scaling factor for the log probability smoothing
    """

    norm_embeds = doc_embeds / doc_embeds.norm(dim=1, keepdim=True)

    mat = torch.mm(norm_embeds, norm_embeds.t())

    mat = mat / temperature
    mat_max, _ = mat.max(dim=1, keepdim=True)

    mat = mat - mat_max.detach()

    denominator = logsumexp(
        mat, keep_mask=(pos_mask + neg_mask).bool(), add_one=False, dim=1
    )

    log_prob = mat - denominator

    mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1) / (
        pos_mask.sum(dim=1) + small_val(mat.dtype)
    )

    valid_mean_log_prob_pos = -mean_log_prob_pos

    low_pass_filter = valid_mean_log_prob_pos > 0
    valid_mean_log_prob_pos = valid_mean_log_prob_pos[low_pass_filter]

    if not valid_mean_log_prob_pos.numel():
        return doc_embeds.sum() * 0.0
    loss = valid_mean_log_prob_pos.mean()

    return loss

def exclusion_loss(embeddings, query_indices, document_indices, exclusion_relation_mask, scale=0.5, normalization=0, margin=0.2):
    """
    Exclusion loss: penalizes exclusion-related queries that attend to similar documents.
    Encourages high KL divergence between their document similarity distributions.
    """

    query_embeddings = embeddings[query_indices]
    document_embeddings = embeddings[document_indices]

    query_embeddings = query_embeddings / query_embeddings.norm(dim=1, keepdim=True)
    document_embeddings = document_embeddings / document_embeddings.norm(dim=1, keepdim=True)

    q1_indices, q2_indices = torch.where(exclusion_relation_mask == 1)
    q1_embeddings = query_embeddings[q1_indices]
    q2_embeddings = query_embeddings[q2_indices]

    sim_q1_d = torch.mm(q1_embeddings, document_embeddings.T)
    sim_q2_d = torch.mm(q2_embeddings, document_embeddings.T)

    if normalization == 1:
        sim_q1_d = normalize_similarity(sim_q1_d)
        sim_q2_d = normalize_similarity(sim_q2_d)
    else:
        sim_q1_d = torch.softmax(sim_q1_d, dim=1)
        sim_q2_d = torch.softmax(sim_q2_d, dim=1)

    sim_q1_d = torch.clamp(sim_q1_d, min=1e-8)
    sim_q2_d = torch.clamp(sim_q2_d, min=1e-8)

    kl_q1_q2 = (sim_q1_d * (torch.log(sim_q1_d) - torch.log(sim_q2_d))).sum(dim=1)
    kl_q2_q1 = (sim_q2_d * (torch.log(sim_q2_d) - torch.log(sim_q1_d))).sum(dim=1)
    sym_kl = 0.5 * (kl_q1_q2 + kl_q2_q1)

    constraints = torch.relu(margin - sym_kl)

    non_zero_mask_count = exclusion_relation_mask.sum().item()
    if non_zero_mask_count == 0:
        return torch.tensor(0.0, device=embeddings.device)

    return constraints.sum() * scale / non_zero_mask_count

def subset_loss_asymmetric(embeddings, query_indices, document_indices, subset_relation_mask, scale = 0.5, normalization = 0, margin = 0):
    """
    Subset loss
    """

    query_embeddings = embeddings[query_indices]
    document_embeddings = embeddings[document_indices]

    query_embeddings = query_embeddings / query_embeddings.norm(dim=1, keepdim=True)
    document_embeddings = document_embeddings / document_embeddings.norm(dim=1, keepdim=True)

    q1_indices, q2_indices = torch.where(subset_relation_mask == 1)

    q1_embeddings = query_embeddings[q1_indices]
    q2_embeddings = query_embeddings[q2_indices]

    sim_q1_d = torch.mm(q1_embeddings, document_embeddings.T)
    sim_q2_d = torch.mm(q2_embeddings, document_embeddings.T)

    if normalization == 1:
        sim_q1_d = normalize_similarity(sim_q1_d)
        sim_q2_d = normalize_similarity(sim_q2_d)
    else:
        sim_q1_d = (sim_q1_d + 1) / 2
        sim_q2_d = (sim_q2_d + 1) / 2

    sim_q1_d = torch.clamp(sim_q1_d, min=1e-8)
    sim_q2_d = torch.clamp(sim_q2_d, min=1e-8)

    constraints = torch.relu(torch.log(sim_q1_d) - torch.log(sim_q2_d) + margin)

    loss = constraints.mean(dim=1)

    non_zero_mask_count = subset_relation_mask.sum().item()

    if non_zero_mask_count == 0:
        return torch.tensor(0.0, device=embeddings.device)

    return loss.sum() * scale / non_zero_mask_count
