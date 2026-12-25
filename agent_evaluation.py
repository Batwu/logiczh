"""Evidence for paired logical contrasts in ABSeeker rankings."""
import itertools
from collections import defaultdict


def ast_atoms(ast):
    if ast["op"] == "ATOM":
        return {ast["atom"]}
    return ast_atoms(ast["left"]) | ast_atoms(ast["right"])


def ast_truth(ast, values):
    op = ast["op"]
    if op == "ATOM":
        return values[ast["atom"]]
    left, right = ast_truth(ast["left"], values), ast_truth(ast["right"], values)
    if op == "AND":
        return left and right
    if op == "OR":
        return left or right
    if op == "DIFF":
        return left and not right
    raise ValueError(f"Unsupported AST operator: {op}")


def truth_mask(ast, atoms):
    return sum(1 << i for i in range(1 << len(atoms))
               if ast_truth(ast, {atom: bool(i & (1 << j)) for j, atom in enumerate(atoms)}))


def paired_mrr(relevant_rank, nonrelevant_rank):
    """FollowIR Eq. 1, algebraically simplified; positive = correct demotion."""
    if relevant_rank < 1 or nonrelevant_rank < 1:
        raise ValueError("p-MRR requires positive exact ranks")
    return (nonrelevant_rank - relevant_rank) / max(relevant_rank, nonrelevant_rank)


def logic_evidence(metadata, pairs, gold):
    by_atomset = defaultdict(list)
    for qid, m in metadata.items():
        variables = frozenset(ast_atoms(m["ast"]))
        if variables != frozenset(m["atom_ids"]):
            raise ValueError("AST/metadata atom mismatch")
        by_atomset[variables].append(qid)
    grouped = defaultdict(list)
    for i, pair in enumerate(pairs):
        grouped[pair["contrast_group_id"]].append((i, pair))
    evidence, pair_info = [], []
    for group_id, group_pairs in grouped.items():
        atoms = sorted(set().union(*(ast_atoms(metadata[p[key]]["ast"]) for _, p in group_pairs for key in ["query_a", "query_b"])))
        if len(atoms) > 3:
            raise ValueError("Unexpected >3-atom group")
        universe = (1 << (1 << len(atoms))) - 1
        support_queries = []
        for n in range(1, len(atoms) + 1):
            for subset in itertools.combinations(atoms, n):
                support_queries.extend(by_atomset.get(frozenset(subset), []))
        masks = {qid: truth_mask(metadata[qid]["ast"], atoms) for qid in support_queries}
        witness_by_doc = defaultdict(list)
        for qid in support_queries:
            for doc in gold[qid]:
                witness_by_doc[doc].append(qid)
        for index, pair in group_pairs:
            a, b = pair["query_a"], pair["query_b"]
            if set(pair["a_only_gold"]) != gold[a] - gold[b] or set(pair["b_only_gold"]) != gold[b] - gold[a]:
                raise ValueError("operator_pairs differs from qrels")
            info = {"pair_id": index, "contrast_group_id": group_id, "query_a": a, "query_b": b,
                    "template_a": metadata[a]["template_id"], "template_b": metadata[b]["template_id"],
                    "direction_control": pair["same_template_direction_control"],
                    "pair_depends_on_inferred_false": metadata[a]["gold_depends_on_inferred_false"] or metadata[b]["gold_depends_on_inferred_false"]}
            pair_info.append(info)
            for rel, non in [(a, b), (b, a)]:
                for doc in sorted(gold[rel] - gold[non]):
                    positive_witnesses = sorted(witness_by_doc[doc])
                    feasible, clean = universe, universe
                    for qid in positive_witnesses:
                        feasible &= masks[qid]
                        if not metadata[qid]["gold_depends_on_inferred_false"]:
                            clean &= masks[qid]
                    supported = feasible != 0 and feasible & masks[non] == 0
                    clean_supported = (not info["pair_depends_on_inferred_false"] and clean != 0 and clean & masks[non] == 0)
                    if feasible == 0:
                        status = "contradictory_positive_witnesses"
                    elif supported:
                        status = "nonrelevance_entailed_by_positive_witnesses"
                    elif feasible & (universe ^ masks[non]) == 0:
                        status = "target_relevance_entailed_but_qrel_missing"
                    else:
                        status = "nonrelevance_unknown"
                    evidence.append({**info, "corpus_id": doc, "relevant_query": rel, "nonrelevant_query": non,
                                     "witness_supported": supported, "clean_witness_supported": clean_supported,
                                     "support_status": status, "positive_witness_query_ids": positive_witnesses})
    return sorted(pair_info, key=lambda r: r["pair_id"]), evidence
