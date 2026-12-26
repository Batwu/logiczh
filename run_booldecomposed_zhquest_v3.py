#!/usr/bin/env python3
"""BoolDecomposed with annotated set operations and ZhQuest 3.4 Base embeddings."""
import argparse
import logging
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import logic_composition as logic
import run_experiment as base
import run_itlr_zhquest_v3 as itlr_runner
from zhquest.evaluation.rankings import RANKING_SCHEMA, query_state
from zhquest.data.annotations import set_trees
from zhquest.data.dataset import load_dataset
from zhquest.data.sampling import freeze_sample, select_queries


OUTPUT = base.ROOT / 'results/zhquest-3.4-booldecomposed-annotated-v1'
SYSTEMS = ('bge-large', 'bge-m3-dense')
LOG = logging.getLogger(__name__)


def build_masks(similarities, atom_k):
    masks = {}
    for term, scores in similarities.items():
        mask = np.zeros(len(scores), dtype=bool)
        mask[base.top_indices(scores, atom_k)] = True
        masks[term] = mask
    return masks


def reference_candidates(tree, similarities, candidates):
    """Reference implementation with dictionaries and set membership, used by smoke runs."""
    op = tree['op']
    if op == 'ATOM':
        text = tree['text']
        return {i: float(similarities[text][i]) for i in candidates[text]}
    left = reference_candidates(tree['left'], similarities, candidates)
    right = reference_candidates(tree['right'], similarities, candidates)
    if op == 'AND':
        return {i: left[i] + right[i] for i in left.keys() & right.keys()}
    if op == 'OR':
        return {i: max(left[i], right[i]) if i in left and i in right else left.get(i, right.get(i))
                for i in left.keys() | right.keys()}
    return {i: left[i] - reference_score(tree['right'], similarities, i) for i in left.keys() - right.keys()}


def reference_score(node, similarities, document):
    op = node['op']
    if op == 'ATOM':
        return float(similarities[node['text']][document])
    left = reference_score(node['left'], similarities, document)
    right = reference_score(node['right'], similarities, document)
    if op == 'AND':
        return left + right
    if op == 'OR':
        return max(left, right)
    return left - right


def rank_candidates(eligible, scores, k):
    candidates = np.flatnonzero(eligible)
    return candidates[base.top_indices(scores[candidates], k)]


def export_and_verify(path, query_ids, doc_ids, ranks, scores):
    def expected_rows():
        for qid, rank, score in zip(query_ids, ranks, scores, strict=True):
            for position, (doc, value) in enumerate(zip(rank, score, strict=True), 1):
                yield qid, doc_ids[doc], position, float(value), 'default'

    tmp = path.with_name(path.name + '.partial')
    with pq.ParquetWriter(tmp, RANKING_SCHEMA, compression='zstd') as writer:
        for start in range(0, len(query_ids), 32):
            end = min(start + 32, len(query_ids))
            rows = [(query_ids[i], doc_ids[doc], j, float(score), 'default') for i in range(start, end)
                    for j, (doc, score) in enumerate(zip(ranks[i], scores[i], strict=True), 1)]
            if rows:
                writer.write_table(pa.table(dict(zip(RANKING_SCHEMA.names, zip(*rows), strict=True)), schema=RANKING_SCHEMA))
    expected = expected_rows()
    count = 0
    for batch in pq.ParquetFile(tmp).iter_batches():
        for row in zip(*(column.to_pylist() for column in batch.columns), strict=True):
            if row != next(expected, None):
                raise ValueError(f'{path}: ranking export differs at row {count + 1}')
            count += 1
    if next(expected, None) is not None:
        raise ValueError(f'{path}: incomplete ranking export')
    tmp.replace(path)
    return count


def score_queries(trees, similarities, selected, doc_ids, k, smoke):
    atom_k = min(2 * k, len(doc_ids))
    masks = build_masks(similarities, atom_k)
    if smoke:
        reference_atoms = {term: set(np.argsort(-row, kind='stable')[:atom_k]) for term, row in similarities.items()}
        for term, ids in reference_atoms.items():
            np.testing.assert_array_equal(np.flatnonzero(masks[term]), sorted(ids))
    ranks, top_scores, diagnostics = [], [], []
    for query in selected:
        qid = query['id']
        tree = trees[qid]
        eligible, scores = logic.compose(tree, similarities, masks)
        order = rank_candidates(eligible, scores, k)
        if smoke:
            ref = reference_candidates(tree, similarities, reference_atoms)
            np.testing.assert_array_equal(np.flatnonzero(eligible), sorted(ref))
            np.testing.assert_allclose(scores[eligible], [ref[i] for i in sorted(ref)], rtol=0, atol=3e-7)
            sorted_ids = sorted(ref, key=lambda i: (-float(scores[i]), i))[:k]
            np.testing.assert_array_equal(order, sorted_ids)
        ranks.append(order)
        top_scores.append(scores[order])
        row = {'query_id': qid, 'eligible_candidates': int(eligible.sum()), 'returned_count': len(order),
               'removed_by_difference': 0, 'removed_ids': [], 'difference_changes_order': False}
        if tree['op'] == 'DIFF':
            before, left_scores = logic.compose(tree['left'], similarities, masks)
            removed = np.flatnonzero(before & ~eligible)
            row.update(removed_by_difference=len(removed),
                       removed_ids=[doc_ids[i] for i in removed],
                       difference_changes_order=not np.array_equal(rank_candidates(eligible, left_scores, k), order))
        diagnostics.append(row)
    return ranks, top_scores, diagnostics


def evaluate_removals(diagnostics, gold):
    for row in diagnostics:
        row['gold_removed_by_difference'] = sum(doc in gold[row['query_id']] for doc in row.pop('removed_ids'))


def run(system, trees, corpus, queries, selected, data, output, smoke):
    dataset = data.summary
    folder = output / system
    folder.mkdir(parents=True, exist_ok=True)
    source = itlr_runner.find_base(system)
    spec = base.load_config(itlr_runner.EXTENDED_CONFIG)['models'][system]
    path, lock = base.resolve_model(system, spec, offline=True)
    config, details, documents, doc_signature = itlr_runner.open_base(system, corpus, queries, dataset, source, lock)
    doc_ids = [row['id'] for row in corpus]
    query_ids = [row['id'] for row in selected]
    texts = sorted({text for qid in query_ids for text in logic.leaves(trees[qid])})
    started = time.perf_counter()
    vectors, atom_source = itlr_runner.atom_vectors(system, texts, path, config, details, doc_signature)
    if vectors.shape != (len(texts), documents.shape[1]) or not np.isfinite(vectors).all():
        raise ValueError(f'{system}: invalid atom vectors')
    LOG.info('%s: %d document vectors reused from %s, %d atom texts (%s)',
             system, len(documents), details['device'], len(texts), atom_source)
    all_scores = np.empty((len(texts), len(documents)), dtype=np.float32)
    for start in range(0, len(texts), 64):
        rows = all_scores[start:start + 64]
        rows[:] = vectors[start:start + len(rows)] @ documents.T
    k = config['top_k']
    ranks, scores, diagnostics = score_queries(trees, dict(zip(texts, all_scores)), selected, doc_ids, k, smoke)
    evaluate_removals(diagnostics, data.labels.positive)
    base.write_csv(folder / 'candidate_diagnostics.csv', diagnostics)
    verified_rows = export_and_verify(folder / 'ranking.parquet', query_ids, doc_ids, ranks, scores)
    states = [query_state(row['query_id'], row['returned_count'], eligible_candidates=row['eligible_candidates'],
                          removed_by_difference=row['removed_by_difference'],
                          gold_removed_by_difference=row['gold_removed_by_difference']) for row in diagnostics]
    summary = base.finish_run(folder, data, 'booldecomposed', query_ids, k, variant=system, states=states,
                              elapsed_seconds=time.perf_counter() - started)['summary']
    base.atomic_json(folder / 'metrics.json', {'system': system, 'method': 'BoolDecomposed annotated decomposition',
        'source_base': str(source.relative_to(base.ROOT)), 'base_device': details['device'],
        'document_encoding_signature': doc_signature, 'dataset_sha256': dataset['dataset_sha256'],
        'reused_document_vectors': len(documents), 'atom_source': atom_source, 'unique_atom_texts': len(texts),
        'query_count': len(selected), 'top_k': k, 'atom_depth': min(2 * k, len(doc_ids)),
        'difference_policy': 'hard difference then subtract the unmasked dense score of the excluded expression',
        'reference_queries_checked': len(selected) if smoke else 0, 'ranking_rows_verified': verified_rows,
        'underfilled_queries': sum(len(row) < k for row in ranks), 'empty_queries': sum(len(row) == 0 for row in ranks),
        'elapsed_seconds': time.perf_counter() - started, 'summary': summary})
    LOG.info('%s: verified %d exported Top-%d rows', system, verified_rows, k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--systems', nargs='+', choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument('--per-template', type=int, help='Validate a small query sample on all documents')
    args = parser.parse_args()
    if args.per_template is not None and args.per_template < 1:
        parser.error('--per-template must be positive')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    config = base.load_config(base.DEFAULT_CONFIG)
    data = load_dataset(config, annotated=True)
    selected = select_queries(data.queries, data.metadata, args.per_template, config['seed'])
    trees = set_trees(selected, data.annotations)
    output = OUTPUT / (f'smoke-{args.per_template}-per-template' if args.per_template else 'full')
    freeze_sample(output, data, selected, config['seed'], args.per_template)
    base.atomic_json(output / 'query_inputs.json', {'atom_text': 'text', 'queries': trees})
    for system in dict.fromkeys(args.systems):
        run(system, trees, data.corpus, data.queries, selected, data, output, args.per_template is not None)


if __name__ == '__main__':
    main()
