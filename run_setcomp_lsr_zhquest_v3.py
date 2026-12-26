#!/usr/bin/env python3
"""Zero-shot Set-Comp LSR with BGE-M3 Sparse and frozen ZhQuest 3.4 annotations."""
import argparse
from importlib.metadata import version
import json
import logging
import time

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

from zhquest.data.dataset import load_dataset
from zhquest.methods.base import MethodInput, export_ranking
from zhquest.io import atomic_json, file_sha
from zhquest.methods.config import EXTENDED_CONFIG, ROOT, load_config
from zhquest.methods.resources import choose_device, resolve_model, load_m3
from zhquest.methods.encoding import top_indices
from zhquest.evaluation.evaluator import finish_run
from zhquest.methods.vectors import read_documents
from zhquest.methods.registry import SETCOMP, get_method
from zhquest.methods.retrieval.m3 import sparse_matrix
from zhquest.data.annotations import set_trees, terms
from zhquest.data.sampling import freeze_sample, select_queries
from summarize_zhquest_v3_base import checked_ranks


OUTPUT = ROOT / 'results/zhquest-3.4-setcomp-lsr-v3'
SYSTEM = get_method('setcomp-lsr').backbones[0]
TEMPLATE_SHAPES = {
    'Q2': ('AND', 'ATOM', 'ATOM'),
    'Q3': ('OR', 'ATOM', 'ATOM'),
    'Q4': ('DIFF', 'ATOM', 'ATOM'),
    'Q8': ('DIFF', ('OR', 'ATOM', 'ATOM'), 'ATOM'),
    'Q9': ('DIFF', 'ATOM', ('OR', 'ATOM', 'ATOM')),
}
LOG = logging.getLogger(__name__)


def tree_shape(tree):
    op = tree['op']
    if op == 'ATOM':
        return op
    return op, tree_shape(tree['left']), tree_shape(tree['right'])


def supported_queries(queries, metadata, trees):
    selected = []
    for query in queries:
        qid = query['id']
        template = metadata[qid]['template_id']
        expected = TEMPLATE_SHAPES.get(template)
        if expected is None:
            continue
        actual = tree_shape(trees[qid])
        if actual != expected:
            raise ValueError(f'{qid}: {template} expected tree shape {expected}, got {actual}')
        selected.append(query)
    return selected


def compose(tree, vectors, variant):
    op = tree['op']
    if op == 'ATOM':
        return vectors[tree['text']]
    if op == 'AND':
        raise ValueError('Intersection uses CPT scoring')
    left = compose(tree['left'], vectors, variant)
    right = compose(tree['right'], vectors, variant)
    if op == 'DIFF':
        if variant == 'alpha':
            return left - right
        # Keep right weights only where the positive side has no positive weight.
        right = right.tocoo()
        if not right.nnz:
            return left
        mask = ~np.isin(right.col, left.indices[left.data > 0])
        penalty = sparse.csr_matrix((right.data[mask], (right.row[mask], right.col[mask])), shape=left.shape)
        return left - penalty
    if op == 'OR':
        return left + right if variant == 'alpha' else left.maximum(right)
    raise ValueError(f'Unsupported operator: {op}')


def cpt_scores(left, right, square_root_docs, code_variant):
    # The dot product over all Cartesian pairs factors into two term-weighted sums.
    def factor(row):
        size = 15 if code_variant else 5
        order = np.lexsort((row.indices, -row.data))[:size]
        weights = row.data[order] if code_variant else np.sqrt(row.data[order])
        return square_root_docs[:, row.indices[order]] @ weights

    return factor(left) * factor(right)


def rank_and_export(output, name, scored, corpus_ids, data, k, smoke, audit):
    started = time.perf_counter()
    ranks, scores, queries = [], [], []
    for query, values, expected in scored:
        if smoke:
            np.testing.assert_allclose(values, expected, rtol=3e-5, atol=3e-6)
        order = top_indices(values, k)
        if smoke:
            np.testing.assert_array_equal(order, np.argsort(-values, kind='stable')[:k])
        ranks.append(order)
        scores.append(values[order])
        queries.append(query)
    if not queries:
        return
    folder = output / name
    folder.mkdir(parents=True, exist_ok=True)
    ranks, scores = np.stack(ranks), np.stack(scores).astype(np.float32)
    ids = [row['id'] for row in queries]
    path = folder / 'ranking.parquet'
    export_ranking(path, ranks, scores, corpus_ids, ids)
    np.testing.assert_array_equal(checked_ranks(path, ids, corpus_ids, k), ranks)
    np.testing.assert_array_equal(pq.read_table(path, columns=['score'])['score'].to_numpy(), scores.ravel())
    report = finish_run(folder, data, 'setcomp-lsr', ids, k, variant=name,
                             elapsed_seconds=time.perf_counter() - started)
    templates, summary = report['templates'], report['summary']
    atomic_json(folder / 'metrics.json', {**audit, 'variant': name, 'query_count': len(queries), 'templates': templates,
        'reference_queries_checked': len(queries) if smoke else 0, 'ranking_rows_verified': ranks.size, 'summary': summary})
    LOG.info('%s: verified %d ranked rows', name, ranks.size)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-template', type=int,
                        help=f'Sample this many queries per template ({", ".join(TEMPLATE_SHAPES)}) on the full corpus')
    parser.add_argument('--variants', nargs='+', choices=SETCOMP[:-1], default=SETCOMP[:-1])
    args = parser.parse_args(argv)
    if args.per_template is not None and args.per_template < 1:
        parser.error('--per-template must be positive')

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    config = load_config(EXTENDED_CONFIG)
    data = load_dataset(config, annotated=True)
    inputs = MethodInput.from_dataset(data, "setcomp-lsr")
    corpus, queries, metadata, dataset = inputs.corpus, inputs.queries, data.metadata, data.summary
    trees = set_trees(queries, inputs.annotations)
    selected = select_queries(supported_queries(queries, metadata, trees), metadata, args.per_template, config['seed'])
    output = OUTPUT / (f'smoke-{args.per_template}-per-template' if args.per_template else 'full')
    freeze_sample(output, data, selected, config['seed'], args.per_template)
    source = ROOT / config['output_dir']
    stored = json.loads((source / 'dataset.json').read_text())
    details = json.loads((source / SYSTEM / 'metrics.json').read_text())['details']
    path, lock = resolve_model(SYSTEM, config['models'][SYSTEM], offline=True)
    if (stored != dataset
            or details['model'] != lock or details['FlagEmbedding'] != version('FlagEmbedding')):
        raise ValueError('Incompatible Base dataset or model')
    device = choose_device(details['device'])
    model = load_m3(path, device, details['dtype'])
    vocab = len(model.tokenizer)
    docs, signature = read_documents(source, details, corpus, len(queries), vocab)
    texts = sorted({text for row in selected for text in terms(trees[row['id']])})
    encoded = model.encode_queries(texts, batch_size=details['batch_size'], max_length=details['max_length'],
                                  return_dense=False, return_sparse=True, return_colbert_vecs=False)
    rows = sparse_matrix(encoded['lexical_weights'], vocab)
    vectors = dict(zip(texts, (rows[i] for i in range(rows.shape[0])), strict=True))
    selected_trees = {row['id']: trees[row['id']] for row in selected}
    atomic_json(output / 'query_inputs.json', {'atom_text': 'text', 'queries': selected_trees})
    audit = {'source_base': SYSTEM, 'device': device, 'model': lock, 'dataset_sha256': dataset['dataset_sha256'],
             'document_cache_signature': signature,
             'atom_text': 'text', 'query_inputs_sha256': file_sha(output / 'query_inputs.json'),
             'reused_document_vectors': docs.shape[0], 'unique_atom_texts': len(texts), 'top_k': config['top_k']}
    union_and_difference = [q for q in selected if trees[q['id']]['op'] in ('OR', 'DIFF')]
    intersections = [q for q in selected if trees[q['id']]['op'] == 'AND']
    smoke = args.per_template is not None
    doc_ids = [row['id'] for row in corpus]
    docs_transposed = docs.T.tocsr()
    for name in ('alpha', 'beta'):
        if name not in args.variants:
            continue
        freeze_sample(output / name, data, union_and_difference, config['seed'], args.per_template)
        root_vectors = sparse.vstack([compose(trees[q['id']], vectors, name) for q in union_and_difference])

        def scored():
            for start in range(0, len(union_and_difference), 64):
                batch = union_and_difference[start:start + 64]
                vectors_batch = root_vectors[start:start + len(batch)]
                scores_batch = (vectors_batch @ docs_transposed).toarray()
                for i, query in enumerate(batch):
                    expected = None
                    if smoke:
                        a = vectors_batch[i]
                        expected = docs[:, a.indices].toarray().astype(np.float64) @ a.data
                    yield query, scores_batch[i], expected

        rank_and_export(output, name, scored(), doc_ids, data, config['top_k'], smoke, audit)
    sqrt_docs = docs.sqrt().tocsc()
    for name, code_variant in (('cpt-paper-q2', False), ('cpt-code-q2', True)):
        if name not in args.variants:
            continue
        freeze_sample(output / name, data, intersections, config['seed'], args.per_template)

        def scored_cpt():
            for query in intersections:
                tree = trees[query['id']]
                left, right = (vectors[tree[side]['text']] for side in ('left', 'right'))
                values = cpt_scores(left, right, sqrt_docs, code_variant)
                expected = explicit_cpt(left, right, sqrt_docs, code_variant) if smoke else None
                yield query, values, expected

        rank_and_export(output, name, scored_cpt(), doc_ids, data, config['top_k'], smoke, audit)
    return output


def explicit_cpt(left, right, square_root_docs, code_variant):
    """Independent direct Cartesian-pair sum for the smoke check."""
    def top(row):
        return sorted(zip(row.indices, row.data), key=lambda item: (-item[1], item[0]))[:15 if code_variant else 5]

    result = np.zeros(square_root_docs.shape[0], dtype=np.float64)
    for i, a in top(left):
        column = square_root_docs[:, i].toarray().ravel().astype(np.float64)
        for j, b in top(right):
            weight = float(a) * float(b)
            result += (weight if code_variant else np.sqrt(weight)) * column * square_root_docs[:, j].toarray().ravel()
    return result


if __name__ == '__main__':
    main()
