#!/usr/bin/env python3
"""Recursive LAO with dynamic high-order document features on ZhQuest 3.4."""
import argparse
from collections import defaultdict
from importlib.metadata import version
import json
import logging
from pathlib import Path
import resource
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

from zhquest.evaluation.rankings import query_state
from zhquest.data.dataset import load_dataset
from zhquest.methods.base import MethodInput, export_ranking
from zhquest.io import atomic_json, digest, file_sha
from zhquest.methods.config import EXTENDED_CONFIG, ROOT, load_config
from zhquest.methods.resources import choose_device, resolve_model, load_m3
from zhquest.methods.encoding import top_indices
from zhquest.evaluation.evaluator import finish_run
from zhquest.evaluation.reports import write_csv
from zhquest.methods.retrieval.m3 import sparse_matrix
from zhquest.data.annotations import set_trees, terms
from zhquest.data.sampling import freeze_sample, select_queries
from zhquest.methods.vectors import read_documents
from zhquest.methods.registry import get_method
from summarize_zhquest_v3_base import checked_ranks


SYSTEM = get_method("setcomp-lsr").backbones[0]
OUTPUT = ROOT / 'results/zhquest-3.4-recursive-lao-v1'
LOG = logging.getLogger(__name__)


def compile_query(tree, atoms):
    op = tree['op']
    if op == 'ATOM':
        return atoms[tree['text']]
    left = compile_query(tree['left'], atoms)
    right = compile_query(tree['right'], atoms)
    if op == 'AND':
        result = defaultdict(float)
        for left_key, a in left.items():
            for right_key, b in right.items():
                result[tuple(sorted(left_key + right_key))] += a * b
    elif op == 'OR':
        result = {key: max(left.get(key, 0), right.get(key, 0)) for key in left.keys() | right.keys()}
    elif op == 'DIFF':
        result = {key: -weight for key, weight in right.items() if key not in left}
        result.update(left)
    else:
        raise ValueError(f'Unsupported Recursive LAO operator: {op}')
    return {key: weight for key, weight in result.items() if weight != 0}


def dynamic_scores(query, documents):
    """Intersect CSC columns on demand and accumulate scores over the full corpus."""
    scores = np.zeros(documents.shape[0], dtype=np.float64)
    columns = {i: documents[:, i] for i in sorted({i for key in query for i in key})}
    for key, weight in sorted(query.items()):
        feature = columns[key[0]]
        for i in key[1:]:
            feature = feature.multiply(columns[i])
            if not feature.nnz:
                break
        values = np.sqrt(feature.data) if len(key) > 1 else feature.data
        scores[feature.indices] += weight * values
    return scores


def reference_scores(query, documents):
    """Independent dense calculation for the smoke run."""
    scores = np.zeros(documents.shape[0], dtype=np.float64)
    indices = sorted({i for key in query for i in key})
    columns = dict(zip(indices, documents[:, indices].toarray().T, strict=True))
    for key, weight in sorted(query.items()):
        product = np.prod([columns[i] for i in key], axis=0)
        scores += weight * (np.sqrt(product) if len(key) > 1 else product)
    return scores


def document_index(source, details, corpus, query_count, vocab, dataset):
    doc_ids = [row['id'] for row in corpus]
    signature = details['document_cache_signature']
    manifest = {'dataset_sha256': dataset['dataset_sha256'], 'source_signature': signature,
                'model': details['model'], 'document_ids': doc_ids, 'shape': [len(doc_ids), vocab]}
    folder = OUTPUT / 'index' / digest(manifest)
    path, metadata_path = folder / 'documents.csc.npz', folder / 'manifest.json'
    reused = path.is_file() and metadata_path.is_file()
    if reused:
        stored = json.loads(metadata_path.read_text())
        if stored != {**manifest, 'index_sha256': file_sha(path)}:
            raise ValueError(f'Incompatible Recursive LAO index at {folder}')
        documents = sparse.load_npz(path)
    else:
        rows, verified_signature = read_documents(source, details, corpus, query_count, vocab)
        if verified_signature != signature:
            raise ValueError('BGE-M3 Sparse cache signature changed')
        documents = rows.astype(np.float64).tocsc()
        folder.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=folder, suffix='.npz', delete=False) as tmp:
            temporary_path = Path(tmp.name)
        try:
            sparse.save_npz(temporary_path, documents)
            temporary_path.replace(path)
            atomic_json(metadata_path, {**manifest, 'index_sha256': file_sha(path)})
        finally:
            temporary_path.unlink(missing_ok=True)
    if (documents.format != 'csc' or list(documents.shape) != manifest['shape']
            or documents.dtype != np.float64 or not documents.has_canonical_format
            or not np.isfinite(documents.data).all() or (documents.data < 0).any()):
        raise ValueError(f'Invalid CSC document matrix at {path}')
    LOG.info('%s CSC index for %d existing document vectors', 'Reused' if reused else 'Built', len(doc_ids))
    return documents, reused, signature


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-template', type=int, help='Smoke test this many queries per template on the full corpus')
    args = parser.parse_args(argv)
    if args.per_template is not None and args.per_template < 1:
        parser.error('--per-template must be positive')

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    config = load_config(EXTENDED_CONFIG)
    data = load_dataset(config, annotated=True)
    inputs = MethodInput.from_dataset(data, "setcomp-lsr")
    corpus, queries, metadata, dataset = inputs.corpus, inputs.queries, data.metadata, data.summary
    selected = select_queries(queries, metadata, args.per_template, config['seed'])
    selected_ids = [query['id'] for query in selected]
    trees = set_trees(selected, inputs.annotations)
    smoke = args.per_template is not None
    output = OUTPUT / (f'smoke-{args.per_template}-per-template' if smoke else 'full')
    freeze_sample(output, data, selected, config['seed'], args.per_template)
    source = ROOT / config['output_dir']
    stored = json.loads((source / 'dataset.json').read_text())
    details = json.loads((source / SYSTEM / 'metrics.json').read_text())['details']
    model_path, lock = resolve_model(SYSTEM, config['models'][SYSTEM], offline=True)
    if (stored != dataset
            or details['model'] != lock or details['FlagEmbedding'] != version('FlagEmbedding')
            or details['mode'] != 'sparse' or details['query_count'] != len(queries)
            or details['document_count'] != len(corpus)):
        raise ValueError('Incompatible BGE-M3 Sparse dataset or model')
    device = choose_device(details['device'])
    model = load_m3(model_path, device, details['dtype'])
    vocab = len(model.tokenizer)
    started = perf_counter()
    documents, index_reused, signature = document_index(source, details, corpus, len(queries), vocab, dataset)
    index_seconds = perf_counter() - started
    texts = sorted({text for tree in trees.values() for text in terms(tree)})
    started = perf_counter()
    encoded = model.encode_queries(texts, batch_size=details['batch_size'], max_length=details['max_length'],
                                  return_dense=False, return_sparse=True, return_colbert_vecs=False)
    rows = sparse_matrix(encoded['lexical_weights'], vocab)
    if not np.isfinite(rows.data).all() or (rows.data < 0).any():
        raise ValueError('Invalid BGE-M3 Sparse query weights')
    atoms = {text: {(int(i),): float(w) for i, w in zip(row.indices, row.data, strict=True) if w != 0}
             for text, row in zip(texts, rows, strict=True)}
    encoding_seconds = perf_counter() - started

    k = config['top_k']
    ranks, scores, timings = [], [], []
    for number, qid in enumerate(selected_ids, start=1):
        started = perf_counter()
        query = compile_query(trees[qid], atoms)
        compiled = perf_counter()
        values = dynamic_scores(query, documents)
        order = top_indices(values, k)
        timings.append({'query_id': qid, 'template_id': metadata[qid]['template_id'],
                        **{f'degree_{n}_features': sum(len(key) == n for key in query) for n in (1, 2, 3)},
                        'compile_seconds': compiled - started, 'retrieval_seconds': perf_counter() - compiled})
        if smoke:
            expected = reference_scores(query, documents)
            np.testing.assert_allclose(values, expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(order, np.argsort(-expected, kind='stable')[:k])
        ranks.append(order)
        scores.append(values[order])
        if smoke or number % 100 == 0:
            LOG.info('Scored %d/%d queries over the full corpus', number, len(selected_ids))

    atomic_json(output / 'query_inputs.json', {'atom_text': 'text', 'queries': trees})
    doc_ids = [row['id'] for row in corpus]
    ranks, scores = np.stack(ranks), np.stack(scores).astype(np.float32)
    ranking_path = output / 'ranking.parquet'
    export_ranking(ranking_path, ranks, scores, doc_ids, selected_ids)
    np.testing.assert_array_equal(checked_ranks(ranking_path, selected_ids, doc_ids, k), ranks)
    np.testing.assert_array_equal(pq.read_table(ranking_path, columns=['score'])['score'].to_numpy(), scores.ravel())
    write_csv(output / 'timings.csv', timings)
    states = [query_state(row['query_id'], k, elapsed_seconds=row['compile_seconds'] + row['retrieval_seconds'])
              for row in timings]
    summary = finish_run(output, data, 'setcomp-lsr', selected_ids, k, variant='recursive-lao',
                              states=states)['summary']
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    atomic_json(output / 'metrics.json', {
        'method': 'recursive-lao', 'document_feature': 'sqrt_product_for_degree_ge_2',
        'dataset_sha256': dataset['dataset_sha256'],
        'query_inputs_sha256': file_sha(output / 'query_inputs.json'), 'model': lock, 'device': device,
        'document_cache_signature': signature, 'reused_document_vectors': len(doc_ids), 'reused_csc_index': index_reused,
        'query_count': len(selected), 'unique_atom_texts': len(texts), 'top_k': k, 'ranking_rows_verified': ranks.size,
        'reference_queries_checked': len(selected) if smoke else 0, 'index_seconds': index_seconds,
        'query_encoding_seconds': encoding_seconds, 'peak_rss_bytes': peak_rss if sys.platform == 'darwin' else peak_rss * 1024,
        'summary': summary,
    })
    LOG.info('Verified %d ranked rows in %s', ranks.size, output)
    return output


if __name__ == '__main__':
    main()
