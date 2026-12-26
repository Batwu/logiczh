#!/usr/bin/env python3
"""ITLR with annotated decomposition and frozen ZhQuest 3.4 Base documents."""
import argparse
import logging
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq

import itlr
from zhquest.data.annotations import atoms
from zhquest.data.dataset import load_dataset
from zhquest.methods.base import MethodInput, export_ranking
from zhquest.io import atomic_json
from zhquest.methods.config import DEFAULT_CONFIG, EXTENDED_CONFIG, ROOT, load_config
from zhquest.methods.resources import resolve_model
from zhquest.methods.encoding import top_indices
from zhquest.evaluation.evaluator import finish_run
from zhquest.data.sampling import freeze_sample, select_queries
from summarize_zhquest_v3_base import checked_ranks

from zhquest.methods.vectors import atom_vectors, find_base, open_base
from zhquest.methods.registry import get_method

OUTPUT = ROOT / 'results/zhquest-3.4-itlr-annotated-v1'


def make_plans(queries, annotations):
    plans = []
    for query in queries:
        qid = query['id']
        original = annotations[qid]
        tree = itlr.from_canonical(original)
        formula = itlr.formula(tree)
        if itlr.parse_formula(formula) != tree:
            raise ValueError(f"Inconsistent ITLR plan for {qid}")
        plans.append({'query_id': qid, 'query_text': query['text'], 'atoms': dict(atoms(original)),
                      'ast': original, 'tree': tree, 'formula': formula})
    return plans


def reference_scores(node, similarities):
    """Independently evaluate the source AST, including original NOT scopes."""
    op = node['op']
    if op == 'ATOM':
        return similarities[node['atom']]
    if op == 'NOT':
        return 1.0 - reference_scores(node['arg'], similarities)
    left = reference_scores(node['left'], similarities)
    right = reference_scores(node['right'], similarities)
    return left * right if op == 'AND' else left + right


def run(system, plan, atom_texts, corpus, queries, selected, data, source, spec, output, smoke):
    dataset = data.summary
    folder = output / system
    folder.mkdir(parents=True, exist_ok=True)
    path, lock = resolve_model(system, spec, offline=True)
    config, details, documents, encoding_signature = open_base(system, corpus, queries, dataset, source, lock)
    texts = sorted(set(atom_texts.values()))
    log = logging.getLogger(__name__)
    log.info('%s: reusing %d Base documents from %s with %d distinct atom texts',
             system, len(documents), source, len(texts))
    started = time.perf_counter()
    vectors, atom_source = atom_vectors(system, texts, path, config, details, encoding_signature)
    if vectors.shape != (len(texts), documents.shape[1]) or not np.isfinite(vectors).all():
        raise ValueError(f'{system}: invalid atom vectors')
    k = config['top_k']
    doc_ids = [row['id'] for row in corpus]
    query_ids = [row['id'] for row in selected]
    ranks = np.empty((len(selected), k), dtype=np.int32)
    scores = np.empty((len(selected), k), dtype=np.float32)
    all_scores = np.empty((len(texts), len(documents)), dtype=np.float32)
    for start in range(0, len(texts), 64):
        rows = all_scores[start:start + 64]
        rows[:] = vectors[start:start + len(rows)] @ documents.T
    similarities = dict(zip(texts, all_scores))
    if smoke:
        ref_matrix = vectors.astype(np.float64) @ documents.astype(np.float64).T
        np.testing.assert_allclose(all_scores, ref_matrix, rtol=0, atol=3e-6)
        ref_atoms = {key: row for key, row in zip(texts, ref_matrix)}
    for i, item in enumerate(plan):
        composed = itlr.score(item['tree'], similarities)
        if smoke:
            reference = reference_scores(item['ast'], {a: ref_atoms[t] for a, t in item['atoms'].items()})
            np.testing.assert_allclose(composed, reference, rtol=0, atol=1e-5)
        ranks[i] = top_indices(composed, k)
        scores[i] = composed[ranks[i]]
    ranking = folder / 'ranking.parquet'
    export_ranking(ranking, ranks, scores, doc_ids, query_ids)
    np.testing.assert_array_equal(checked_ranks(ranking, query_ids, doc_ids, k), ranks)
    np.testing.assert_array_equal(pq.read_table(ranking, columns=['score'])['score'].to_numpy(), scores.ravel())
    summary = finish_run(folder, data, 'itlr', query_ids, k, variant=system,
                              elapsed_seconds=time.perf_counter() - started)['summary']
    atomic_json(folder / 'metrics.json', {'system': system, 'method': 'ITLR annotated decomposition', 'atom_source': atom_source,
        'source_base': str(Path(source).relative_to(ROOT)), 'base_details': details, 'dataset_sha256': dataset['dataset_sha256'],
        'document_encoding_signature': encoding_signature, 'document_count': len(corpus),
        'reused_document_vectors': len(documents), 'query_count': len(selected), 'unique_atom_texts': len(texts),
        'full_corpus_reference_checked': smoke, 'ranking_rows_verified': ranks.size,
        'top_k': k, 'elapsed_seconds': time.perf_counter() - started, 'summary': summary})
    log.info('%s: verified %d exported Top-%d rows', system, ranks.size, k)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--systems', nargs='+', choices=get_method('itlr').backbones, default=['bge-base'], help='Completed dense Base systems to reuse')
    parser.add_argument('--per-template', type=int, help='Run a small sample per v3 template. Omit for all queries.')
    args = parser.parse_args(argv)
    if args.per_template is not None and args.per_template < 1:
        parser.error('--per-template must be positive')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    original, extended = map(load_config, (DEFAULT_CONFIG, EXTENDED_CONFIG))
    data = load_dataset(original, annotated=True)
    inputs = MethodInput.from_dataset(data, "itlr")
    selected = select_queries(inputs.queries, data.metadata, args.per_template, original['seed'])
    plan = make_plans(selected, inputs.annotations)
    atom_texts = {atom: text for item in plan for atom, text in item['atoms'].items()}
    output = OUTPUT / (f'smoke-{args.per_template}-per-template' if args.per_template else 'full')
    freeze_sample(output, data, selected, original['seed'], args.per_template)
    atomic_json(output / 'plans.json', {'input': 'queries.ast_json', 'atom_text': 'text',
        'document_count': len(inputs.corpus), 'query_count': len(plan),
        'dataset_sha256': data.summary['dataset_sha256'], 'plans': plan})
    for system in dict.fromkeys(args.systems):
        spec = extended['models'].get(system, {})
        if not (spec.get('pooling') or spec.get('m3_mode') == 'dense'):
            parser.error(f'{system}: ITLR requires a dense Base encoder and document vectors')
        run(system, plan, atom_texts, inputs.corpus, inputs.queries, selected, data, find_base(system), spec, output, args.per_template is not None)
    return output


if __name__ == '__main__':
    main()
