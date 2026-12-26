#!/usr/bin/env python3
"""ITLR with annotated decomposition and frozen ZhQuest 3.4 Base documents."""
import argparse
import fcntl
from importlib.metadata import version
import json
import logging
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq

import itlr
from zhquest.data.annotations import atoms
from zhquest.data.dataset import load_dataset
import run_experiment as base
from zhquest.data.sampling import freeze_sample, select_queries
from summarize_zhquest_v3_base import checked_ranks


EXTENDED_CONFIG = 'experiment_zhquest_v3_extended.json'
OUTPUT = base.ROOT / 'results/zhquest-3.4-itlr-annotated-v1'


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


def find_base(system):
    for name in (EXTENDED_CONFIG, base.DEFAULT_CONFIG):
        source = base.ROOT / base.load_config(name)['output_dir']
        if (source / system / 'metrics.json').is_file():
            return source
    raise FileNotFoundError(f'{system}: no completed ZhQuest 3.4 Base result')


def open_base(system, corpus, queries, dataset, path, lock):
    source = Path(path)
    config = json.loads((source / 'config.json').read_text())
    recorded_dataset = json.loads((source / 'dataset.json').read_text())
    if recorded_dataset != dataset:
        raise ValueError(f'{source}: incompatible Base dataset')
    folder = source / system
    result = json.loads((folder / 'metrics.json').read_text())
    details = result['details']
    spec = config['models'][system]
    is_m3 = spec.get('m3_mode') == 'dense'
    if (result['system'] != system or details['model']['revision'] != lock['revision']
            or details['model']['model_id'] != lock['model_id']
            or details['max_length'] != base.model_max_length(config, spec)):
        raise ValueError(f'{folder}: incompatible Base model')
    documents_hash = base.digest([row['title'] + '\n' + row['text'] for row in corpus])
    if is_m3:
        docs, encoding_signature = open_m3_documents(source, details, documents_hash, len(corpus), len(queries))
    else:
        encoding_signature = base.digest({'config': config, 'revision': lock['revision'],
            'device': details['device'], 'dtype': details['dtype'], 'documents': documents_hash,
            'queries': base.digest([row['text'] for row in queries])})
        embeddings = folder / 'embeddings'
        state = json.loads((embeddings / 'documents.state.json').read_text())
        if state['completed'] != len(corpus) or state['signature'] != encoding_signature:
            raise ValueError(f'{folder}: incomplete or incompatible document encoding')
        docs = np.load(embeddings / 'documents.npy', mmap_mode='r', allow_pickle=False)
        if docs.shape != (len(corpus), spec['dimension']) or docs.dtype != np.float32:
            raise ValueError(f'{folder}: invalid document embedding shape or dtype')
    tolerance = 8e-4 if is_m3 else 1e-4
    if not np.isfinite(docs).all() or not np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=tolerance, rtol=0):
        raise ValueError(f'{folder}: document vectors are not finite unit vectors')
    return config, details, docs, encoding_signature


def open_m3_documents(source, details, documents_hash, document_count, query_count):
    import torch

    keys = ('model', 'max_length', 'device', 'batch_size', 'search', 'dtype', 'FlagEmbedding')
    signature = base.digest({'documents': documents_hash, 'details': {k: details[k] for k in keys},
        'modes': details['joint_modes'], 'code': base.file_sha(base.ROOT / 'm3_retrieval.py'),
        'torch': torch.__version__, 'transformers': version('transformers'), 'shard_size': 128})
    if (details['mode'] != 'dense' or details['document_cache_signature'] != signature
            or details['document_count'] != document_count or details['query_count'] != query_count):
        raise ValueError(f'{source}: incompatible BGE-M3 cache signature or corpus coverage')
    cache = source / 'm3-document-vectors' / signature
    docs = np.empty((document_count, 1024), dtype=np.float32)
    for start in range(0, document_count, 128):
        with np.load(cache / f'{start:06d}.npz', allow_pickle=False) as saved:
            rows = docs[start:start + 128]
            dense = saved['dense']
            if dense.shape != rows.shape or dense.dtype.name != details['dtype']:
                raise ValueError(f'{cache}: invalid dense vectors in shard {start}')
            rows[:] = dense
    return docs, signature


def atom_vectors(system, texts, path, config, details, doc_signature):
    """Share atom encodings without requiring another method's plans or rankings."""
    spec = config['models'][system]
    signature = base.digest({'base_encoding': doc_signature, 'atom_input': texts,
        'system': system, 'query_prefix': spec.get('query_prefix'),
        'source': [base.file_sha(Path(__file__)), base.file_sha(Path(base.__file__))]})
    folder = base.ROOT / '.cache' / 'zhquest-3.4-atoms' / signature
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return cached_atoms(system, texts, path, config, details, folder, signature)


def cached_atoms(system, texts, path, config, details, folder, signature):
    spec = config['models'][system]
    cache = folder / 'atom_embeddings.npy'
    state_path = folder / 'atom_embeddings.state.json'
    if state_path.is_file():
        state = json.loads(state_path.read_text())
        if state['signature'] != signature:
            raise ValueError(f'Incompatible atom cache: {folder}')
        if state['completed'] == len(texts):
            vectors = np.load(cache, mmap_mode='r', allow_pickle=False)
            dimension = 1024 if spec.get('m3_mode') == 'dense' else spec['dimension']
            if vectors.dtype != np.float32 or vectors.shape != (len(texts), dimension):
                raise ValueError(f'Invalid atom vectors: {cache}')
            return vectors, 'reused'
    vectors = encode_atoms(system, texts, path, config, details, folder, signature)
    if spec.get('m3_mode') == 'dense':
        if vectors.shape != (len(texts), 1024) or not np.isfinite(vectors).all():
            raise ValueError('Invalid BGE-M3 atom vectors')
        np.save(cache, vectors, allow_pickle=False)
        base.atomic_json(state_path, {'signature': signature, 'completed': len(texts)})
    return vectors, 'encoded'


def encode_atoms(system, texts, path, config, details, folder, signature):
    import torch

    spec = config['models'][system]
    device = base.choose_device(details['device'])
    torch.set_num_threads(config['torch_threads'])
    if spec.get('m3_mode') == 'dense':
        from FlagEmbedding import BGEM3FlagModel

        model = BGEM3FlagModel(path, devices=[device], use_fp16=details['dtype'] == 'float16')
        output = model.encode_queries(texts, batch_size=details['batch_size'], max_length=details['max_length'],
                                      return_dense=True, return_sparse=False, return_colbert_vecs=False)
        return np.asarray(output['dense_vecs'], dtype=np.float32)

    from transformers import AutoModel, AutoTokenizer

    trust = spec.get('trust_remote_code', False)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=trust,
        padding_side='left' if spec['pooling'] == 'last_token' else 'right')
    model = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=trust,
        torch_dtype=getattr(torch, details['dtype'].removeprefix('torch.')),
        **({} if trust else {'attn_implementation': 'sdpa'})).to(device).eval()
    model.config.use_cache = False
    prompted = [spec['query_prefix'] + text for text in texts]
    vectors, _ = base.encode_texts(prompted, tokenizer, model, spec, config, device, folder, 'atom_embeddings', signature)
    return vectors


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


def run(system, plan, atom_texts, corpus, queries, selected, gold, metadata, dataset, source, spec, output, smoke):
    folder = output / system
    folder.mkdir(parents=True, exist_ok=True)
    path, lock = base.resolve_model(system, spec, offline=True)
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
        ranks[i] = base.top_indices(composed, k)
        scores[i] = composed[ranks[i]]
    per_query, summary = base.evaluate(ranks, doc_ids, selected, gold, metadata)
    base.write_csv(folder / 'per_query.csv', per_query)
    base.write_csv(folder / 'summary.csv', summary)
    ranking = folder / 'ranking.parquet'
    base.export_ranking(ranking, ranks, scores, doc_ids, query_ids)
    np.testing.assert_array_equal(checked_ranks(ranking, query_ids, doc_ids, k), ranks)
    np.testing.assert_array_equal(pq.read_table(ranking, columns=['score'])['score'].to_numpy(), scores.ravel())
    base.atomic_json(folder / 'metrics.json', {'system': system, 'method': 'ITLR annotated decomposition', 'atom_source': atom_source,
        'source_base': str(Path(source).relative_to(base.ROOT)), 'base_details': details, 'dataset_sha256': dataset['dataset_sha256'],
        'document_encoding_signature': encoding_signature, 'document_count': len(corpus),
        'reused_document_vectors': len(documents), 'query_count': len(selected), 'unique_atom_texts': len(texts),
        'full_corpus_reference_checked': smoke, 'ranking_rows_verified': ranks.size,
        'top_k': k, 'elapsed_seconds': time.perf_counter() - started, 'summary': summary})
    log.info('%s: verified %d exported Top-%d rows', system, ranks.size, k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--systems', nargs='+', default=['bge-base'], help='Completed dense Base systems to reuse')
    parser.add_argument('--per-template', type=int, help='Run a small sample per v3 template. Omit for all queries.')
    args = parser.parse_args()
    if args.per_template is not None and args.per_template < 1:
        parser.error('--per-template must be positive')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    original, extended = map(base.load_config, (base.DEFAULT_CONFIG, EXTENDED_CONFIG))
    data = load_dataset(original, annotated=True)
    selected = select_queries(data.queries, data.metadata, args.per_template, original['seed'])
    plan = make_plans(selected, data.annotations)
    atom_texts = {atom: text for item in plan for atom, text in item['atoms'].items()}
    output = OUTPUT / (f'smoke-{args.per_template}-per-template' if args.per_template else 'full')
    freeze_sample(output, data, selected, original['seed'], args.per_template)
    base.atomic_json(output / 'plans.json', {'input': 'queries.ast_json', 'atom_text': 'text',
        'document_count': len(data.corpus), 'query_count': len(plan),
        'dataset_sha256': data.summary['dataset_sha256'], 'plans': plan})
    for system in dict.fromkeys(args.systems):
        spec = extended['models'].get(system, {})
        if not (spec.get('pooling') or spec.get('m3_mode') == 'dense'):
            parser.error(f'{system}: ITLR requires a dense Base encoder and document vectors')
        run(system, plan, atom_texts, data.corpus, data.queries, selected, data.labels.positive,
            data.metadata, data.summary, find_base(system), spec, output, args.per_template is not None)


if __name__ == '__main__':
    main()
