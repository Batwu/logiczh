#!/usr/bin/env python3
"""ITLR with annotated decomposition and frozen ZhQuest v3 Base documents."""
import argparse
from importlib.metadata import version
import json
import logging
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq

import itlr
import run_experiment as base
from zhquest_common import select_queries
from summarize_zhquest_v3_base import checked_ranks


EXTENDED_CONFIG = 'experiment_zhquest_v3_extended.json'
OUTPUT = base.ROOT / 'results/zhquest-v3-itlr-annotated-v1'
TARGETS = {'book': '书面作品', 'film': '电影'}
TEMPLATES = {
    'P50': '作者是「{value}」的{target}',
    'P57': '由「{value}」执导的{target}',
    'P58': '由「{value}」编剧的{target}',
    'P86': '电影音乐由「{value}」作曲的{target}',
    'P98': '由「{value}」编辑或整理的{target}',
    'P110': '插图由「{value}」创作的{target}',
    'P123': '由「{value}」出版的{target}',
    'P135': '与「{value}」这一文艺或文化运动相关的{target}',
    'P136': '体裁属于「{value}」的{target}',
    'P144': '以「{value}」为创作依据的{target}',
    'P161': '由「{value}」出演角色的{target}',
    'P162': '制片人为「{value}」的{target}',
    'P166': '获得「{value}」奖项或荣誉的{target}',
    'P179': '属于「{value}」系列的{target}',
    'P272': '由「{value}」制作的{target}',
    'P344': '由「{value}」负责电影摄影的{target}',
    'P364': '原始语言是「{value}」的{target}',
    'P407': '使用「{value}」的{target}',
    'P495': '原产国家为「{value}」的{target}',
    'P571': '于「{value}」开始形成的{target}',
    'P577': '于「{value}」首次出版或发行的{target}',
    'P655': '由「{value}」翻译的{target}',
    'P674': '有角色「{value}」登场的{target}',
    'P725': '由「{value}」担任角色配音的{target}',
    'P750': '由「{value}」发行的{target}',
    'P840': '故事设定在「{value}」的{target}',
    'P915': '实际拍摄地点包括「{value}」的{target}',
    'P921': '主要主题为「{value}」的{target}',
    'P1040': '由「{value}」剪辑的{target}',
    'P1411': '获得「{value}」提名的{target}',
    'P1431': '由「{value}」担任执行制片人的{target}',
    'P1433': '刊载于「{value}」的{target}',
    'P1434': '故事发生在虚构世界「{value}」的{target}',
    'P1877': '对「{value}」的作品有仿作，或受其作品强烈启发的{target}',
    'P2079': '采用「{value}」制作技术或方法的{target}',
    'P2360': '目标受众为「{value}」的{target}',
    'P2408': '故事发生在「{value}」这一时期或呈现该事件的{target}',
    'P2515': '由「{value}」担任服装设计的{target}',
    'P2554': '由「{value}」担任制作设计的{target}',
    'P4969': '衍生出了「{value}」的{target}',
    'P7937': '采用「{value}」这一结构或形式的{target}',
    'P8411': '故事设定环境为「{value}」的{target}',
}
DOMAIN_TEMPLATES = {('film', 'P577'): '于「{value}」首次上映或发行的{target}'}


def render_atom(domain, atom):
    scope = atom['scope']
    if scope['kind'] not in {'wikidata_statement', 'trial_corpus_evidence', 'reviewed_page_text'} or scope.get('qualifiers'):
        raise ValueError(f"Unsupported atom scope for {atom['atom_id']}: {scope}")
    property_id = atom['property_id']
    value = atom['value_name']
    if not value.strip():
        raise ValueError(f"Empty atom value for {atom['atom_id']}")
    template = DOMAIN_TEMPLATES.get((domain, property_id), TEMPLATES[property_id])
    return '查找' + template.format(value=value, target=TARGETS[domain]) + '。'


def annotate_tree(node, atom_texts):
    op = node['op']
    if op == 'ATOM':
        return {'op': op, 'text': atom_texts[node['atom']]}
    if op not in {'AND', 'OR', 'DIFF'}:
        raise ValueError(f'Unexpected exported AST operator: {op}')
    return {'op': op, 'left': annotate_tree(node['left'], atom_texts),
            'right': annotate_tree(node['right'], atom_texts)}


def make_plans(queries, metadata):
    atom_texts = {}
    plans = []
    for query in queries:
        row = metadata[query['id']]
        atoms = {}
        for slot, atom_id in row['bindings'].items():
            definition = row['atom_definitions'][slot]
            if definition['atom_id'] != atom_id:
                raise ValueError(f"Inconsistent atom binding for {query['id']}")
            text = render_atom(row['domain'], definition)
            if atom_texts.setdefault(atom_id, text) != text:
                raise ValueError(f'Inconsistent text for {atom_id}')
            atoms[atom_id] = text
        # Use the exported DIFF tree. NNF rewrites can change the numerical score.
        original = row['ast']
        tree = itlr.from_canonical(annotate_tree(original, atoms))
        formula = itlr.formula(tree)
        if itlr.parse_formula(formula) != tree or set(atoms.values()) != set(itlr.terms(tree)):
            raise ValueError(f"Inconsistent ITLR plan for {query['id']}")
        plans.append({'query_id': query['id'], 'query_text': query['text'], 'template': row['template_id'],
                      'atoms': atoms, 'ast': original, 'tree': tree, 'formula': formula})
    return plans, atom_texts


def open_base(system, corpus, queries, dataset, path, lock):
    source = Path(path)
    config = json.loads((source / 'config.json').read_text())
    recorded_dataset = json.loads((source / 'dataset.json').read_text())
    if any(recorded_dataset[k] != dataset[k] for k in ('archive_sha256', 'manifest')):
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
    """Independently evaluate the source AST, including its original DIFF scope."""
    op = node['op']
    if op == 'ATOM':
        return similarities[node['atom']]
    left = reference_scores(node['left'], similarities)
    right = reference_scores(node['right'], similarities)
    if op == 'DIFF':
        return left * (1.0 - right)
    return left * right if op == 'AND' else left + right


def run(system, plan, atom_texts, corpus, queries, selected, gold, metadata, dataset, source, spec, output, smoke):
    folder = output / system
    folder.mkdir(parents=True, exist_ok=True)
    path, lock = base.resolve_model(system, spec, offline=True)
    config, details, documents, encoding_signature = open_base(system, corpus, queries, dataset, source, lock)
    texts = sorted(set(atom_texts.values()))
    signature = base.digest({'base_encoding': encoding_signature, 'atom_input': texts,
        'query_prefix': config['models'][system].get('query_prefix'), 'source': base.file_sha(Path(__file__))})
    log = logging.getLogger(__name__)
    log.info('%s: reusing %d Base documents from %s and encoding %d distinct atom texts',
             system, len(documents), source, len(texts))
    started = time.perf_counter()
    vectors = encode_atoms(system, texts, path, config, details, folder, signature)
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
    base.atomic_json(folder / 'metrics.json', {'system': system, 'method': 'ITLR annotated decomposition',
        'source_base': str(Path(source).relative_to(base.ROOT)), 'base_details': details, 'archive_sha256': dataset['archive_sha256'],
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
    corpus, queries, gold, metadata, dataset = base.prepare_dataset(original)
    selected = select_queries(queries, metadata, args.per_template, original['seed'])
    # Validate the templates against the entire frozen dataset even in a smoke run.
    plans, atoms = make_plans(queries, metadata)
    selected_ids = {row['id'] for row in selected}
    plan = [item for item in plans if item['query_id'] in selected_ids]
    atom_texts = {atom: text for item in plan for atom, text in item['atoms'].items()}
    output = OUTPUT / f'smoke-{args.per_template}-per-template' if args.per_template else OUTPUT / 'full'
    output.mkdir(parents=True, exist_ok=True)
    base.atomic_json(output / 'plans.json', {'input': 'annotation-provided AST and atoms',
        'document_count': len(corpus), 'query_count': len(plan), 'dataset_atoms_validated': len(atoms),
        'archive_sha256': dataset['archive_sha256'], 'plans': plan})
    for system in dict.fromkeys(args.systems):
        spec = extended['models'].get(system, {})
        if not (spec.get('pooling') or spec.get('m3_mode') == 'dense'):
            parser.error(f'{system}: ITLR requires a dense Base encoder and document vectors')
        sources = [base.ROOT / cfg['output_dir'] for cfg in (extended, original)]
        source = next((root for root in sources if (root / system / 'metrics.json').is_file()), None)
        if source is None:
            parser.error(f'{system}: no completed v3 Base result')
        run(system, plan, atom_texts, corpus, queries, selected, gold, metadata, dataset, source, spec,
            output, args.per_template is not None)


if __name__ == '__main__':
    main()
