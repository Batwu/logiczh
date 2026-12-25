#!/usr/bin/env python3
"""Zero-shot Set-Comp LSR with BGE-M3 Sparse and frozen ZhQuest v3 annotations."""
import argparse
from importlib.metadata import version
import json
import logging

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

import run_experiment as base
import run_itlr_zhquest_v3 as itlr
from m3_retrieval import sparse_matrix
from run_booldecomposed_zhquest_v3 import load_plans
from zhquest_common import select_queries
from summarize_zhquest_v3_base import checked_ranks


OUTPUT = base.ROOT / 'results/zhquest-v3-setcomp-lsr-v3'
SYSTEM = 'bge-m3-sparse'
TEMPLATE_SHAPES = {
    'Q2': ('AND', 'ATOM', 'ATOM'),
    'Q3': ('OR', 'ATOM', 'ATOM'),
    'Q4': ('DIFF', 'ATOM', 'ATOM'),
    'Q8': ('DIFF', ('OR', 'ATOM', 'ATOM'), 'ATOM'),
    'Q9': ('DIFF', 'ATOM', ('OR', 'ATOM', 'ATOM')),
}
LOG = logging.getLogger(__name__)
PROPERTY_LABELS = {
    'P50': '作者', 'P57': '导演', 'P58': '编剧', 'P86': '作曲', 'P98': '编辑或整理者',
    'P110': '插图创作者', 'P123': '出版者', 'P135': '文艺或文化运动', 'P136': '体裁',
    'P144': '创作依据', 'P161': '演员', 'P162': '制片人', 'P166': '获奖', 'P179': '所属系列',
    'P272': '制片公司', 'P344': '摄影', 'P364': '原始语言', 'P407': '使用语言', 'P495': '原产国家',
    'P571': '形成时间', 'P577': '首次出版或发行时间', 'P655': '译者', 'P674': '登场角色',
    'P725': '配音演员', 'P750': '发行方', 'P840': '故事发生地点', 'P915': '实际拍摄地', 'P921': '主要主题',
    'P1040': '剪辑', 'P1411': '获提名奖项', 'P1431': '执行制片人', 'P1433': '刊载于',
    'P1434': '故事所在虚构世界', 'P1877': '仿作或受其作品强烈启发', 'P2079': '制作技术',
    'P2360': '目标受众', 'P2408': '故事设定时期或事件', 'P2515': '服装设计', 'P2554': '制作设计',
    'P4969': '衍生作品', 'P7937': '结构或形式', 'P8411': '故事设定环境',
}


def compact_trees(plans, metadata):
    """Render only the leaves, keeping the frozen set operations and their scope."""
    trees = {}
    for plan in plans:
        qid = plan['query_id']
        row = metadata[qid]
        atoms = {}
        for atom in row['atom_definitions'].values():
            prop = atom['property_id']
            if prop not in PROPERTY_LABELS:
                raise ValueError(f'No compact label for {prop} in {qid}')
            if atom['scope'].get('qualifiers'):
                raise ValueError(f'Compact template cannot represent qualifiers in {qid}')
            label = '首次上映或发行时间' if prop == 'P577' and row['domain'] == 'film' else PROPERTY_LABELS[prop]
            atoms[atom['atom_id']] = f"{label}：{atom['value_name']}"
        trees[qid] = itlr.annotate_tree(plan['ast'], atoms)
    return trees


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


def read_documents(source, details, corpus, query_count, vocabulary_size):
    import torch

    keys = ('model', 'max_length', 'device', 'batch_size', 'search', 'dtype', 'FlagEmbedding')
    signature = base.digest({'documents': base.digest([row['title'] + '\n' + row['text'] for row in corpus]),
        'details': {key: details[key] for key in keys}, 'modes': details['joint_modes'],
        'code': base.file_sha(base.ROOT / 'm3_retrieval.py'), 'torch': torch.__version__,
        'transformers': version('transformers'), 'shard_size': 128})
    if (details['mode'] != 'sparse' or details['document_cache_signature'] != signature
            or details['document_count'] != len(corpus) or details['query_count'] != query_count):
        raise ValueError('Incompatible BGE-M3 Sparse document cache')
    folder = source / 'm3-document-vectors' / signature
    shards = []
    for start in range(0, len(corpus), 128):
        with np.load(folder / f'{start:06d}.npz', allow_pickle=False) as values:
            rows = min(128, len(corpus) - start)
            shape = (rows, vocabulary_size)
            matrix = sparse.csr_matrix((values['sparse_values'], values['sparse_indices'],
                                        values['sparse_offsets']), shape=shape, dtype=np.float32)
            matrix.check_format(full_check=True)
            if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
                raise ValueError(f'Invalid sparse document weights at offset {start}')
            shards.append(matrix)
    return sparse.vstack(shards, format='csr'), signature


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


def rank_and_export(output, name, scored, corpus_ids, gold, metadata, k, smoke, audit):
    ranks, scores, queries = [], [], []
    for query, values, expected in scored:
        if smoke:
            np.testing.assert_allclose(values, expected, rtol=3e-5, atol=3e-6)
        order = base.top_indices(values, k)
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
    per_query, summary = base.evaluate(ranks, corpus_ids, queries, gold, metadata)
    templates = sorted({metadata[qid]['template_id'] for qid in ids})
    summary = [row for row in summary if row['group'] != 'compositional_Q2_Q12']
    for row in summary:
        if row['group'] == 'template_macro_Q1_Q12':
            row['group'] = 'template_macro_' + '_'.join(templates)
    path = folder / 'ranking.parquet'
    base.export_ranking(path, ranks, scores, corpus_ids, ids)
    np.testing.assert_array_equal(checked_ranks(path, ids, corpus_ids, k), ranks)
    np.testing.assert_array_equal(pq.read_table(path, columns=['score'])['score'].to_numpy(), scores.ravel())
    base.write_csv(folder / 'per_query.csv', per_query)
    base.write_csv(folder / 'summary.csv', summary)
    base.atomic_json(folder / 'metrics.json', {**audit, 'variant': name, 'query_count': len(queries), 'templates': templates,
        'reference_queries_checked': len(queries) if smoke else 0, 'ranking_rows_verified': ranks.size, 'summary': summary})
    LOG.info('%s: verified %d ranked rows', name, ranks.size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-template', type=int,
                        help=f'Sample this many queries per template ({", ".join(TEMPLATE_SHAPES)}) on the full corpus')
    parser.add_argument('--atom-text', choices=('itlr', 'compact'), default='itlr',
                        help='Use frozen ITLR text or short Chinese property:value text')
    args = parser.parse_args()
    if args.per_template is not None and args.per_template < 1:
        parser.error('--per-template must be positive')
    from FlagEmbedding import BGEM3FlagModel

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    config = base.load_config(itlr.EXTENDED_CONFIG)
    corpus, queries, gold, metadata, dataset = base.prepare_dataset(config)
    plan_path = itlr.OUTPUT / 'full/plans.json'
    plans, trees = load_plans(plan_path, dataset, queries, metadata)
    selected = select_queries(supported_queries(queries, metadata, trees), metadata, args.per_template, config['seed'])
    if args.atom_text == 'compact':
        selected_ids = {row['id'] for row in selected}
        trees = compact_trees([plan for plan in plans if plan['query_id'] in selected_ids], metadata)
    source = base.ROOT / config['output_dir']
    stored = json.loads((source / 'dataset.json').read_text())
    details = json.loads((source / SYSTEM / 'metrics.json').read_text())['details']
    path, lock = base.resolve_model(SYSTEM, config['models'][SYSTEM], offline=True)
    if (any(stored[key] != dataset[key] for key in ('archive_sha256', 'manifest'))
            or details['model'] != lock or details['FlagEmbedding'] != version('FlagEmbedding')):
        raise ValueError('Incompatible Base dataset or model')
    device = base.choose_device(details['device'])
    model = BGEM3FlagModel(path, devices=[device], use_fp16=details['dtype'] == 'float16')
    vocab = len(model.tokenizer)
    docs, signature = read_documents(source, details, corpus, len(queries), vocab)
    texts = sorted({text for row in selected for text in terms(trees[row['id']])})
    encoded = model.encode_queries(texts, batch_size=details['batch_size'], max_length=details['max_length'],
                                  return_dense=False, return_sparse=True, return_colbert_vecs=False)
    rows = sparse_matrix(encoded['lexical_weights'], vocab)
    vectors = dict(zip(texts, (rows[i] for i in range(rows.shape[0])), strict=True))
    output_root = OUTPUT / args.atom_text
    output = output_root / (f'smoke-{args.per_template}-per-template' if args.per_template else 'full')
    selected_trees = {row['id']: trees[row['id']] for row in selected}
    output.mkdir(parents=True, exist_ok=True)
    base.atomic_json(output / 'query_inputs.json', {'atom_text': args.atom_text, 'queries': selected_trees})
    audit = {'source_base': SYSTEM, 'device': device, 'model': lock, 'archive_sha256': dataset['archive_sha256'],
             'itlr_plans_sha256': base.file_sha(plan_path), 'document_cache_signature': signature,
             'atom_text': args.atom_text, 'query_inputs_sha256': base.file_sha(output / 'query_inputs.json'),
             'reused_document_vectors': docs.shape[0], 'unique_atom_texts': len(texts), 'top_k': config['top_k']}
    union_and_difference = [q for q in selected if trees[q['id']]['op'] in ('OR', 'DIFF')]
    intersections = [q for q in selected if trees[q['id']]['op'] == 'AND']
    smoke = args.per_template is not None
    doc_ids = [row['id'] for row in corpus]
    docs_transposed = docs.T.tocsr()
    for name in ('alpha', 'beta'):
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

        rank_and_export(output, name, scored(), doc_ids, gold, metadata, config['top_k'], smoke, audit)
    sqrt_docs = docs.sqrt().tocsc()
    for name, code_variant in (('cpt-paper-q2', False), ('cpt-code-q2', True)):
        def scored_cpt():
            for query in intersections:
                tree = trees[query['id']]
                left, right = (vectors[tree[side]['text']] for side in ('left', 'right'))
                values = cpt_scores(left, right, sqrt_docs, code_variant)
                expected = explicit_cpt(left, right, sqrt_docs, code_variant) if smoke else None
                yield query, values, expected

        rank_and_export(output, name, scored_cpt(), doc_ids, gold, metadata, config['top_k'], smoke, audit)


def terms(tree):
    return [tree['text']] if tree['op'] == 'ATOM' else terms(tree['left']) + terms(tree['right'])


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
