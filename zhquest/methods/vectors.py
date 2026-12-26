"""Verified Base document and atomic-query vectors for annotated methods."""
import json
from pathlib import Path

import numpy as np

from zhquest.io import atomic_json, digest
from .cache import (
    M3_SHARD_SIZE, cache_dir, checked_m3_signature, dense_signature, directory_lock, methods_hash, open_vectors,
)
from .config import DEFAULT_CONFIG, EXTENDED_CONFIG, ROOT, load_config
from .encoding import encode_texts, model_max_length
from .instructions import validate_query_prefix
from .resources import choose_device, load_dense, load_m3


def find_base(system):
    for name in (EXTENDED_CONFIG, DEFAULT_CONFIG):
        source = ROOT / load_config(name)['output_dir']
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
    validate_query_prefix(system, spec)
    is_m3 = spec.get('m3_mode') == 'dense'
    if (result['system'] != system or details['model']['revision'] != lock['revision']
            or details['model']['model_id'] != lock['model_id']
            or details['max_length'] != model_max_length(config, spec)):
        raise ValueError(f'{folder}: incompatible Base model')
    documents_hash = digest([row['title'] + '\n' + row['text'] for row in corpus])
    if is_m3:
        docs, encoding_signature = open_m3_documents(source, details, documents_hash, len(corpus), len(queries))
    else:
        encoding_signature = dense_signature(config, lock['revision'], details['device'], details['dtype'],
                                             documents_hash, digest([row['text'] for row in queries]))
        docs, _ = open_vectors(folder / 'embeddings', 'documents', encoding_signature,
                               (len(corpus), spec['dimension']), readonly=True)
        if docs is None:
            raise ValueError(f'{folder}: incomplete or incompatible document encoding')
    tolerance = 8e-4 if is_m3 else 1e-4
    if not np.isfinite(docs).all() or not np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=tolerance, rtol=0):
        raise ValueError(f'{folder}: document vectors are not finite unit vectors')
    return config, details, docs, encoding_signature


def open_m3_documents(source, details, documents_hash, document_count, query_count):
    signature = checked_m3_signature(documents_hash, details)
    if (details['mode'] != 'dense' or details['document_cache_signature'] != signature
            or details['document_count'] != document_count or details['query_count'] != query_count):
        raise ValueError(f'{source}: incompatible BGE-M3 cache signature or corpus coverage')
    cache = source / 'm3-document-vectors' / signature
    docs = np.empty((document_count, 1024), dtype=np.float32)
    for start in range(0, document_count, M3_SHARD_SIZE):
        with np.load(cache / f'{start:06d}.npz', allow_pickle=False) as saved:
            rows = docs[start:start + M3_SHARD_SIZE]
            dense = saved['dense']
            if dense.shape != rows.shape or dense.dtype.name != details['dtype']:
                raise ValueError(f'{cache}: invalid dense vectors in shard {start}')
            rows[:] = dense
    return docs, signature


def atom_vectors(system, texts, path, config, details, doc_signature):
    """Share atom encodings without requiring another method's plans or rankings."""
    spec = config['models'][system]
    signature = digest({'base_encoding': doc_signature, 'atom_input': texts,
        'system': system, 'query_prefix': spec.get('query_prefix'),
        'source': methods_hash()})
    folder = cache_dir('zhquest-3.4-atoms', signature)
    with directory_lock(folder):
        return cached_atoms(system, texts, path, config, details, folder, signature)


def cached_atoms(system, texts, path, config, details, folder, signature):
    spec = config['models'][system]
    cache = folder / 'atom_embeddings.npy'
    state_path = folder / 'atom_embeddings.state.json'
    dimension = 1024 if spec.get('m3_mode') == 'dense' else spec['dimension']
    vectors, _ = open_vectors(folder, 'atom_embeddings', signature, (len(texts), dimension), readonly=True)
    if vectors is not None:
        return vectors, 'reused'
    if state_path.exists() and json.loads(state_path.read_text())['signature'] != signature:
        raise ValueError(f'Incompatible atom cache: {folder}')
    vectors = encode_atoms(system, texts, path, config, details, folder, signature)
    if spec.get('m3_mode') == 'dense':
        if vectors.shape != (len(texts), 1024) or not np.isfinite(vectors).all():
            raise ValueError('Invalid BGE-M3 atom vectors')
        np.save(cache, vectors, allow_pickle=False)
        atomic_json(state_path, {'signature': signature, 'completed': len(texts)})
    return vectors, 'encoded'


def encode_atoms(system, texts, path, config, details, folder, signature):
    import torch

    spec = config['models'][system]
    device = choose_device(details['device'])
    torch.set_num_threads(config['torch_threads'])
    if spec.get('m3_mode') == 'dense':
        model = load_m3(path, device, details['dtype'])
        output = model.encode_queries(texts, batch_size=details['batch_size'], max_length=details['max_length'],
                                      return_dense=True, return_sparse=False, return_colbert_vecs=False)
        return np.asarray(output['dense_vecs'], dtype=np.float32)

    dtype = getattr(torch, details['dtype'].removeprefix('torch.'))
    tokenizer, model = load_dense(path, spec, device, dtype)
    prompted = [spec['query_prefix'] + text for text in texts]
    vectors, _ = encode_texts(prompted, tokenizer, model, spec, config, device, folder, 'atom_embeddings', signature)
    return vectors


def read_documents(source, details, corpus, query_count, vocabulary_size):
    from scipy import sparse

    documents_hash = digest([row['title'] + '\n' + row['text'] for row in corpus])
    signature = checked_m3_signature(documents_hash, details)
    if (details['mode'] != 'sparse' or details['document_cache_signature'] != signature
            or details['document_count'] != len(corpus) or details['query_count'] != query_count):
        raise ValueError('Incompatible BGE-M3 Sparse document cache')
    folder = source / 'm3-document-vectors' / signature
    shards = []
    for start in range(0, len(corpus), M3_SHARD_SIZE):
        with np.load(folder / f'{start:06d}.npz', allow_pickle=False) as values:
            rows = min(M3_SHARD_SIZE, len(corpus) - start)
            shape = (rows, vocabulary_size)
            matrix = sparse.csr_matrix((values['sparse_values'], values['sparse_indices'],
                                        values['sparse_offsets']), shape=shape, dtype=np.float32)
            matrix.check_format(full_check=True)
            if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
                raise ValueError(f'Invalid sparse document weights at offset {start}')
            shards.append(matrix)
    return sparse.vstack(shards, format='csr'), signature
