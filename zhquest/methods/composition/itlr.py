"""ITLR (ACL 2025), section 2: raw cosine scores, product/sum/complement.

Independent implementation: no confirmed upstream implementation was found.
Boolean-equivalent rewrites are deliberately NOT applied: these numerical
operators do not satisfy all Boolean identities (notably De Morgan's law).
"""
import json
import re

from zhquest.data.annotations import atoms


def from_canonical(tree):
    if tree['op'] == 'ATOM':
        return dict(op='ATOM', text=tree['text'])
    if tree['op'] == 'NOT':
        return dict(op='NOT', child=from_canonical(tree['arg']))
    left, right = from_canonical(tree['left']), from_canonical(tree['right'])
    if tree['op'] == 'DIFF':
        return dict(op='AND', left=left, right=dict(op='NOT', child=right))
    return dict(op=tree['op'], left=left, right=right)


def terms(tree):
    if tree['op'] == 'ATOM': return [tree['text']]
    if tree['op'] == 'NOT': return terms(tree['child'])
    return terms(tree['left']) + terms(tree['right'])


def score(tree, similarities):
    """Section 2.3 defaults, without clipping, rescaling or candidate masks."""
    op = tree['op']
    if op == 'ATOM': return similarities[tree['text']]
    if op == 'NOT': return 1 - score(tree['child'], similarities)
    a, b = score(tree['left'], similarities), score(tree['right'], similarities)
    if op == 'AND': return a * b
    if op == 'OR': return a + b
    raise ValueError(f'Unsupported ITLR operator: {op}')


def formula(tree):
    if tree['op'] == 'ATOM': return json.dumps(tree['text'], ensure_ascii=False)
    if tree['op'] == 'NOT': return 'NOT (' + formula(tree['child']) + ')'
    return '(' + formula(tree['left']) + ' ' + tree['op'] + ' ' + formula(tree['right']) + ')'


def parse_formula(text):
    """Strict quoted terms and NOT > AND > OR, with parentheses.

    Removes only a surrounding Markdown code fence. No semantic repair and
    no canonical/Gold fallback inside this parser. Chinese curly quotes are
    accepted as a recorded surface-format adaptation.
    """
    text = text.strip()
    if text.startswith('```') and text.endswith('```'):
        text = re.sub(r'^```[^\n]*\n', '', text)[:-3].strip()
    pattern = re.compile(r'\s*("(?:[^"\\]|\\.)*"|“[^“”]*”|\bAND\b|\bOR\b|\bNOT\b|[()])')
    tokens = []; position = 0
    while position < len(text):
        m = pattern.match(text, position)
        if not m: raise ValueError(f'Invalid logical query syntax at {position}')
        tokens.append(m.group(1)); position = m.end()
    cursor = 0
    def unary():
        nonlocal cursor
        if cursor >= len(tokens): raise ValueError('Missing term')
        token = tokens[cursor]; cursor += 1
        if token == 'NOT': return dict(op='NOT', child=unary())
        if token == '(':
            result = disjunction()
            if cursor >= len(tokens) or tokens[cursor] != ')': raise ValueError('Missing closing parenthesis')
            cursor += 1; return result
        if token.startswith(('"', '“')):
            value = json.loads(token) if token.startswith('"') else token[1:-1]
            if not value.strip(): raise ValueError('Empty term')
            return dict(op='ATOM', text=value)
        raise ValueError(f'Unexpected token: {token}')
    def conjunction():
        nonlocal cursor
        left = unary()
        while cursor < len(tokens) and tokens[cursor] == 'AND':
            cursor += 1; left = dict(op='AND', left=left, right=unary())
        return left
    def disjunction():
        nonlocal cursor
        left = conjunction()
        while cursor < len(tokens) and tokens[cursor] == 'OR':
            cursor += 1; left = dict(op='OR', left=left, right=conjunction())
        return left
    result = disjunction()
    if cursor != len(tokens): raise ValueError('Trailing tokens')
    return result


def make_plans(queries, annotations):
    plans = []
    for query in queries:
        qid = query['id']
        original = annotations[qid]
        tree = from_canonical(original)
        expression = formula(tree)
        if parse_formula(expression) != tree:
            raise ValueError(f"Inconsistent ITLR plan for {qid}")
        plans.append({'query_id': qid, 'query_text': query['text'], 'atoms': dict(atoms(original)),
                      'ast': original, 'tree': tree, 'formula': expression})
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


def score_queries(plans, similarities, texts, vectors, documents, k, smoke):
    import numpy as np
    from ..retrieval.core import rank_rows

    if smoke:
        reference = vectors.astype(np.float64) @ documents.astype(np.float64).T
        ref_atoms = dict(zip(texts, reference, strict=True))
        for text in texts:
            np.testing.assert_allclose(similarities[text], ref_atoms[text], rtol=0, atol=3e-6)

    def rows():
        for item in plans:
            composed = score(item["tree"], similarities)
            if smoke:
                scores = {a: ref_atoms[t] for a, t in item["atoms"].items()}
                expected = reference_scores(item["ast"], scores)
                np.testing.assert_allclose(composed, expected, rtol=0, atol=1e-5)
            yield composed

    return rank_rows(rows(), len(plans), len(documents), k)
