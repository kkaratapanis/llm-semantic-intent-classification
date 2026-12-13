import numpy as np
import pytest
from semantic_intent.demo import DemoEngine, checked_query, fit_heads

class SyntheticExtractor:
    """Injected deterministic test features; never a source of demo predictions."""
    def __init__(self):
        self.calls = 0
    def embed(self, texts):
        return np.tile([1., 0., 0.], (len(texts), 1))
    def describe(self, text):
        self.calls += 1
        return 'synthetic feature'


def test_demo_hybrid_and_raw_paths():
    targets = np.repeat(['a', 'b', 'c'], 5)
    raw = np.repeat(np.eye(3), 5, axis=0)
    heads = fit_heads(raw, raw, ['a', 'b', 'c'], targets, 42, 5)
    features = SyntheticExtractor()
    engine = DemoEngine(heads, features, 42, 5, 'synthetic unit test')
    r = engine.classify('fictional query')
    assert r['description'] == 'synthetic feature' and features.calls == 1
    for key in ['raw', 'joint', 'fusion']:
        assert r[key].shape == (3,) and r[key].argmax() == 0
        np.testing.assert_allclose(r[key].sum(), 1)
    assert engine.scores(r['raw'])['a'] > engine.scores(r['raw'])['b']
    r = engine.classify('fictional query', use_hybrid=False)
    assert r['joint'] is None and r['fusion'] is None and features.calls == 1
    raw_only = DemoEngine(fit_heads(raw, None, ['a','b','c'], targets,42,5),
                          features,42,5,'synthetic baseline')
    assert not raw_only.hybrid and raw_only.classify('fictional query')['description'] is None
    assert features.calls == 1


def test_query_validation():
    assert checked_query('  a query ') == 'a query'
    for text in ['', '   ', None, 'x' * 1001]:
        with pytest.raises(ValueError):
            checked_query(text)
