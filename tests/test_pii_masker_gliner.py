import pytest

from services.pii_masker import get_pii_masker, PIIMasker


def test_get_pii_masker_caches():
    # NOTE: gliner segfaults on this machine when imported, so we must NOT
    # enable gliner here; use_gliner=False keeps the test in-process and
    # still validates LRU identity.
    a = get_pii_masker(model_path="/nonexistent", use_gliner=False)
    b = get_pii_masker(model_path="/nonexistent", use_gliner=False)
    assert a is b


@pytest.mark.integration
def test_gliner_failure_falls_back_to_regex():
    m = get_pii_masker(model_path="/nonexistent", use_gliner=True)
    # 加载失败应降级
    assert m.use_gliner is False
    r = m.mask("我的邮箱 a@b.com")
    assert "[EMAIL]" in r.masked_text
