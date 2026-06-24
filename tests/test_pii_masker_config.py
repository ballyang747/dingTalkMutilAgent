"""Tests for the enable_pii_masking / pii_use_gliner config switches.

Critical for weak-hardware deploys: ENABLE_PII_MASKING=false must NOT load
GLiNER/torch at all; PII_USE_GLINER=false must keep regex masking but skip
GLiNER.
"""
import pytest
from services.pii_masker import PIIMasker, get_pii_masker


def test_masker_noop_when_disabled():
    """enabled=False → mask returns text unchanged, no regex, no GLiNER."""
    m = PIIMasker(use_gliner=True, enabled=False)
    assert m.enabled is False
    assert m._gliner is None  # GLiNER not loaded
    out = m.mask("我的手机 13800001111，邮箱 a@b.com")
    assert out.masked_text == "我的手机 13800001111，邮箱 a@b.com"  # unchanged
    assert out.entities == []


def test_get_pii_masker_disabled_when_setting_false(monkeypatch):
    """ENABLE_PII_MASKING=false → masker is no-op + no GLiNER load."""
    from config import get_settings
    get_pii_masker.cache_clear()
    get_settings.cache_clear()
    s = get_settings()
    monkeypatch.setattr(s, "enable_pii_masking", False, raising=False)
    monkeypatch.setattr(s, "pii_use_gliner", True, raising=False)  # even if gliner requested
    try:
        m = get_pii_masker()
        assert m.enabled is False
        assert m.use_gliner is False
        assert m._gliner is None  # torch/GLiNER NOT loaded
        out = m.mask("手机 13800001111")
        assert out.masked_text == "手机 13800001111"  # no-op
    finally:
        get_pii_masker.cache_clear()
        get_settings.cache_clear()


def test_get_pii_masker_regex_only_when_gliner_false(monkeypatch):
    """PII_USE_GLINER=false + masking on → regex still masks, GLiNER not loaded."""
    from config import get_settings
    get_pii_masker.cache_clear()
    get_settings.cache_clear()
    s = get_settings()
    monkeypatch.setattr(s, "enable_pii_masking", True, raising=False)
    monkeypatch.setattr(s, "pii_use_gliner", False, raising=False)
    try:
        m = get_pii_masker()
        assert m.enabled is True
        assert m.use_gliner is False
        assert m._gliner is None  # no GLiNER/torch
        out = m.mask("邮箱 a@b.com")
        assert "[EMAIL]" in out.masked_text  # regex still works
    finally:
        get_pii_masker.cache_clear()
        get_settings.cache_clear()
