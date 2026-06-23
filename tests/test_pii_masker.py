from services.pii_masker import PIIMasker


def mk():
    return PIIMasker(use_gliner=False)


def test_email_masked():
    r = mk().mask("我的邮箱是 zhangsan@163.com")
    assert "[EMAIL]" in r.masked_text
    assert "email" in r.pii_types


def test_phone_masked():
    r = mk().mask("电话 13800138000 联系我")
    assert "[PHONE_NUMBER]" in r.masked_text


def test_id_number_masked():
    r = mk().mask("身份证 110101199001011234")
    assert "[ID_NUMBER]" in r.masked_text


def test_jwt_masked():
    r = mk().mask("token: eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.signature")
    assert "[JWT_TOKEN]" in r.masked_text


def test_no_pii_unchanged():
    r = mk().mask("今天天气不错")
    assert r.masked_text == "今天天气不错"
    assert r.pii_types == set()


def test_empty_text():
    r = mk().mask("")
    assert r.masked_text == ""


def test_json_skipped():
    r = mk().mask('{"email":"a@b.com"}')
    assert r.masked_text == '{"email":"a@b.com"}'
    assert r.pii_types == set()


def test_multiple_pii():
    r = mk().mask("邮箱a@b.com电话13800138000")
    assert "[EMAIL]" in r.masked_text
    assert "[PHONE_NUMBER]" in r.masked_text
    assert {"email", "phone_number"} <= r.pii_types


def test_long_entity_priority():
    # JWT 不应被 api_key 短模式截断
    r = mk().mask("sk-abc123 eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig")
    assert "[JWT_TOKEN]" in r.masked_text
