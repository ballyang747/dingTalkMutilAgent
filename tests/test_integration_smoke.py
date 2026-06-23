import pytest
import asyncio

@pytest.mark.integration
@pytest.mark.asyncio
async def test_real_search(monkeypatch):
    from main import chat_callback
    resp = await chat_callback("itest-1", "u1", "用一句话告诉我今天的日期")
    assert isinstance(resp, str) and len(resp) > 0


@pytest.mark.integration
@pytest.mark.asyncio
async def test_real_write_note():
    from main import chat_callback
    resp = await chat_callback("itest-2", "u1", "帮我记录明天上午10点开周会")
    assert "记录" in resp or "已记录" in resp
