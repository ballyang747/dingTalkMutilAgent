"""Tests for the DingTalk stream client wrapper.

Covers the SDK-API bridge: the handler must subclass ChatbotHandler (so the
SDK's pre_start/raw_process/reply_text are inherited) and route callbacks to
the user-supplied async on_message.
"""
import asyncio

import pytest


@pytest.fixture
def handler_cls():
    from dingtalk.client import _build_handler_cls

    return _build_handler_cls()


def test_handler_subclasses_chatbothandler(handler_cls):
    from dingtalk_stream import ChatbotHandler

    assert issubclass(handler_cls, ChatbotHandler)


def test_handler_pre_start_is_noop(handler_cls):
    """SDK's DingTalkStreamClient.pre_start() calls handler.pre_start() on every
    registered handler; ours must not raise."""
    handler = handler_cls(on_message=lambda *a, **k: None)
    handler.pre_start()  # must not raise


def test_handler_process_invokes_on_message(handler_cls):
    received = []

    async def on_message(incoming):
        received.append(incoming)

    handler = handler_cls(on_message=on_message)

    class _Callback:
        class headers:
            message_id = "m1"

        data = {"senderId": "u1", "conversationId": "c1", "msgId": "m1"}

    code, _message = asyncio.run(handler.process(_Callback()))

    assert code  # truthy STATUS_OK
    assert len(received) == 1
    assert received[0].sender_id == "u1"
    assert received[0].conversation_id == "c1"


def test_handler_process_swallows_parse_errors(handler_cls):
    called = []

    async def on_message(incoming):
        called.append(incoming)

    handler = handler_cls(on_message=on_message)

    class _Callback:
        class headers:
            message_id = "m1"

        data = object()  # not a dict → from_dict raises

    code, _message = asyncio.run(handler.process(_Callback()))
    assert code  # still acks OK
    assert called == []  # on_message never invoked


def test_reply_delegates_to_handler_reply_text(handler_cls):
    from dingtalk.client import DingTalkStreamClient

    handler = handler_cls(on_message=lambda *a, **k: None)
    captured = []
    handler.reply_text = lambda text, incoming: captured.append((text, incoming))

    client = DingTalkStreamClient.__new__(DingTalkStreamClient)
    client._handler = handler

    incoming = object()
    client.reply(incoming, "hello")

    assert captured == [("hello", incoming)]
