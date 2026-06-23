import logging

logger = logging.getLogger(__name__)


class _ChatbotHandler:
    """Bridge between dingtalk-stream SDK's CallbackHandler and our on_message callback.

    The SDK calls `process(callback_message)` with a CallbackMessage whose `.data`
    is the parsed chatbot payload dict. We deserialize it into a ChatbotMessage and
    hand it to the user-supplied async `on_message` callback, then reply via the
    SDK's ChatbotHandler.reply_text (which posts to session_webhook).
    """

    TOPIC = "/v1.0/im/bot/messages/get"  # ChatbotMessage.TOPIC

    def __init__(self, on_message, reply_fn):
        self.on_message = on_message
        self.reply_fn = reply_fn
        self.dingtalk_client = None  # set by register_callback_handler
        self.logger = logger

    async def process(self, callback_message):
        from dingtalk_stream import ChatbotMessage, AckMessage
        try:
            incoming = ChatbotMessage.from_dict(callback_message.data)
        except Exception as e:
            self.logger.error("failed to parse chatbot message: %s", e)
            return AckMessage.STATUS_OK, "ok"
        try:
            await self.on_message(incoming)
        except Exception as e:
            self.logger.exception("on_message handler raised: %s", e)
        return AckMessage.STATUS_OK, "ok"

    async def raw_process(self, callback_message):
        # Delegate to process so the SDK's route_message gets a proper AckMessage.
        from dingtalk_stream import AckMessage
        from dingtalk_stream.frames import Headers
        code, message = await self.process(callback_message)
        ack = AckMessage()
        ack.code = code
        ack.headers.message_id = callback_message.headers.message_id
        ack.headers.content_type = Headers.CONTENT_TYPE_APPLICATION_JSON
        ack.data = {"response": message}
        return ack


class DingTalkStreamClient:
    """Wrapper around the installed dingtalk-stream SDK.

    Args:
        app_key: DingTalk app client_id.
        app_secret: DingTalk app client_secret.
        on_message: async callback invoked with the SDK's ChatbotMessage object.
    """

    def __init__(self, app_key, app_secret, on_message):
        self.app_key = app_key
        self.app_secret = app_secret
        self.on_message = on_message
        self._client = None
        self._handler = None

    def _build_handler(self):
        from dingtalk_stream import ChatbotHandler

        handler = _ChatbotHandler(self.on_message, None)
        # Borrow reply_text from a ChatbotHandler instance (bound to the real client later).
        handler._chatbot_helper = ChatbotHandler()
        return handler

    async def start(self):
        try:
            from dingtalk_stream import (
                DingTalkStreamClient as _SDKClient,
                Credential,
                ChatbotMessage,
            )
        except Exception as e:
            logger.error("dingtalk-stream SDK import failed: %s", e)
            raise

        cred = Credential(self.app_key, self.app_secret)
        self._client = _SDKClient(cred)
        self._handler = self._build_handler()
        # Bind the ChatbotHelper to the real client so reply_text's session_webhook works.
        self._handler._chatbot_helper.dingtalk_client = self._client
        self._client.register_callback_handler(ChatbotMessage.TOPIC, self._handler)
        await self._client.start()

    def reply(self, incoming_message, text):
        """Reply to a chatbot message using the SDK's session_webhook mechanism."""
        try:
            self._handler._chatbot_helper.reply_text(text, incoming_message)
        except Exception as e:
            logger.error("dingtalk reply failed: %s", e)
