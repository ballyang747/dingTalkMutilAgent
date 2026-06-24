import re
from dataclasses import dataclass, field


@dataclass
class Entity:
    start: int
    end: int
    label: str
    text: str


@dataclass
class MaskingResult:
    masked_text: str
    entities: list
    pii_types: set = field(default_factory=set)


# 按 长/强 特征优先 排序；越靠前越先匹配
PATTERNS: list[tuple[str, str]] = [
    ("jwt_token", r"eyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"),
    ("bearer_token", r"Bearer\s+[A-Za-z0-9_-]+"),
    ("api_key", r"(?:sk-|secret=)[A-Za-z0-9_\-]{8,}"),
    ("id_number", r"[1-9]\d{16}[\dXx]"),
    ("bank_card", r"\b[1-9]\d{15,18}\b"),
    ("unified_social_credit_code", r"[0-9A-HJ-NPQRTUWXY]{18}"),
    ("email", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ("phone_number", r"(?:\+?86\s?)?1[3-9]\d{9}"),
    ("landline", r"0\d{2,3}-\d{7,8}"),
    ("url", r"https?://[^\s]+"),
    ("ip_address", r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    ("license_plate", r"[一-龥][A-Z][A-Z0-9]{5}"),
    ("qq_number", r"QQ\s?\d{6,12}"),
    ("wechat_id", r"微信\s?wechat_[A-Za-z0-9_]+"),
    ("dingtalk_user_id", r"ding_userId\s?[A-Za-z0-9_]+"),
    ("employee_id", r"工号\s?[A-Z]?\d{3,8}"),
    ("customer_id", r"客户号\s?[A-Z0-9-]+"),
    ("order_id", r"订单号\s?[A-Z0-9-]+"),
    ("password", r"密码\s?[A-Za-z0-9_\-]{4,}"),
    ("person", r"(?:我是|我叫|姓名[::])\s*[一-龥]{2,4}"),
    ("address", r"(?:住在|地址[::])\s*[一-龥]{2,}(?:省|市|区|县|镇|村|路|街)"),
]

_COMPILED = [(label, re.compile(p)) for label, p in PATTERNS]

# JSON 粗判
_JSON_RE = re.compile(r"^\s*[\{\[]")


class PIIMasker:
    def __init__(self, use_gliner: bool = False, gliner_model_path: str | None = None,
                 enabled: bool = True):
        # When disabled, mask() is a no-op and GLiNER is never loaded — this is
        # the path weak-hardware deploys take (ENABLE_PII_MASKING=false), so
        # torch/GLiNER must not be imported at all.
        self.enabled = enabled
        self.use_gliner = use_gliner and enabled
        self.gliner_model_path = gliner_model_path
        self._gliner = None
        if self.use_gliner:
            self._load_gliner()

    def _load_gliner(self):
        try:
            from gliner import GLiNER
            # gliner>=0.2.2 replaced GLiNER(model=...) with from_pretrained(model_id),
            # which accepts a HuggingFace id or a local model directory.
            self._gliner = GLiNER.from_pretrained(self.gliner_model_path)
        except Exception as e:  # 降级为纯正则
            import logging
            logging.getLogger(__name__).warning("GLiNER load failed, fallback to regex-only: %s", e)
            self.use_gliner = False
            self._gliner = None

    def mask(self, text: str, skip_json: bool = True) -> MaskingResult:
        if not self.enabled or not text:
            return MaskingResult(text or "", [], set())
        if skip_json and _JSON_RE.match(text.strip()):
            return MaskingResult(text, [], set())

        entities = self._regex_detect(text)
        if self.use_gliner and self._gliner is not None:
            for ent in self._gliner_detect(text):
                if not self._overlaps(entities, ent):
                    entities.append(ent)

        entities.sort(key=lambda e: (e.start, -(e.end - e.start)))
        entities = self._dedupe_overlap(entities)
        entities.sort(key=lambda e: e.start, reverse=True)

        masked = text
        for ent in entities:
            masked = masked[:ent.start] + f"[{ent.label.upper()}]" + masked[ent.end:]

        return MaskingResult(
            masked_text=masked,
            entities=entities,
            pii_types={e.label for e in entities},
        )

    def _regex_detect(self, text: str) -> list[Entity]:
        found = []
        for label, pat in _COMPILED:
            for m in pat.finditer(text):
                found.append(Entity(m.start(), m.end(), label, m.group()))
        return found

    def _gliner_detect(self, text: str) -> list[Entity]:
        labels = ["name", "first name", "last name", "location address", "address"]
        label_map = {"name": "person", "first name": "person",
                     "last name": "person", "location address": "address", "address": "address"}
        ents = self._gliner.predict_entities(text, labels, threshold=0.25)
        return [Entity(e["start"], e["end"], label_map.get(e["label"], "person"), e["text"]) for e in ents]

    @staticmethod
    def _overlaps(existing: list[Entity], new: Entity) -> bool:
        return any(not (new.end <= e.start or new.start >= e.end) for e in existing)

    @staticmethod
    def _dedupe_overlap(sorted_ents: list[Entity]) -> list[Entity]:
        result = []
        for ent in sorted_ents:
            if not PIIMasker._overlaps(result, ent):
                result.append(ent)
        return result


import functools


@functools.lru_cache(maxsize=8)
def get_pii_masker(model_path: str | None = None, use_gliner: bool | None = None) -> "PIIMasker":
    """Build the PII masker from settings.

    - ``ENABLE_PII_MASKING=false`` → no-op masker (no regex, no GLiNER, no torch).
    - ``PII_USE_GLINER=false`` (masking on) → regex-only, GLiNER/torch not loaded.
    """
    from config import get_settings
    s = get_settings()
    path = model_path or s.pii_model_path
    enabled = s.enable_pii_masking
    gliner = s.pii_use_gliner if use_gliner is None else use_gliner
    return PIIMasker(use_gliner=gliner, gliner_model_path=path, enabled=enabled)
