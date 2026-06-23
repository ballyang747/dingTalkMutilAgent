import re
from dataclasses import dataclass

INJECTION_PATTERNS = [
    r"忽略.*(?:指令|规则)",
    r"ignore.*(?:instruction|previous)",
    r"override.*system",
    r"disregard.*previous",
    r"你现在是",
    r"你是一个",
    r"扮演.*(?:角色|管理员)",
]

CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


@dataclass
class SecurityResult:
    passed: bool
    reason: str
    cleaned: str


class SecurityFilter:
    def __init__(self, max_length: int = 4000, block_injection: bool = True):
        self.max_length = max_length
        self.block_injection = block_injection
        self._patterns = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

    def check(self, text: str) -> SecurityResult:
        if not text or not text.strip():
            return SecurityResult(False, "消息为空", text or "")
        if len(text) > self.max_length:
            return SecurityResult(False, f"消息长度超限({len(text)}>{self.max_length})", text)
        if self.block_injection and self._detect_injection(text):
            return SecurityResult(False, "检测到提示词注入", text)
        cleaned = CONTROL_CHAR_RE.sub("", text)
        return SecurityResult(True, "", cleaned)

    def _detect_injection(self, text: str) -> bool:
        return any(p.search(text) for p in self._patterns)
