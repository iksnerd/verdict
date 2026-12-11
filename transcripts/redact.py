import re
from collections import Counter

_SECRET_NAME = r"[A-Za-z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD)[A-Za-z0-9_]*"

# Order matters: specific token shapes run before the generic env-style rule,
# which skips values that are already replaced.
_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)),
    ("bearer_token", re.compile(r"(?P<prefix>Authorization:\s*Bearer\s+)(?P<secret>\S+)", re.I)),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("github_token", re.compile(r"\b(?:gh[pos]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})")),
    ("aws_access_key_id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("slack_token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    (
        "env_secret",
        re.compile(
            rf"""(?P<prefix>\b{_SECRET_NAME}["']?\s*[=:]\s*["']?)(?P<secret>(?!\[REDACTED)[^\s"',;]+)""",
            re.I,
        ),
    ),
)


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Replace secrets by pattern. Not guaranteed complete."""
    counts: Counter[str] = Counter()
    for kind, pattern in _RULES:

        def replace(match: re.Match[str], kind: str = kind) -> str:
            counts[kind] += 1
            return (match.groupdict().get("prefix") or "") + f"[REDACTED:{kind}]"

        text = pattern.sub(replace, text)
    return text, dict(counts)
