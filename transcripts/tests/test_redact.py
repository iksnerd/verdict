import pytest

from transcripts.redact import redact

B64 = "A" * 20


@pytest.mark.parametrize("kind,secret", [
    ("anthropic_key", "sk-ant-" + "x" * 40),
    ("openai_key", "sk-" + "y" * 40),
    ("github_token", "ghp_" + "z" * 36),
    ("github_token", "gho_" + "z" * 36),
    ("github_token", "ghs_" + "z" * 36),
    ("github_token", "github_pat_" + "z" * 40),
    ("aws_access_key_id", "AKIA" + "Q" * 16),
    ("huggingface_token", "hf_" + "h" * 34),
    ("slack_token", "xoxb-" + "1" * 12 + "-" + "s" * 12),
    ("jwt", "eyJ" + B64 + ".eyJ" + B64 + "." + B64),
])
def test_token_kinds_are_replaced_and_counted(kind, secret):
    text, counts = redact(f"before {secret} after")
    assert text == f"before [REDACTED:{kind}] after"
    assert counts == {kind: 1}


def test_anthropic_key_is_not_double_counted_as_openai():
    _, counts = redact("sk-ant-" + "x" * 40)
    assert counts == {"anthropic_key": 1}


def test_pem_private_key_block_is_replaced_whole():
    pem = "-----BEGIN RSA PRIVATE KEY-----\n" + "M" * 60 + "\n-----END RSA PRIVATE KEY-----"
    text, counts = redact(f"key:\n{pem}\nend")
    assert text == "key:\n[REDACTED:private_key]\nend"
    assert counts == {"private_key": 1}


def test_authorization_bearer_value_is_replaced_keeping_the_header():
    text, counts = redact("Authorization: Bearer abc.def-123")
    assert text == "Authorization: Bearer [REDACTED:bearer_token]"
    assert counts == {"bearer_token": 1}


@pytest.mark.parametrize("raw,expected", [
    ("API_KEY=hunter2", "API_KEY=[REDACTED:env_secret]"),
    ("db_password: hunter2", "db_password: [REDACTED:env_secret]"),
    ("export GITHUB_TOKEN=abc123", "export GITHUB_TOKEN=[REDACTED:env_secret]"),
    ("MY_SECRET=x PASSWD=y", "MY_SECRET=[REDACTED:env_secret] PASSWD=[REDACTED:env_secret]"),
    ('{"api_key":"hunter2"}', '{"api_key":"[REDACTED:env_secret]"}'),
])
def test_env_style_assignment_values_are_replaced_names_kept(raw, expected):
    text, _ = redact(raw)
    assert text == expected


def test_plain_text_is_untouched():
    text = "Run the tests in tests/test_keys.py and read the monkey docs."
    assert redact(text) == (text, {})


def test_counts_accumulate_per_kind():
    _, counts = redact("ghp_" + "a" * 36 + " ghp_" + "b" * 36)
    assert counts == {"github_token": 2}
