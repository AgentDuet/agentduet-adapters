"""GeminiLive-specific tests.

Guards a real bug found empirically (2026-08-05): audio generation and the
output_audio_transcription text draw from separate token budgets on Gemini Live. Leaving
max_output_tokens unset silently truncates the TRANSCRIPT partway through a longer reply
(confirmed ~20-25 words in) while the AUDIO the caller hears keeps playing in full — so the
bug is invisible in the call itself and only shows up in anything that reads TranscriptDelta
(logging, guardrails). Config-only fix, so a config-only test is what catches a regression.
"""

import pytest

from agentduet_adapters import gemini
from agentduet_adapters.gemini import GeminiLive

# Config-only tests: the client needs a key value but never connects here, so a placeholder
# keeps them independent of the developer's environment (CI has no GEMINI_API_KEY).
DUMMY_KEY = "placeholder-not-a-real-key"


def test_max_output_tokens_is_set_generously_by_default():
    # Must be set to SOMETHING non-trivial, or the transcript-truncation bug is back.
    live_config = GeminiLive(api_key=DUMMY_KEY)._live_config()
    assert live_config.max_output_tokens is not None
    assert live_config.max_output_tokens >= 4096


def test_max_output_tokens_is_configurable():
    live_config = GeminiLive(api_key=DUMMY_KEY, max_output_tokens=2048)._live_config()
    assert live_config.max_output_tokens == 2048


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [({}, "v1beta"), ({"api_version": "v1alpha"}, "v1alpha")],
    ids=["default", "custom"],
)
def test_api_version_is_passed_to_client(monkeypatch, kwargs, expected):
    # BidiGenerateContent is not served on v1; google-genai>=3 defaults to v1 and fails
    # the live WebSocket handshake with HTTP 404 unless v1beta is pinned.
    captured: dict = {}

    def fake_client(**client_kwargs):
        captured.update(client_kwargs)

    monkeypatch.setattr(gemini.genai, "Client", fake_client)
    GeminiLive(api_key=DUMMY_KEY, **kwargs)
    assert captured["http_options"].api_version == expected
