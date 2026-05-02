from tradingagents.llm_clients.openai_client import OpenAIClient


def _chat_openai_base_url(llm) -> str:
    return str(llm.client._client.base_url)


def test_ollama_client_honors_configured_base_url():
    llm = OpenAIClient(
        "gemma4:31b",
        base_url="http://ollama:11434/v1",
        provider="ollama",
    ).get_llm()

    assert _chat_openai_base_url(llm) == "http://ollama:11434/v1/"


def test_cli_ollama_provider_uses_ollama_base_url_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama:11434/v1")

    from cli import utils

    def select_ollama_choice(_message, choices, **_kwargs):
        ollama_choice = next(choice for choice in choices if choice.value[0] == "ollama")

        class Prompt:
            def ask(self):
                return ollama_choice.value

        return Prompt()

    monkeypatch.setattr(utils.questionary, "select", select_ollama_choice)

    provider, base_url = utils.select_llm_provider()

    assert provider == "ollama"
    assert base_url == "http://ollama:11434/v1"
