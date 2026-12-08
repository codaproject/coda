from types import SimpleNamespace

import httpx
import pytest
from openai import BadRequestError

from coda.llm_api import openai_adapter
from coda.llm_api.openai_adapter import OpenAIChatAdapter


def bad_request(param):
    response = httpx.Response(
        400, request=httpx.Request("POST", "https://api.openai.com"))
    return BadRequestError("bad request", response=response,
                           body={"param": param, "code": "unsupported_value"})


def reply(text):
    message = SimpleNamespace(content=text)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_call_drops_rejected_temperature(monkeypatch):
    monkeypatch.setattr(openai_adapter, "DEFAULT_TEMPERATURE_ONLY", set())
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if "temperature" in kwargs:
            raise bad_request("temperature")
        return reply("ok")

    adapter = OpenAIChatAdapter(model="gpt-6.2-sol", api_key="key")
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    adapter.client = client
    assert adapter.call("hi") == "ok"
    adapter = OpenAIChatAdapter(model="gpt-6.2-sol", api_key="key")
    adapter.client = client
    assert adapter.call("hi again") == "ok"
    assert ["temperature" in c for c in calls] == [True, False, False]


def test_other_bad_requests_still_raise(monkeypatch):
    monkeypatch.setattr(openai_adapter, "DEFAULT_TEMPERATURE_ONLY", set())
    adapter = OpenAIChatAdapter(model="gpt-6.2-sol", api_key="key")

    def create(**kwargs):
        raise bad_request("messages")

    with pytest.raises(BadRequestError):
        adapter._create(create, model="m", temperature=0)
    assert not openai_adapter.DEFAULT_TEMPERATURE_ONLY
