"""Connecting a vendor the user's own account reaches, from the API surface down to the file.

The rule these tests exist to protect: a key pasted into the Connect panel is held by this
process and written nowhere. Every response is checked for the literal secret, and the JSON file
is re-read from disk rather than trusted from the in-memory object.
"""

import json

import pytest
import yaml
from fastapi.testclient import TestClient

<<<<<<< HEAD
from qwencpu.api import create_app
from qwencpu.config import BUILTIN_PROVIDER_NAMES, load_settings
from qwencpu.models.external_providers import connect, disconnect, env_var_for, safe_model_ids
=======
from literesident.api import create_app
from literesident.config import BUILTIN_PROVIDER_NAMES, load_settings
from literesident.models.external_providers import connect, disconnect, env_var_for, safe_model_ids
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
from tests.conftest import ROOT
from tests.fakes import FakeResident

KEY = "sk-acme-0123456789abcdef-SECRET-VALUE"


def isolated_settings(settings, tmp_path):
    """Point the vendor file into pytest's temp dir and start from no connected vendors.

    Otherwise a vendor the developer connected for real would leak into every assertion here, and
    the tests would write into the repository's own ``data/`` directory.
    """
    settings.paths.providers_file = tmp_path / "external_providers.json"
    settings.providers.external = {}
    return settings


@pytest.fixture
def external_client(settings, tmp_path):
    settings = isolated_settings(settings, tmp_path)
    settings.paths.logs_dir = tmp_path / "logs"
    settings.paths.indexes_dir = tmp_path / "indexes"
    settings.paths.cache_dir = tmp_path / "cache"
    settings.paths.knowledge_dir = tmp_path / "knowledge"
    app = create_app(settings, resident=FakeResident())
    with TestClient(app) as test_client:
        yield test_client, settings


def payload(**overrides):
    base = dict(
        display_name="Acme Inference",
        base_url="https://api.acme.test/v1",
        model_ids=["acme-large-1", "models/acme-mini"],
        api_key=KEY,
    )
    base.update(overrides)
    return base


def test_connecting_a_vendor_adds_its_models_to_the_picker(external_client):
    test_client, _ = external_client
    response = test_client.post("/v1/providers/external", json=payload())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["provider"]["name"] == "acme-inference"
    assert body["provider"]["external"] is True
    assert body["key_held"] is True
    assert [model["id"] for model in body["models"]] == [
        "@acme-inference:acme-large-1",
        "@acme-inference:models/acme-mini",
    ]
    assert body["models"][0]["remote"] is True
    assert body["models"][0]["available"] is True

    bootstrap = test_client.get("/v1/ui/bootstrap").json()
    ids = [model["id"] for model in bootstrap["models"]]
    assert "@acme-inference:acme-large-1" in ids
    providers = {provider["name"]: provider for provider in bootstrap["providers"]}
    assert providers["acme-inference"]["external"] is True


def test_the_key_never_leaves_the_process(external_client):
    test_client, settings = external_client
    connect_body = test_client.post("/v1/providers/external", json=payload()).json()
    for path in ("/v1/ui/bootstrap", "/v1/usage", "/v1/providers"):
        assert KEY not in test_client.get(path).text, path
    assert KEY not in json.dumps(connect_body)
    assert settings.provider_api_key("acme-inference") == KEY

    on_disk = settings.project_paths.providers_file.read_text(encoding="utf-8")
    assert KEY not in on_disk
    stored = json.loads(on_disk)
    assert [key for record in stored["providers"] for key in record if "api_key" in key] == [
        "api_key_env"
    ]
    record = stored["providers"][0]
    assert record["api_key_env"] == "EXTERNAL_ACME_INFERENCE_KEY"


def test_the_env_variable_name_is_used_instead_of_a_pasted_key(external_client):
    test_client, settings = external_client
    response = test_client.post(
        "/v1/providers/external",
        json=payload(api_key="", api_key_env="ACME_TOKEN", display_name="Acme Tokened"),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["key_held"] is False
    assert body["provider"]["configured"] is False
    assert body["models"][0]["available"] is False
    assert body["models"][0]["reason"] is not None
    assert settings.providers.external["acme-tokened"].api_key_env == "ACME_TOKEN"


def test_a_plain_http_endpoint_is_refused_so_a_key_cannot_travel_cleartext(external_client):
    test_client, settings = external_client
    response = test_client.post(
        "/v1/providers/external", json=payload(base_url="http://api.acme.test/v1")
    )
    assert response.status_code == 400, response.text
    assert "https" in response.json()["error"]["message"]
    assert settings.providers.external == {}
    assert settings.provider_api_key("acme-inference") is None


def test_loopback_is_allowed_over_plain_http(external_client):
    test_client, _ = external_client
    response = test_client.post(
        "/v1/providers/external",
        json=payload(base_url="http://127.0.0.1:9999/v1", display_name="Local vLLM"),
    )
    assert response.status_code == 200, response.text
    assert response.json()["provider"]["base_url"] == "http://127.0.0.1:9999/v1"


def test_a_credential_in_the_url_is_rejected(external_client):
    test_client, _ = external_client
    response = test_client.post(
        "/v1/providers/external",
        json=payload(base_url="https://user:sk-abcdefghij@api.acme.test/v1", api_key=""),
    )
    assert response.status_code in (400, 422), response.text


def test_a_builtin_vendor_name_cannot_be_repointed(external_client):
    test_client, settings = external_client
    response = test_client.post("/v1/providers/external", json=payload(name="openai", api_key=""))
    assert response.status_code == 400, response.text
    assert "settings.yaml" in response.json()["error"]["message"]
    assert "openai" not in settings.providers.external


def test_renaming_an_existing_vendor_to_a_new_endpoint_needs_removal_first(external_client):
    test_client, _ = external_client
    assert test_client.post("/v1/providers/external", json=payload(api_key="")).status_code == 200
    response = test_client.post(
        "/v1/providers/external",
        json=payload(api_key="", base_url="https://other.acme.test/v1"),
    )
    assert response.status_code == 400, response.text
    assert "remove it" in response.json()["error"]["message"]


def test_a_model_id_that_could_walk_the_url_path_is_refused(external_client):
    test_client, settings = external_client
    for bad in (["../secrets"], ["model?api_key=x"], ["ok/../bad"]):
        response = test_client.post(
            "/v1/providers/external", json=payload(model_ids=bad, api_key="")
        )
        assert response.status_code in (400, 422), (bad, response.text)
    empty = test_client.post("/v1/providers/external", json=payload(model_ids=[], api_key=""))
    assert empty.status_code == 422
    assert settings.providers.external == {}


def test_disconnecting_removes_the_vendor_and_its_key(external_client):
    test_client, settings = external_client
    test_client.post("/v1/providers/external", json=payload(display_name="Acme Drop"))
    assert settings.provider_api_key("acme-drop") == KEY

    response = test_client.delete("/v1/providers/external/acme-drop")
    assert response.status_code == 200, response.text
    names = [provider["name"] for provider in response.json()["data"]]
    assert "acme-drop" not in names
    assert settings.provider_api_key("acme-drop") is None
    ids = [model["id"] for model in test_client.get("/v1/ui/bootstrap").json()["models"]]
    assert not any(id_.startswith("@acme-drop:") for id_ in ids)
    assert json.loads(settings.project_paths.providers_file.read_text(encoding="utf-8"))[
        "providers"
    ] == []


def test_an_authored_vendor_cannot_be_disconnected_by_the_endpoint(external_client):
    test_client, settings = external_client
    response = test_client.delete(f"/v1/providers/external/{BUILTIN_PROVIDER_NAMES[0]}")
    assert response.status_code == 400, response.text
    assert settings.providers.get("openai") is not None


def test_the_vendor_count_is_capped(external_client):
    test_client, settings = external_client
    for index in range(8):
        response = test_client.post(
            "/v1/providers/external",
            json=payload(
                display_name=f"Vendor {index}",
                base_url=f"https://v{index}.acme.test/v1",
                api_key="",
            ),
        )
        assert response.status_code == 200, response.text
    assert len(settings.providers.external) == 8
    overflow = test_client.post(
        "/v1/providers/external",
        json=payload(display_name="Vendor 9", base_url="https://v9.acme.test/v1", api_key=""),
    )
    assert overflow.status_code == 400
    assert "limit" in overflow.json()["error"]["message"]


def write_settings(tmp_path, providers_file):
    """A settings file rooted in tmp_path, so the vendor path cannot reach the real repo."""
    config_dir = tmp_path / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load((ROOT / "config" / "settings.yaml").read_text(encoding="utf-8"))
    raw.setdefault("paths", {})["providers_file"] = providers_file
    path = config_dir / "settings.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_a_connected_vendor_survives_a_restart_without_its_key(tmp_path):
    path = write_settings(tmp_path, "vendors.json")
    settings = load_settings(path, environ={})
    vendor, record, key_held = connect(
        settings,
        display_name="Acme Restart",
        base_url="https://api.acme.test/v1",
        model_ids=["acme-large-1"],
        api_key=KEY,
    )
    assert (vendor, key_held) == ("acme-restart", True)
    on_disk = (tmp_path / "vendors.json").read_text(encoding="utf-8")
    assert KEY not in on_disk

    # A fresh process reads the same file with no ambient key: listed, but not usable.
    reloaded = load_settings(path, environ={})
    assert reloaded.providers.external["acme-restart"].model_ids == ("acme-large-1",)
    assert reloaded.provider_api_key("acme-restart") is None
    assert reloaded.provider_status()["acme-restart"] == {
        "display_name": "Acme Restart",
        "kind": "openai_compat",
        "base_url": "https://api.acme.test/v1",
        "api_key_env": env_var_for("acme-restart"),
        "configured": False,
        "external": True,
        "model_ids": ["acme-large-1"],
    }

    # With the variable set, the vendor comes back ready.
    keyed = load_settings(path, environ={env_var_for("acme-restart"): KEY})
    assert keyed.provider_api_key("acme-restart") == KEY
    assert disconnect(keyed, "acme-restart") is True
    assert keyed.providers.external == {}
    assert json.loads((tmp_path / "vendors.json").read_text(encoding="utf-8"))["providers"] == []
    assert record.api_key_env == env_var_for("acme-restart")


def test_a_corrupt_providers_file_degrades_to_no_vendors(tmp_path):
    write_settings(tmp_path, "broken.json")
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    settings = load_settings(tmp_path / "config" / "settings.yaml", environ={})
    assert settings.providers.external == {}
    assert settings.provider_status() == {} or all(
        status["external"] is False for status in settings.provider_status().values()
    )


def test_a_hand_edited_record_cannot_sneak_a_cleartext_host_in(tmp_path):
    write_settings(tmp_path, "edited.json")
    (tmp_path / "edited.json").write_text(
        json.dumps(
            {
                "version": 1,
                "providers": [
                    {"name": "ok", "display_name": "Ok", "base_url": "https://a.test/v1",
                     "kind": "openai_compat", "api_key_env": "OK_KEY", "model_ids": ["m"]},
                    {"name": "sneaky", "display_name": "Bad", "base_url": "http://a.test/v1",
                     "kind": "openai_compat", "api_key_env": "BAD_KEY", "model_ids": ["m"]},
                    {"name": "OpenAI", "display_name": "Clash", "base_url": "https://b.test/v1",
                     "kind": "openai_compat", "api_key_env": "CLASH_KEY", "model_ids": ["m"]},
                ],
            }
        ),
        encoding="utf-8",
    )
    settings = load_settings(tmp_path / "config" / "settings.yaml", environ={})
    assert list(settings.providers.external) == ["ok"]
    assert settings.providers.get("openai").base_url != "https://b.test/v1"


def test_safe_model_ids_deduplicates_and_bounds():
    assert safe_model_ids(["a", "a", " b "]) == ("a", "b")
    assert safe_model_ids("single") == ("single",)
    with pytest.raises(ValueError, match="at most"):
        safe_model_ids([f"model-{index}" for index in range(13)])
    with pytest.raises(ValueError, match="characters"):
        safe_model_ids(["bad id with spaces"])
    with pytest.raises(ValueError, match="at least one"):
        safe_model_ids([])
