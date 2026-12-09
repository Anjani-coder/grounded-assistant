"""Tests for settings, pricing configuration and tuned thresholds."""

import json

import pytest

from config import Settings, load_tuned_thresholds


def test_defaults_have_no_price_and_no_key():
    settings = Settings()
    assert settings.price_input_per_mtok is None and settings.price_output_per_mtok is None
    assert settings.anthropic_api_key == ""


@pytest.mark.parametrize("bad", [
    {"chunk_size": 10}, {"chunk_overlap": 600}, {"top_k": 0}, {"min_similarity": 1.5},
    {"off_topic_similarity": -0.1}, {"max_tokens": 0}, {"max_question_chars": 3},
])
def test_invalid_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        Settings(**bad)


def test_prices_are_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("PRICE_INPUT_PER_MTOK", "1.5")
    monkeypatch.setenv("PRICE_OUTPUT_PER_MTOK", "7.25")
    settings = Settings.from_env()
    assert settings.price_input_per_mtok == 1.5 and settings.price_output_per_mtok == 7.25


def test_empty_price_variables_mean_not_configured(monkeypatch):
    monkeypatch.setenv("PRICE_INPUT_PER_MTOK", "")
    monkeypatch.setenv("PRICE_OUTPUT_PER_MTOK", "")
    settings = Settings.from_env()
    assert settings.price_input_per_mtok is None and settings.price_output_per_mtok is None


def test_invalid_price_gives_a_clear_error(monkeypatch):
    monkeypatch.setenv("PRICE_INPUT_PER_MTOK", "cheap")
    with pytest.raises(ValueError):
        Settings.from_env()


def test_model_id_is_configurable(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_MODEL", "some-other-model")
    assert Settings.from_env().anthropic_model == "some-other-model"


def test_tuned_thresholds_are_loaded_for_the_matching_embedding_model(tmp_path):
    path = tmp_path / "tuned.json"
    path.write_text(json.dumps({"embedding_model": "m1", "min_similarity": 0.4, "off_topic_similarity": 0.1,
                                "off_topic_overlap": 0.25}), encoding="utf-8")
    assert load_tuned_thresholds("m1", path) == {"min_similarity": 0.4, "off_topic_similarity": 0.1,
                                                 "off_topic_overlap": 0.25}
    assert load_tuned_thresholds("another-model", path) == {}


def test_missing_or_corrupt_tuned_file_is_ignored(tmp_path):
    assert load_tuned_thresholds("m1", tmp_path / "nope.json") == {}
    bad = tmp_path / "bad.json"
    bad.write_text("not json", encoding="utf-8")
    assert load_tuned_thresholds("m1", bad) == {}


def test_database_and_upload_folders_are_configurable(monkeypatch):
    monkeypatch.setenv("CHROMA_DIR", "my_db")
    monkeypatch.setenv("UPLOAD_DIR", "my_uploads")
    settings = Settings.from_env()
    assert settings.chroma_dir == "my_db" and settings.upload_dir == "my_uploads"
