from __future__ import annotations

import importlib
from dataclasses import dataclass

import pandas as pd

from src.models import ResumeScore


@dataclass
class FakeUpload:
    name: str
    data: bytes

    def getvalue(self) -> bytes:
        return self.data


def test_app_imports_cleanly() -> None:
    module = importlib.import_module("app")

    assert hasattr(module, "main")
    assert hasattr(module, "run_screening_pipeline")


def test_run_screening_pipeline_works_with_mocked_dependencies(monkeypatch) -> None:
    app = importlib.import_module("app")

    uploads = [
        FakeUpload(name="good.pdf", data=b"good-bytes"),
        FakeUpload(name="broken.pdf", data=b"broken-bytes"),
    ]

    def fake_extract(file_bytes: bytes, filename: str) -> str:
        if file_bytes == b"broken-bytes":
            raise ValueError("Unreadable PDF")
        return "Extracted resume text"

    def fake_score(jd_text, resumes, model):
        assert jd_text == "JD content"
        assert model == "mock-model"
        assert len(resumes) == 2
        assert resumes[0].filename == "good.pdf"
        assert resumes[0].text == "Extracted resume text"
        assert resumes[0].error is None
        assert resumes[1].filename == "broken.pdf"
        assert resumes[1].error == "Unreadable PDF"

        return [
            ResumeScore(
                filename="good.pdf",
                ats_score=83.2,
                global_similarity=0.82,
                coverage_similarity=0.84,
                rank=1,
                error=None,
            ),
            ResumeScore(
                filename="broken.pdf",
                ats_score=0.0,
                global_similarity=0.0,
                coverage_similarity=0.0,
                rank=None,
                error="Unreadable PDF",
            ),
        ]

    monkeypatch.setattr(app, "extract_text", fake_extract)
    monkeypatch.setattr(app, "score_resumes", fake_score)

    result_df = app.run_screening_pipeline("JD content", uploads, model="mock-model")

    assert isinstance(result_df, pd.DataFrame)
    assert result_df["filename"].tolist() == ["good.pdf", "broken.pdf"]
    assert result_df["error"].tolist() == [None, "Unreadable PDF"]


def test_load_embedding_model_uses_local_offline_cache(monkeypatch, tmp_path) -> None:
    app = importlib.import_module("app")
    cache_dir = tmp_path / "model-cache"
    monkeypatch.setenv("IB_ATS_MODEL_CACHE_DIR", str(cache_dir))

    captured = {}

    class FakeModel:
        pass

    def fake_sentence_transformer(model_name, cache_folder=None, local_files_only=None):
        captured["model_name"] = model_name
        captured["cache_folder"] = cache_folder
        captured["local_files_only"] = local_files_only
        return FakeModel()

    monkeypatch.setattr(app, "SentenceTransformer", fake_sentence_transformer)

    model = app.load_embedding_model()

    assert isinstance(model, FakeModel)
    assert captured["model_name"] == "all-MiniLM-L6-v2"
    assert captured["cache_folder"] == str(cache_dir)
    assert captured["local_files_only"] is True



def test_upload_layout_css_matches_frontend_update_spec() -> None:
    app = importlib.import_module("app")

    assert ".upload-card-grid" in app._CSS
    assert "[data-testid=\"stHorizontalBlock\"]:has(.upload-card)" in app._CSS
    assert "> [data-testid=\"stColumn\"]" in app._CSS
    assert "width: 100% !important" in app._CSS
    assert "min-width: 0 !important" in app._CSS
    assert "gap: 32px" in app._CSS
    assert ".submit-progress-hint" in app._CSS
    assert '[data-testid="stFileUploaderDropzone"]' in app._CSS
    assert 'div[data-testid="stFileUploaderDropzone"]' not in app._CSS



def test_loading_cta_markup_includes_spinner_and_label() -> None:
    app = importlib.import_module("app")

    html = app._loading_cta_html()

    assert "loading-cta" in html
    assert "loading-cta-spinner" in html
    assert "Analyzing..." in html



def test_candidate_name_html_escapes_user_filename() -> None:
    app = importlib.import_module("app")

    html = app._candidate_name_html("<img src=x onerror=alert(1)>.pdf")

    assert "&lt;img src=x onerror=alert(1)&gt;.pdf" in html
    assert "<img" not in html
