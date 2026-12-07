"""Testes unitarios para ingestao de API publica e extracao Pydantic (public_api_extractor)."""

import json

import pytest

import public_api_extractor


def test_strip_html_removes_tags_and_entities() -> None:
    raw = "<p>Senior <b>Python</b> &amp; AI Engineer</p><br>Remote"
    assert public_api_extractor.strip_html(raw) == "Senior Python & AI Engineer Remote"


def test_fetch_arbeitnow_jobs_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    class FakeResp:
        status_code = 200
        headers = {"content-type": "application/json"}

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "data": [
                    {
                        "title": "AI Engineer",
                        "company_name": "LabCo",
                        "description": "<p>Python</p>",
                    },
                    {
                        "title": "Data Analyst",
                        "company_name": "DataCo",
                        "description": "<p>SQL</p>",
                    },
                ]
            }

    monkeypatch.setattr(public_api_extractor.httpx, "get", lambda url, timeout: FakeResp())

    # Act
    jobs, meta = public_api_extractor.fetch_arbeitnow_jobs(limit=1)

    # Assert
    assert meta["status_code"] == 200
    assert meta["total_returned_api"] == 2
    assert len(jobs) == 1
    assert jobs[0]["title"] == "AI Engineer"


def test_run_extraction_pipeline_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    fake_json = json.dumps(
        {
            "resumo_curto": "Vaga focada em engenharia de IA com Python.",
            "cargo_normalizado": "Engenheiro de IA",
            "area_principal": "dados_ia",
            "modalidade": "remoto",
            "senioridade": "pleno",
            "principais_skills": ["Python", "SQL", "LLM"],
        }
    )
    monkeypatch.setattr(
        public_api_extractor,
        "extract_single_job",
        lambda job, model, num_ctx=4096: (fake_json, 1.25),
    )
    jobs = [{"title": "AI Engineer", "company_name": "LabCo", "url": "https://example.com"}]

    # Act
    report = public_api_extractor.run_extraction_pipeline(jobs, model="qwen2.5:3b")

    # Assert
    assert report["jobs_processed"] == 1
    assert report["valid_json_pct"] == 100.0
    assert report["items"][0]["extracted"]["area_principal"] == "dados_ia"
