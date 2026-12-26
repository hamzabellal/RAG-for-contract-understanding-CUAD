import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from ragas.cost import TokenUsage

from src.components import evaluation
from src.components.evaluation import METRIC_NAMES, Evaluator, generation_prompts
from src.components.prompts import PROMPT_VERSIONS
from src.exception import CustomException


def make_evaluator(tmp_path=None, seed_scores_path=None, batch_size=2):
    folder = tmp_path or Path("unused")
    config = SimpleNamespace(
        judge_model_name="judge-model",
        judge_embeddings_model_name="embed-model",
        batch_size=batch_size,
        judge_input_price_per_mtok=1.0,
        judge_output_price_per_mtok=5.0,
        judge_cache_path=folder / "judge_cache.json",
        judge_usage_path=folder / "judge_usage.json",
        ragas_scores_path=folder / "ragas_scores.json",
        summary_global_path=folder / "summary_global.json",
        summary_by_category_path=folder / "summary_by_category.json",
        negative_report_path=folder / "negative_report.json",
        answer_metrics_path=folder / "answer_metrics.json",
        full_data_path=folder / "full_data.jsonl.gz",
        seed_scores_path=seed_scores_path,
    )
    evaluator = Evaluator(config=config, generator=None)
    evaluator.ragas_llm = evaluator.ragas_embeddings = evaluator.run_config = None
    evaluator.metrics = []
    return evaluator


def result(i, answer=None):
    return {"title": f"c{i}", "question": f"q{i}", "category": "A" if i % 2 else "B",
            "answer": answer or f"answer {i}", "contexts": [f"chunk {i}"], "ground_truth": f"gt {i}"}


class FakeJudge:
    """Stands in for ragas.evaluate: scores = len(response) / 100, 100 input and 10 output tokens per sample."""

    def __init__(self, fail_on_call=None):
        self.calls = []
        self.fail_on_call = fail_on_call

    def __call__(self, dataset, **kwargs):
        self.calls.append(len(dataset))
        if self.fail_on_call == len(self.calls):
            raise RuntimeError("judge down")
        samples = dataset.to_list()
        scores = pd.DataFrame([{name: len(s["response"]) / 100 for name in METRIC_NAMES} for s in samples])
        n = len(samples)
        return SimpleNamespace(to_pandas=lambda: scores,
                               total_tokens=lambda: TokenUsage(input_tokens=100 * n, output_tokens=10 * n))


@pytest.fixture
def judge(monkeypatch):
    fake = FakeJudge()
    monkeypatch.setattr(evaluation, "evaluate", fake)
    monkeypatch.setattr(evaluation.mlflow, "log_metrics", lambda *args, **kwargs: None)
    return fake


# testing stratified_samples function
def test_caps_at_n_samples():
    evaluator = make_evaluator()
    pool = pd.DataFrame({"title": ["c1", "c2", "c3"], "category": ["A", "A", "A"]})
    result = evaluator.stratified_samples(pool, n_samples=2)
    assert len(result) == 2

def test_returns_all_when_fewer_than_n_samples():
    evaluator = make_evaluator()
    pool = pd.DataFrame({"title": ["c1", "c2"], "category": ["B", "B"]})
    result = evaluator.stratified_samples(pool, n_samples=5)
    assert len(result) == 2

def test_respects_each_category_independently():
    evaluator = make_evaluator()
    pool = pd.DataFrame({
        "title": ["c1", "c2", "c3", "c4", "c5"],
        "category": ["A", "A", "A", "B", "B"],
    })
    result = evaluator.stratified_samples(pool, n_samples=2)
    counts = result["category"].value_counts()
    assert counts["A"] == 2
    assert counts["B"] == 2


# testing judge_key function
def test_judge_key_changes_with_every_judge_input():
    evaluator = make_evaluator()
    sample = {"user_input": "q", "response": "a", "retrieved_contexts": ["c"], "reference": "r"}
    key = evaluator.judge_key(sample)
    assert evaluator.judge_key(dict(sample)) == key
    for name, value in [("user_input", "q2"), ("response", "a2"), ("retrieved_contexts", ["c", "d"]), ("reference", "r2")]:
        assert evaluator.judge_key({**sample, name: value}) != key

def test_judge_key_changes_with_cache_version(monkeypatch):
    evaluator = make_evaluator()
    sample = {"user_input": "q", "response": "a", "retrieved_contexts": ["c"], "reference": "r"}
    key = evaluator.judge_key(sample)
    monkeypatch.setattr(evaluation, "JUDGE_CACHE_VERSION", evaluation.JUDGE_CACHE_VERSION + 1)
    assert evaluator.judge_key(sample) != key


# testing evaluate_positive function
def test_evaluate_positive_judges_in_batches_and_tracks_cost(tmp_path, judge):
    evaluator = make_evaluator(tmp_path, batch_size=2)
    _, summary, _, report = evaluator.evaluate_positive([result(i) for i in range(3)])
    assert judge.calls == [2, 1]
    assert report["from_cache"] == 0 and report["judged_now"] == 3
    assert (report["input_tokens"], report["output_tokens"]) == (300, 30)
    assert report["cost_usd"] == pytest.approx(300 * 1e-6 + 30 * 5e-6)
    assert summary["faithfulness"] == pytest.approx(len("answer 0") / 100)

def test_evaluate_positive_reuses_the_cache(tmp_path, judge):
    evaluator = make_evaluator(tmp_path)
    results = [result(i) for i in range(3)]
    evaluator.evaluate_positive(results)
    _, _, _, report = evaluator.evaluate_positive(results)
    assert judge.calls == [2, 1]
    assert report["from_cache"] == 3 and report["judged_now"] == 0
    assert report["cost_usd"] == 0 and report["input_tokens"] == 0
    assert report["judged_total"] == 3
    assert report["cost_usd_total"] == pytest.approx(300 * 1e-6 + 30 * 5e-6)

def test_evaluate_positive_only_judges_changed_answers(tmp_path, judge):
    evaluator = make_evaluator(tmp_path)
    evaluator.evaluate_positive([result(i) for i in range(3)])
    _, _, _, report = evaluator.evaluate_positive([result(0), result(1, "a new answer"), result(2)])
    assert report["judged_now"] == 1 and report["from_cache"] == 2

def test_evaluate_positive_keeps_order_and_the_scores_format(tmp_path, judge):
    evaluator = make_evaluator(tmp_path)
    results = [result(i) for i in range(3)]
    evaluator.evaluate_positive(results)
    rows = json.loads((tmp_path / "ragas_scores.json").read_text())
    assert [r["title"] for r in rows] == ["c0", "c1", "c2"]
    assert set(rows[0]) == {"title", "category", "user_input", "response", "retrieved_contexts", "reference", *METRIC_NAMES}

def test_evaluate_positive_ignores_error_answers(tmp_path, judge):
    evaluator = make_evaluator(tmp_path)
    df, _, _, report = evaluator.evaluate_positive([result(0), result(1, "[ERROR: Timeout]")])
    assert len(df) == 1 and report["judged_now"] == 1

def test_evaluate_positive_resumes_after_a_failed_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation.mlflow, "log_metrics", lambda *args, **kwargs: None)
    evaluator = make_evaluator(tmp_path, batch_size=2)
    results = [result(i) for i in range(4)]
    monkeypatch.setattr(evaluation, "evaluate", FakeJudge(fail_on_call=2))
    with pytest.raises(CustomException):
        evaluator.evaluate_positive(results)
    retry = FakeJudge()
    monkeypatch.setattr(evaluation, "evaluate", retry)
    _, _, _, report = evaluator.evaluate_positive(results)
    assert retry.calls == [2]
    assert report["from_cache"] == 2 and report["judged_now"] == 2

def test_evaluate_positive_seeds_the_cache_from_existing_scores(tmp_path, judge):
    results = [result(i) for i in range(3)]
    seed_rows = [{"user_input": r["question"], "response": r["answer"], "retrieved_contexts": r["contexts"],
                  "reference": r["ground_truth"], **{name: 0.5 for name in METRIC_NAMES}} for r in results]
    seed_path = tmp_path / "october_scores.json"
    seed_path.write_text(json.dumps(seed_rows))
    evaluator = make_evaluator(tmp_path, seed_scores_path=seed_path)
    _, summary, _, report = evaluator.evaluate_positive(results)
    assert judge.calls == []
    assert report["from_cache"] == 3 and report["judged_now"] == 0
    assert summary == {name: 0.5 for name in METRIC_NAMES}
    assert (tmp_path / "judge_cache.json").exists() and (tmp_path / "judge_usage.json").exists()


# testing evaluate_negative function
def test_evaluate_negative_counts_outcomes(tmp_path):
    evaluator = make_evaluator(tmp_path)
    answers = ["This clause is not present in this contract.", "Section 5 applies.",
               "Section 5. This clause is not present in this contract.", "[ERROR: Timeout]"]
    report = evaluator.evaluate_negative([{"answer": a, "contexts": ["Section 5 applies."]} for a in answers])
    assert report == {"true_negative": 1, "false_positive": 1, "mixed": 1, "error": 1, "false_positive_rate": pytest.approx(1 / 3)}


# testing evaluate_answers function
def test_evaluate_answers_scores_positive_outcomes(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "load_gt_segments", lambda path: {("c0", "q0"): ["Term is five years"], ("c1", "q1"): ["Term is five years"]})
    evaluator = make_evaluator(tmp_path)
    results = [
        {"title": "c0", "question": "q0", "answer": "Term is five years", "contexts": ["1. Term is five years."]},
        {"title": "c1", "question": "q1", "answer": "This clause is not present in this contract.", "contexts": ["1. Term is five years."]},
    ]
    report = evaluator.evaluate_answers(results)
    assert report["correct_rate"] == 0.5
    assert report["outcome_correct"] == 1 and report["outcome_missed"] == 1
    assert report["quote_exact"] == 1


# testing the tracking helpers
def test_generation_prompts_follow_the_prompt_version():
    for version, (template, reasoning) in PROMPT_VERSIONS.items():
        assert generation_prompts(version) == {"generation_prompt": template.template, "reasoning_instruction": reasoning}
    assert generation_prompts("v1") != generation_prompts("v2")

def test_drop_plumbing_keeps_data_paths_and_experiment_name():
    params = {"evaluation.positive_samples_path": "s.json", "evaluation.positive_results_path": "r.json",
              "evaluation.full_data_path": "f.gz", "evaluation.seed_scores_path": None,
              "evaluation.mlflow_experiment_name": "exp", "evaluation.judge_model_name": "judge",
              "evaluation.ragas_scores_path": "x.json", "evaluation.root_dir": "d", "retrieval.qdrant_url": "u",
              "evaluation.mlflow_tracking_uri": "t", "generation.temperature": 0.0,
              "agent.positive_results_path": "r.json"}
    assert set(evaluation.drop_plumbing(params)) == {
        "evaluation.positive_samples_path", "evaluation.positive_results_path", "evaluation.full_data_path",
        "evaluation.seed_scores_path", "evaluation.mlflow_experiment_name", "evaluation.judge_model_name",
        "generation.temperature"}

def test_fingerprints_follow_the_content(tmp_path):
    assert evaluation.fingerprint("prompt v1") == evaluation.fingerprint("prompt v1")
    assert evaluation.fingerprint("prompt v1") != evaluation.fingerprint("prompt v2")
    path = tmp_path / "data.json"
    path.write_text("abc")
    assert evaluation.file_fingerprint(path) == "900150983cd24fb0d6963f7d28e17f72"
    assert evaluation.file_fingerprint(tmp_path / "missing.json") is None
    assert evaluation.file_fingerprint(None) is None

def test_generation_latency_only_when_durations_exist():
    assert evaluation.generation_latency([{"answer": "a"}]) == {}
    report = evaluation.generation_latency([{"generation_s": s} for s in [1.0, 2.0, 3.0, 4.0, 5.0]])
    assert report["generation_p50_s"] == 3.0
    assert report["generation_p95_s"] == pytest.approx(4.8)