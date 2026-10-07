import pytest
from langchain_core.messages import AIMessage

from qa_platform.evaluation.calibration import run_calibration
from qa_platform.evaluation.datasets import CalibrationCase, Dataset
from qa_platform.evaluation.metrics.judge import Judge

pytestmark = pytest.mark.unit


class SeqLLM:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def invoke(self, messages):
        self.calls.append(list(messages))
        return AIMessage(content=self.replies[min(len(self.calls) - 1, len(self.replies) - 1)])


def test_faithfulness_is_the_supported_share_and_names_unsupported_claims():
    llm = SeqLLM(
        '{"claims": [{"claim": "a", "supported": true}, {"claim": "made up", "supported": false}]}'
    )
    metric = Judge(llm).faithfulness("answer", ["context"])
    assert metric.score == 0.5 and "made up" in metric.reason
    prompt = llm.calls[0][1].content
    assert "<context>" in prompt and "[1] context" in prompt


def test_fenced_json_and_string_booleans_are_accepted():
    llm = SeqLLM('```json\n{"claims": [{"claim": "a", "supported": "yes"}]}\n```')
    assert Judge(llm).faithfulness("a", ["c"]).score == 1.0


def test_bad_output_is_repaired_once():
    llm = SeqLLM("not json", '{"score": 5, "reason": "direct"}')
    metric = Judge(llm).relevancy("q", "a")
    assert metric.score == 1.0 and len(llm.calls) == 2
    assert "Invalid output" in llm.calls[1][-1].content


def test_unusable_judge_output_is_an_error_not_a_zero():
    metric = Judge(SeqLLM("nope")).relevancy("q", "a")
    assert metric.error and metric.score is None


@pytest.mark.parametrize(("reply", "expected"), [('{"score": 1}', 0.0), ('{"score": 3}', 0.5)])
def test_score_scale(reply, expected):
    assert Judge(SeqLLM(reply)).correctness("q", "ref", "a").score == expected


def test_out_of_range_scores_are_rejected():
    assert Judge(SeqLLM('{"score": 9}')).relevancy("q", "a").error


def test_no_claims_is_skipped_not_scored():
    metric = Judge(SeqLLM('{"claims": []}')).faithfulness("a", ["c"])
    assert metric.score is None and not metric.error


def cal_case(case_id, expected_pass):
    return CalibrationCase(case_id, "faithfulness", "", ("ctx",), "answer", None, expected_pass)


def test_calibration_measures_agreement_and_false_passes():
    judge = Judge(SeqLLM('{"claims": [{"claim": "x", "supported": true}]}'))  # approves all
    result = run_calibration(
        judge, Dataset("c", "v", []), [cal_case("c1", True), cal_case("c2", False)]
    )
    assert result.means()["judge_agreement"] == 0.5
    assert result.means()["fail_detection"] == 0.0
