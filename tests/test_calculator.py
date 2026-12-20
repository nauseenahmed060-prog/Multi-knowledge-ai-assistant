import pytest

from knowledge_assistant.calculator import calculate, calculate_question, looks_like_calculation


def test_business_math():
    assert calculate("profit(120, 100)") == 20
    assert calculate("loss_percent(80, 100)") == 20
    assert calculate("100 * 240 / 300") == 80


def test_statistics():
    assert calculate("mean([2, 4, 6])") == 4
    assert calculate("std([2, 2, 2])") == 0
    assert calculate("standard_scale([1, 3])") == [-1, 1]
    assert calculate("standard_scaler([[1, 10], [3, 10]])") == [[-1, 0], [1, 0]]
    assert calculate("sqrt(9) + factorial(4)") == 27


def test_invalid_calculations():
    for expression in ("1 / 0", "sqrt(-1)", "2 ** 1000", "unknown(3)"):
        with pytest.raises((ValueError, ZeroDivisionError)):
            calculate(expression)


def test_natural_language():
    class FakeLLM:
        def generate(self, system, prompt):
            return '{"expression":"std([1, 2, 3])","explanation":"Population standard deviation."}'

    assert looks_like_calculation("Calculate the standard deviation of 1, 2, 3")
    assert looks_like_calculation("What is 2 + 2?")
    assert not looks_like_calculation("What is the purpose of the report?")
    assert calculate_question("Calculate std", FakeLLM())["value"] > 0


def test_direct_expression():
    from knowledge_assistant.calculator import calculator_result
    result = calculator_result("2 ^ 3 + 1", None, None)
    assert "9" in result["answer"]


def test_transcript_question_without_formula(tmp_path):
    from knowledge_assistant.calculator import calculator_result
    from knowledge_assistant.core import Chunk, VectorStore

    class TranscriptLLM:
        def generate(self, system, prompt):
            return ('{"cgpa":7.51,"quote":"Overall CGPA 7.51",'
                    '"percentage":null,"percentage_quote":"","conversion_quote":"","expression":""}')

    store = VectorStore(None, tmp_path)
    store.chunks = [Chunk("Python.pdf", 1, "Python notes"),
                    Chunk("Transcript degree.pdf", 1, "Overall CGPA 7.51")]
    question = "I want to know the overall CGPA and percentage of my transcript"
    assert looks_like_calculation(question)
    result = calculator_result(question, TranscriptLLM(), store)
    assert "7.51" in result["answer"]
    assert "official" in result["answer"]
    assert result["sources"][0]["source"] == "Transcript degree.pdf"
