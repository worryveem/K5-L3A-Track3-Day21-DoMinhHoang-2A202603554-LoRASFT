"""Runs only when the Qwen3-0.6B tokenizer is available (cached or online)."""
import pytest

from labkit import data

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception as e:      # no network and no cache
        pytest.skip(f"tokenizer unavailable: {e}")


@pytest.fixture(scope="module")
def traj():
    pool, _ = data.load_pool()
    return next(p for p in pool if p["contract"] == "tool" and len(p["messages"]) == 7)


def test_decision_mask_is_exactly_the_decision(tok, traj):
    for row in data.decision_rows(traj):
        ex = data.build_example(tok, row)
        sup = data.supervised_text(tok, ex)
        assert sup.endswith("<|im_end|>")
        assert "<tool_response>" not in sup and "<|im_start|>" not in sup
        assert data.prompt_alignment(tok, row)["ok"]


def test_template_has_no_generation_markers(tok):
    assert "{% generation %}" not in tok.chat_template


def test_whole_trajectory_render_misaligns_middle_turns(tok, traj):
    pos = data.position_check(tok, traj)
    assert [p["inference_prompt_is_prefix"] for p in pos] == [False, False, False, True]


def test_mask_modes_are_nested(tok, traj):
    row = data.decision_rows(traj)[-1]
    n = {m: data.build_example(tok, row, mask_mode=m).n_supervised for m in data.MASK_MODES}
    assert n["decision"] < n["all-assistant"] < n["everything"]
