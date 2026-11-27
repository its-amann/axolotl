"""End-token labeling for intentionally empty assistant turns."""

from copy import deepcopy

import pytest

from axolotl.prompt_strategies.chat_template import load
from axolotl.utils.dict import DictDefault


@pytest.fixture(scope="module", params=["chatml", "llama3"])
def empty_turn_strategy(request, llama3_tokenizer):
    tokenizer = deepcopy(llama3_tokenizer)
    if request.param == "chatml":
        tokenizer.add_special_tokens({"eos_token": "<|im_end|>"})
    else:
        tokenizer.eos_token = "<|eot_id|>"
    return load(
        tokenizer,
        DictDefault({"train_on_inputs": False, "sequence_len": 2048}),
        DictDefault(
            {
                "chat_template": request.param,
                "roles_to_train": ["assistant"],
                "message_field_training": "train",
                "train_on_eos": "turn",
            }
        ),
    )


@pytest.mark.parametrize("use_offsets", [True, False])
@pytest.mark.parametrize("empty_index", [1, 3, 5])
@pytest.mark.parametrize("mode", ["turn", "all", "last", None])
def test_empty_assistant_end_token(
    empty_turn_strategy, monkeypatch, use_offsets, empty_index, mode
):
    strategy = empty_turn_strategy
    monkeypatch.setattr(strategy, "train_on_eos", mode)
    monkeypatch.setattr(strategy, "train_on_eot", mode)
    if not use_offsets:
        monkeypatch.setattr(strategy, "_build_turn_locator", lambda *args: None)
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Next"},
        {"role": "assistant", "content": "Answer"},
        {"role": "user", "content": "Bye"},
        {"role": "assistant", "content": "Goodbye"},
    ]
    messages[empty_index]["content"] = ""
    row = strategy.tokenize_prompt({"messages": messages})
    assert row["input_ids"] == strategy.prompter.build_prompt(messages)
    assert len(row["labels"]) == len(row["input_ids"])
    ends = [
        i
        for i, token in enumerate(row["input_ids"])
        if token == strategy.tokenizer.eos_token_id
    ]
    assert len(ends) == len(messages)
    expected = [
        mode == "all" or (mode == "turn" and i % 2 == 1) or (mode == "last" and i == 5)
        for i in range(6)
    ]
    assert [row["labels"][i] != -100 for i in ends] == expected
    assert all(
        label == -100
        for label in row["labels"][ends[empty_index - 1] + 1 : ends[empty_index]]
    )


@pytest.mark.parametrize("train", [True, False])
def test_empty_only_assistant_respects_training_flag(empty_turn_strategy, train):
    messages = [
        {"role": "user", "content": "Stop"},
        {"role": "assistant", "content": "", "train": train},
    ]
    row = empty_turn_strategy.tokenize_prompt({"messages": messages})
    assert [label for label in row["labels"] if label != -100] == (
        [empty_turn_strategy.tokenizer.eos_token_id] if train else []
    )


@pytest.mark.parametrize("use_offsets", [True, False])
@pytest.mark.parametrize(
    "extra",
    [
        {"tool_calls": []},
        {"reasoning_content": "hidden"},
        {"name": "worker"},
        {"custom": "metadata"},
        {"role": "tool"},
    ],
)
def test_empty_special_turn_is_not_reclassified(
    empty_turn_strategy, use_offsets, extra
):
    strategy = empty_turn_strategy
    turns = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "", **extra},
    ]
    ids = strategy.prompter.build_prompt(turns)
    locator = strategy._build_turn_locator(turns, None, ids) if use_offsets else None
    assert strategy.find_turn(turns, 1, locator=locator) == (-1, -1)


@pytest.mark.parametrize("use_offsets", [True, False])
@pytest.mark.parametrize("render_content", ["{{ message.content }}", "fixed"])
def test_omitted_empty_turn_has_no_span(
    empty_turn_strategy, monkeypatch, use_offsets, render_content
):
    strategy = empty_turn_strategy
    template = (
        "{% for message in messages %}{% if message.content %}"
        + render_content
        + "{{ eos_token }}{% endif %}{% endfor %}"
    )
    monkeypatch.setattr(strategy.prompter, "chat_template", template)
    turns = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "Bye"},
    ]
    ids = strategy.prompter.build_prompt(turns)
    locator = strategy._build_turn_locator(turns, None, ids) if use_offsets else None
    assert strategy.find_turn(turns, 1, locator=locator) == (-1, -1)
