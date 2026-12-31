import json
from unittest.mock import patch

import pytest
import torch
from datasets import Dataset

import main
from data.preprocess import preprocess_dataset


def test_missing_rubric():
    dataset = Dataset.from_dict({"question": ["Q"], "reference_answer": ["A"]})
    with pytest.raises(ValueError, match="rubric"):
        preprocess_dataset(dataset)


def test_pipeline_preserves_rubric_and_decodes_only_new_tokens(capsys):
    rubric = [{"title": "Accuracy", "description": "Correct answer", "weight": 5}]
    dataset = Dataset.from_dict(
        {"question": [" Q "], "reference_answer": [" A "], "rubric": [rubric]}
    )
    with (
        patch.object(main, "load_rar_dataset", return_value=dataset),
        patch("policy.generator.AutoTokenizer.from_pretrained") as tokenizer_factory,
        patch("policy.generator.AutoModelForCausalLM.from_pretrained") as model_factory,
    ):
        tokenizer = tokenizer_factory.return_value
        tokenizer.apply_chat_template.return_value = "formatted question"
        tokenizer.return_value.to.return_value = {"input_ids": torch.tensor([[1, 2]])}
        tokenizer.batch_decode.return_value = ["answer"] * 4
        model = model_factory.return_value.to.return_value
        model.generate.return_value = torch.tensor([[1, 2, 3]] * 4)
        main.main()

    result = json.loads(capsys.readouterr().out)
    assert result["prompt"] == "Q"
    assert result["reference_answer"] == "A"
    assert result["rubric"] == rubric
    assert result["responses"] == ["answer"] * 4
    tokenizer.apply_chat_template.assert_called_once_with(
        [{"role": "user", "content": "Q"}], tokenize=False, add_generation_prompt=True
    )
    assert model.generate.call_args.kwargs["num_return_sequences"] == 4
    assert tokenizer.batch_decode.call_args.args[0].tolist() == [[3]] * 4
