import pytest

from emotion_neurons.config import HFModel, StoriesData
from emotion_neurons.datasets import StoriesSet
from emotion_neurons.models import adapter_for
from emotion_neurons.texts import load_stories

QWEN3 = "Qwen/Qwen3-8B"


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(QWEN3, local_files_only=True)
    except OSError:
        pytest.skip("Qwen3 tokenizer is not in the local cache")


def test_stories_render_the_tokens_and_positions_of_the_direct_story_path(tokenizer):
    data = StoriesData()
    stories = StoriesSet(data)
    examples = stories.examples()
    assert [e.id for e in examples] == [s.id for s in load_stories(data)]
    adapter = adapter_for(HFModel(name=QWEN3))
    for example in examples:
        rendered = stories.render(example, tokenizer, adapter)
        ids = tokenizer(example.text)["input_ids"]
        assert rendered.input_ids == ids
        assert rendered.positions == list(range(data.split_token, len(ids)))
