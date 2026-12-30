import pytest

from goodwoolf.models.GoodWoolf.Puppy.tokenizer import PuppyTokenizer

_CORPUS = [
    "hello world " * 40,
    "the answer is 24 " * 40,
    "user assistant tool call result " * 40,
    "CALLTEXT FINALANSWER TOOLRESULTXYZ " * 40,
    "What is 48/2? " * 40,
    "1 2 3 4 5 6 7 8 9 0 " * 40,
]


@pytest.fixture(scope="session")
def puppy_tokenizer():
    return PuppyTokenizer.train_from_iterator(iter(_CORPUS), 320)
