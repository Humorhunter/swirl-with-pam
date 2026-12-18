from utils import ensure_token_embeddings


class _Embedding:
    def __init__(self, size):
        self.num_embeddings = size


class _Model:
    def __init__(self, size):
        self.embedding = _Embedding(size)
        self.resized_to = []

    def get_input_embeddings(self):
        return self.embedding

    def resize_token_embeddings(self, size):
        self.resized_to.append(size)
        self.embedding.num_embeddings = size


def test_ensure_token_embeddings_preserves_image_vocab():
    model = _Model(264192)
    assert ensure_token_embeddings(model, list(range(256000))) == 264192
    assert model.resized_to == []


def test_ensure_token_embeddings_grows_for_added_tokens():
    model = _Model(256000)
    assert ensure_token_embeddings(model, list(range(264192))) == 264192
    assert model.resized_to == [264192]
