from collections.abc import Sequence

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class DenseEmbedder:
    """Turn texts into vectors that represent their meaning."""

    def __init__(self, model_name: str, batch_size: int = 16, max_length: int = 1024):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Half precision uses half of the GPU memory; on the CPU it would be slower
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        self.model = SentenceTransformer(
            model_name, device=self.device, model_kwargs={"dtype": dtype}
        )
        self.model.max_seq_length = max_length
        self.batch_size = batch_size

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return one normalized vector per text."""
        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def count_tokens(self, text: str) -> int:
        """Count the tokens exactly as the model sees them."""
        return len(self.model.tokenizer.encode(text, add_special_tokens=False))
