from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer


class ColbertEmbedder:
    """Turn texts into one vector per token, reusing the BGE-M3 already loaded."""

    def __init__(
        self, model: SentenceTransformer, model_name: str, batch_size: int = 8
    ):
        self.model = model
        self.batch_size = batch_size

        # BGE-M3 has a small extra layer, trained to compare token by token
        if Path(model_name).is_dir():
            path = str(Path(model_name) / "colbert_linear.pt")
        else:
            path = hf_hub_download(model_name, "colbert_linear.pt")
        weights = torch.load(path, map_location=model.device, weights_only=True)
        self.linear = torch.nn.Linear(
            weights["weight"].shape[1], weights["weight"].shape[0]
        )
        self.linear.load_state_dict(weights)
        self.linear.to(model.device, dtype=next(model.parameters()).dtype)

    @torch.inference_mode()
    def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        """Return, for each text, a matrix with one normalized vector per token."""
        matrices: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            tokens = self.model.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.model.max_seq_length,
                return_tensors="pt",
            ).to(self.model.device)
            hidden = self.model[0].auto_model(**tokens).last_hidden_state

            # The first token represents the whole text, so it is not compared
            vectors = torch.nn.functional.normalize(
                self.linear(hidden[:, 1:]).float(), dim=-1
            )
            lengths = tokens["attention_mask"].sum(dim=1) - 1
            matrices.extend(
                matrix[:length].cpu().numpy()
                for matrix, length in zip(vectors, lengths.tolist(), strict=True)
            )
        return matrices
