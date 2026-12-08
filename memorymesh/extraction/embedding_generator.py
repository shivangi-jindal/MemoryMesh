import math
import os


class EmbeddingGenerator:
    """Local CPU sentence embeddings with FastEmbed and ONNX Runtime."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError("Install optional local embedding support with: pip install -e '.[embeddings]'") from exc
        self.model_name = model_name
        self.model = TextEmbedding(
            model_name=model_name,
            cache_dir=os.environ.get("FASTEMBED_CACHE_PATH"),
            providers=["CPUExecutionProvider"],
            local_files_only=os.environ.get("FASTEMBED_LOCAL_FILES_ONLY", "0").lower() in {"1", "true", "yes"},
        )
        self.output_dimension = self.model.embedding_size
        if not self.output_dimension:
            raise RuntimeError(f"Could not determine output dimension for embedding model '{model_name}'")

    def generate(self, supporting_text: str) -> list[float]:
        raw_embedding = next(iter(self.model.embed([supporting_text], batch_size=1)))
        values = raw_embedding.tolist()
        norm = math.sqrt(sum(value * value for value in values))
        if not norm:
            raise RuntimeError(f"Model '{self.model_name}' returned a zero-length embedding")
        embedding = [value / norm for value in values]
        if len(embedding) != self.output_dimension:
            raise RuntimeError(
                f"Model '{self.model_name}' returned {len(embedding)} values; "
                f"expected {self.output_dimension}"
            )
        return embedding
