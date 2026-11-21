from dataclasses import dataclass

@dataclass
class ModelConfig:
    vocab_size: int = 512
    max_seq_len: int = 128
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1

    def __post_init__(self):
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        dims = (self.vocab_size, self.max_seq_len, self.d_model, self.n_heads, self.n_layers)
        if min(dims) <= 0:
            raise ValueError("Model dimensions must be positive")
