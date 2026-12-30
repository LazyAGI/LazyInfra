"""Training inputs shared by screening, compilation and evaluation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Microbatch:
    sequence_lengths: tuple[int, ...]
    effective_tokens: int


@dataclass(frozen=True)
class Workload:
    workload_id: str
    microbatches: tuple[Microbatch, ...]

    @property
    def tokens_per_step(self) -> int:
        return sum(batch.effective_tokens for batch in self.microbatches)
