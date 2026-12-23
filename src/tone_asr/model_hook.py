"""Tone-Auxiliary CTC Loss and Dialect-Invariant GRL hook for NeMo FastConformer.

Designed to attach to an intermediate FastConformer encoder layer during training
only, then be stripped completely before ONNX export (0 bytes / 0 ms inference overhead).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tone_asr.tone_utils import text_to_tone_sequence

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.autograd import Function
except ImportError:  # pragma: no cover - optional on lightweight CPU-only environments
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    Function = object  # type: ignore[assignment,misc]


if torch is not None:

    class _GradientReversalFn(Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, alpha: float) -> torch.Tensor:
            ctx.alpha = alpha
            return x.view_as(x)

        @staticmethod
        def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
            return grad_output.neg() * ctx.alpha, None

    class GradientReversalLayer(nn.Module):
        """Reverses gradients during backpropagation to enforce dialect invariance."""

        def __init__(self, alpha: float = 1.0) -> None:
            super().__init__()
            self.alpha = alpha

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return _GradientReversalFn.apply(x, self.alpha)

    class ToneAwareAuxiliaryModule(nn.Module):
        """Auxiliary heads attached to an intermediate encoder layer (training-only).

        Outputs:
        - ``tone_loss``: CTC loss over 7 Vietnamese tone classes (+ blank at index 7).
        - ``dialect_loss``: Cross-entropy over {0: north, 1: central, 2: south} via GRL.
        """

        NUM_TONE_CLASSES = 8  # 0..6 + blank=7
        BLANK_ID = 7

        def __init__(
            self,
            encoder_dim: int = 512,
            num_dialects: int = 3,
            grl_alpha: float = 0.5,
        ) -> None:
            super().__init__()
            self.tone_head = nn.Linear(encoder_dim, self.NUM_TONE_CLASSES)
            self.grl = GradientReversalLayer(alpha=grl_alpha)
            self.dialect_head = nn.Sequential(
                nn.Linear(encoder_dim, 128),
                nn.ReLU(),
                nn.Linear(128, num_dialects),
            )
            self.ctc_loss = nn.CTCLoss(blank=self.BLANK_ID, zero_infinity=True)

        def forward_tone_loss(
            self,
            hidden_bdt: torch.Tensor,
            hidden_lengths: torch.Tensor,
            transcripts: list[str],
            *,
            english_vocab: set[str] | None = None,
        ) -> torch.Tensor:
            """Compute Tone-Auxiliary CTC loss from intermediate encoder features [B, D, T]."""
            # Convert [B, D, T] -> [T, B, C] for nn.CTCLoss
            logits_btc = self.tone_head(hidden_bdt.transpose(1, 2))
            log_probs_tbc = F.log_softmax(logits_btc, dim=-1).transpose(0, 1)

            targets_flat: list[int] = []
            target_lengths: list[int] = []
            for text in transcripts:
                seq = text_to_tone_sequence(text, english_vocab=english_vocab)
                if not seq:
                    seq = [0]
                targets_flat.extend(seq)
                target_lengths.append(len(seq))

            device = hidden_bdt.device
            targets_tensor = torch.tensor(targets_flat, dtype=torch.long, device=device)
            target_len_tensor = torch.tensor(target_lengths, dtype=torch.long, device=device)
            return self.ctc_loss(log_probs_tbc, targets_tensor, hidden_lengths, target_len_tensor)

        def forward_dialect_loss(
            self,
            hidden_bdt: torch.Tensor,
            dialect_labels: torch.Tensor,
        ) -> torch.Tensor:
            """Compute GRL dialect classification loss from masked mean-pooled [B, D, T]."""
            pooled_bd = hidden_bdt.mean(dim=-1)
            logits = self.dialect_head(self.grl(pooled_bd))
            return F.cross_entropy(logits, dialect_labels, ignore_index=-1)


@dataclass
class EncoderTapHandle:
    """Captures intermediate encoder activations without modifying NeMo's core encoder."""

    layer_index: int = 9
    captured_bdt: Any = None
    _hook: Any = None

    def attach(self, encoder: Any) -> "EncoderTapHandle":
        layers = getattr(encoder, "layers", None)
        if layers is None or not (0 <= self.layer_index < len(layers)):
            msg = f"Encoder has no layer at index {self.layer_index}"
            raise IndexError(msg)

        def _fn(_module: Any, _inputs: Any, output: Any) -> None:
            # ConformerLayer returns [B, T, D]; transpose to [B, D, T]
            tensor = output[0] if isinstance(output, tuple) else output
            self.captured_bdt = tensor.transpose(1, 2) if tensor.dim() == 3 else tensor

        self._hook = layers[self.layer_index].register_forward_hook(_fn)
        return self

    def detach(self) -> None:
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
        self.captured_bdt = None
