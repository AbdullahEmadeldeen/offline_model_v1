"""Synthetic shape, padding, and CTC gradient checks. Does not train a model."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model import AcousticModel


def main():
    torch.manual_seed(42)
    # Placeholder class count only: the real alphabet comes from reviewed transcripts.
    model = AcousticModel(num_classes=40)
    features = torch.randn(2, 101, 40)
    lengths = torch.tensor([101, 80])
    logits, output_lengths = model(features, lengths)
    assert logits.shape == (51, 2, 40)
    assert output_lengths.tolist() == [51, 40]
    single, _ = model(features[1:2, :80], torch.tensor([80]))
    torch.testing.assert_close(logits[:40, 1:2], single, atol=1e-6, rtol=1e-5)
    targets = torch.tensor([1, 2, 2, 3, 4, 5, 6], dtype=torch.long)
    loss = torch.nn.CTCLoss(blank=0)(
        logits.log_softmax(-1), targets, output_lengths, torch.tensor([4, 3])
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print(f"PASS: shapes, lengths, padding invariance, finite CTC loss and gradients")
    print(f"Parameters with placeholder 40 classes: {sum(p.numel() for p in model.parameters()):,}")
    print("No optimizer steps, training, or checkpoints produced.")


if __name__ == "__main__":
    main()
