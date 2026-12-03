import torch

from arabic_commands.encoder import Encoder, masked_loss
from arabic_commands.decoder import Decoder
from arabic_commands.datasets import collate_decoder
from arabic_commands.schema import HEAD_SIZES

CFG = {"d_model": 16, "heads": 4, "layers": 2, "ff_dim": 32, "dropout": 0.0, "max_context": 16}


def test_encoder_padding_does_not_change_valid_output():
    torch.manual_seed(1)
    model = Encoder(32, 0, CFG, 16).eval()
    with torch.no_grad():
        a = model(torch.tensor([[1, 2, 3]]))
        b = model(torch.tensor([[1, 2, 3, 0, 0]]))
    assert [x.shape[-1] for x in a] == list(HEAD_SIZES)
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-5)


def test_decoder_causal_and_padding_masks():
    torch.manual_seed(2)
    model = Decoder(32, 0, CFG).eval()
    with torch.no_grad():
        short = model(torch.tensor([[1, 2, 3]]))
        longer = model(torch.tensor([[1, 2, 3, 4, 0]]))
    assert torch.allclose(short, longer[:, :3], atol=1e-5)


def test_non_ok_heads_have_no_loss_gradient():
    logits = [torch.randn(2, n, requires_grad=True) for n in HEAD_SIZES]
    labels = torch.tensor([[1, 5, 5, 9, 25], [2, 5, 5, 9, 25]])
    masked_loss(logits, labels).backward()
    assert logits[0].grad is not None
    assert all(head.grad is None for head in logits[1:])


def test_ok_supervises_all_five_heads():
    logits = [torch.randn(2, n, requires_grad=True) for n in HEAD_SIZES]
    labels = torch.tensor([[0, 2, 2, 5, 18], [0, 0, 0, 0, 25]])
    masked_loss(logits, labels).backward()
    assert all(head.grad is not None for head in logits)


def test_decoder_loss_masks_input_and_padding():
    inputs, labels = collate_decoder([([1, 2, 3, 10, 14], 2), ([1, 4, 3, 11, 14, 15], 2)], 0)
    assert inputs.shape == labels.shape
    assert labels[0].tolist() == [-100, -100, 10, 14, -100]
    assert labels[1].tolist() == [-100, -100, 11, 14, 15]
