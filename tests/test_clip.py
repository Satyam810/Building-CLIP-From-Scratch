"""
Unit and smoke tests for the CLIP-from-scratch package.

Verifies shapes, gradients, loss functions, tokenizer round-trips,
and config serialization without requiring dataset downloads.
"""

import os
import tempfile
import unittest

import torch

from clip.config import CLIPConfig
from clip.losses import get_loss_fn, infonce_loss, siglip_loss, triplet_loss
from clip.model import CLIP
from clip.modules import AttentionHead, MultiHeadAttention, PositionalEmbedding, TransformerEncoder
from clip.tokenizer import tokenize


class TestTokenizer(unittest.TestCase):
    def test_encode_decode_roundtrip(self):
        text = "An image of a sneaker"
        tokens, mask = tokenize(text, max_seq_length=32, encode=True)
        self.assertEqual(tokens.shape, (32,))
        self.assertEqual(mask.shape, (32,))
        self.assertEqual(int(mask.sum().item()), len(text) + 2)

        decoded, out_mask = tokenize(tokens, encode=False, mask=mask)
        self.assertEqual(decoded, text)
        self.assertIsNone(out_mask)

    def test_truncation(self):
        long_text = "a" * 100
        tokens, mask = tokenize(long_text, max_seq_length=16, encode=True)
        self.assertEqual(tokens.shape, (16,))
        self.assertEqual(int(mask.sum().item()), 16)
        self.assertEqual(int(tokens[-1].item()), 3)  # EOT token at end


class TestModules(unittest.TestCase):
    def test_positional_embedding_odd_and_even_width(self):
        for width in (9, 32):
            pe = PositionalEmbedding(width=width, max_seq_length=10)
            x = torch.zeros(2, 5, width)
            out = pe(x)
            self.assertEqual(out.shape, (2, 5, width))

    def test_attention_and_transformer(self):
        mha = MultiHeadAttention(width=32, n_heads=4)
        x = torch.randn(2, 8, 32)
        mask = torch.ones(2, 8, 8)
        out = mha(x, mask=mask)
        self.assertEqual(out.shape, (2, 8, 32))

        block = TransformerEncoder(width=32, n_heads=4)
        out_block = block(x, mask=mask)
        self.assertEqual(out_block.shape, (2, 8, 32))


class TestCLIPModelAndLosses(unittest.TestCase):
    def _make_batch(self, cfg: CLIPConfig, batch_size: int = 4):
        c = cfg.vision.n_channels
        h, w = cfg.vision.img_size
        seq_len = cfg.text.max_seq_length
        images = torch.randn(batch_size, c, h, w)
        tokens = torch.randint(0, cfg.text.vocab_size, (batch_size, seq_len))
        # Ensure non-zero mask so EOT index >= 0
        mask = torch.ones(batch_size, seq_len, seq_len, dtype=torch.int32)
        return images, tokens, mask

    def test_presets_forward_and_backward(self):
        for preset_fn in (CLIPConfig.tiny, CLIPConfig.small, CLIPConfig.cifar10_small):
            for loss_type in ("infonce", "siglip", "triplet"):
                cfg = preset_fn()
                cfg.loss_type = loss_type
                model = CLIP(cfg)
                images, tokens, mask = self._make_batch(cfg)

                loss = model(images, tokens, mask)
                self.assertEqual(loss.ndim, 0)
                self.assertTrue(torch.isfinite(loss))

                loss.backward()
                img_emb = model.encode_image(images)
                txt_emb = model.encode_text(tokens, mask)
                self.assertEqual(img_emb.shape, (4, cfg.emb_dim))
                self.assertEqual(txt_emb.shape, (4, cfg.emb_dim))

                # Verify L2 normalization
                norms = img_emb.norm(dim=-1)
                self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))

    def test_loss_factory(self):
        self.assertIs(get_loss_fn("infonce"), infonce_loss)
        self.assertIs(get_loss_fn("siglip"), siglip_loss)
        self.assertIs(get_loss_fn("triplet"), triplet_loss)
        with self.assertRaises(ValueError):
            get_loss_fn("unknown")

    def test_config_save_load(self):
        cfg = CLIPConfig.cifar10_base()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "config.json")
            cfg.save(path)
            loaded = CLIPConfig.load(path)
            self.assertEqual(cfg, loaded)


if __name__ == "__main__":
    unittest.main()
