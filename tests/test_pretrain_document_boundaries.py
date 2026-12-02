import json
from pathlib import Path
import tempfile
import unittest

from transformers import AutoTokenizer

from dataset.lm_dataset import PretrainDataset


class PretrainDocumentBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.data = Path(cls.temp.name) / "documents.jsonl"
        cls.texts = ["", "7", "1234", "12345", "123456789", "01234567890123456789"]
        cls.data.write_text("".join(json.dumps({"text": t}) + "\n" for t in cls.texts), encoding="utf-8")
        cls.model_path = str(Path(__file__).resolve().parents[1] / "model")

    def check_documents(self, side):
        tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True, truncation_side=side)
        for width in (2, 6):
            data = PretrainDataset(str(self.data), tokenizer, max_length=width)
            for i, text in enumerate(self.texts):
                with self.subTest(side=side, width=width, text=text):
                    whole = [tokenizer.bos_token_id, *tokenizer.encode(text, add_special_tokens=False), tokenizer.eos_token_id]
                    retained = whole[-width:] if side == "left" else whole[:width]
                    padding = width - len(retained)
                    inputs, labels = data[i]
                    self.assertEqual(inputs.tolist(), retained + [tokenizer.pad_token_id] * padding)
                    self.assertEqual(labels.tolist(), retained + [-100] * padding)

    def test_prefix_preserves_the_real_next_token_at_a_cut(self):
        self.check_documents("right")

    def test_suffix_preserves_the_real_preceding_token_at_a_cut(self):
        self.check_documents("left")

    def test_invalid_window_cannot_provide_a_next_token_target(self):
        for width in (0, 1):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "next-token"):
                PretrainDataset(str(self.data), None, max_length=width)

    def test_rotation_covers_every_true_next_token_and_repeats_the_cycle(self):
        for side in ("right", "left"):
            tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True, truncation_side=side)
            for width in (2, 6):
                data = PretrainDataset(str(self.data), tokenizer, max_length=width, rotate_windows=True)
                for i, text in enumerate(self.texts):
                    body = tokenizer.encode(text, add_special_tokens=False)
                    full = [tokenizer.bos_token_id, *body, tokenizer.eos_token_id]
                    last = max(0, len(full) - width)
                    offsets = [*range(0, last, width - 1), last]
                    if len(offsets) > 1:
                        offsets.insert(1, offsets.pop())
                    if side == "left":
                        offsets = [last - offset for offset in offsets]
                    covered = set()
                    for epoch, offset in enumerate(offsets + [offsets[0]]):
                        with self.subTest(side=side, width=width, text=text, epoch=epoch):
                            data.set_epoch(epoch)
                            inputs, labels = data[i]
                            expected = full[offset:offset + width]
                            padding = width - len(expected)
                            self.assertEqual(inputs.tolist(), expected + [tokenizer.pad_token_id] * padding)
                            self.assertEqual(labels.tolist(), expected + [-100] * padding)
                            covered.update(range(offset + 1, offset + len(expected)))
                    self.assertEqual(covered, set(range(1, len(full))))

    def test_fixed_crop_and_restored_epoch_are_independent_of_read_order(self):
        tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        fixed = PretrainDataset(str(self.data), tokenizer, max_length=6)
        rotated = PretrainDataset(str(self.data), tokenizer, max_length=6, rotate_windows=True)
        original = fixed[5][0].tolist()
        fixed.set_epoch(4)
        self.assertEqual(fixed[5][0].tolist(), original)
        rotated.set_epoch(2)
        expected = rotated[5][0].tolist()
        self.assertNotEqual(expected, original)
        restored = PretrainDataset(str(self.data), tokenizer, max_length=6, rotate_windows=True)
        restored.set_epoch(2)
        for i in (3, 1, 4):
            restored[i]
        self.assertEqual(restored[5][0].tolist(), expected)
        with self.assertRaisesRegex(ValueError, "epoch"):
            restored.set_epoch(-1)


if __name__ == "__main__":
    unittest.main()
