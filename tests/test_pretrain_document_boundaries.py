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
        cls.texts = ["", "7", "1234", "12345", "123456789"]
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


if __name__ == "__main__":
    unittest.main()
