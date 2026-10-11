"""Verify model placement and interrupted downloads without network access."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from barcode_engine import MODEL_FILENAME, download_model_if_needed


class ModelSetupTests(unittest.TestCase):
    def test_default_path_is_in_models(self):
        expected = Path(__file__).resolve().parent / "models" / "YOLOV8s_Barcode_Detection.pt"
        self.assertEqual(Path(MODEL_FILENAME), expected)

    def test_existing_model_needs_no_network(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.pt"
            model.write_bytes(b"x" * 1000001)
            with patch("barcode_engine.requests.get") as request:
                self.assertEqual(download_model_if_needed(model), str(model))
                request.assert_not_called()

    def test_download_creates_models_directory(self):
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = [b"x" * 1000001]
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "models" / "model.pt"
            with patch("barcode_engine.requests.get", return_value=response):
                self.assertEqual(download_model_if_needed(model), str(model))
            self.assertEqual(model.stat().st_size, 1000001)
            self.assertFalse(Path(str(model) + ".part").exists())

    def test_interrupted_download_is_not_used_as_model(self):
        def interrupted_chunks():
            yield b"x" * 1000001
            raise OSError("connection interrupted")

        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = interrupted_chunks()
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "models" / "model.pt"
            with patch("barcode_engine.requests.get", return_value=response):
                with self.assertRaises(RuntimeError):
                    download_model_if_needed(model)
            self.assertFalse(model.exists())
            self.assertFalse(Path(str(model) + ".part").exists())


if __name__ == "__main__":
    unittest.main()
