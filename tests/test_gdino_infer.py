import os
import tempfile
import pytest
from unittest.mock import patch
from primary_cv.gdino_infer import infer


class TestInfer:
    @patch("primary_cv.gdino_infer.execute_command")
    def test_infer_no_pth_files_raises(self, mock_exec):
        """glob returning empty list should raise FileNotFoundError, not IndexError."""
        mock_exec.return_value = True
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(FileNotFoundError, match="No .pth files found"):
                infer(
                    model_path=tmpdir,
                    inference_input_path="dummy.jpg",
                )

    @patch("primary_cv.gdino_infer.execute_command")
    def test_infer_empty_results_dir(self, mock_exec):
        """When results_dir is falsy, results_dir override is omitted."""
        mock_exec.return_value = True
        with tempfile.TemporaryDirectory() as tmpdir:
            pth = os.path.join(tmpdir, "model.pth")
            open(pth, "w").close()
            infer(
                model_path=tmpdir,
                inference_input_path="dummy.jpg",
                results_dir="",
