"""Test the no-checkpoint UI through Streamlit's application test runner."""
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


@unittest.skipUnless(AppTest is not None, "Install Streamlit to test the UI")
class AppSmokeTest(unittest.TestCase):
    def test_synthetic_fallback(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"MRI_RUN_DIR": tmp}):
            at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "App.py"), default_timeout=30).run()
            self.assertFalse(at.exception)
            self.assertTrue(any("synthetic phantom" in x.value.lower() for x in at.subheader))
            self.assertTrue(any("no verified" in x.value.lower() for x in at.info))
            at.slider[0].set_value(0.8).run()
            self.assertFalse(at.exception)
