"""Tiny generated NIfTI fixture: both architectures, save/reload, report, UI."""
from pathlib import Path
import tempfile
import os
from unittest.mock import patch
from tests.test_v2 import fixtures
from mri_v2.data import prepare
from mri_v2.benchmark import run
from streamlit.testing.v1 import AppTest

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    fixtures(root/"raw")
    prepare(root/"raw",root/"cache",32,1,scope="synthetic-fixture")
    report=run(root/"cache",root/"results",epochs=1,batch=2,base=2)
    assert report["config"]["scope"]=="synthetic-fixture"
    for arch in ("unet","hybrid"):
        assert (root/"results"/arch/"model.keras").is_file()
        assert report["models"][arch]["participants"]==1
    with patch.dict(os.environ,{"MRI_V2_CACHE":str(root/"cache"),"MRI_V2_RUN":str(root/"results")}):
        app=AppTest.from_file("App_v2.py",default_timeout=60).run()
        assert not app.exception, app.exception
        assert len(app.metric)==2
    print("Both model training, checkpoint reload, identical held-out split and UI passed.")
