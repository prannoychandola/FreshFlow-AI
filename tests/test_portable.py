"""Prove the lightweight runtime reproduces the actual trained model."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from freshflow.portable import PortableTemporal, blend, calibration_interval
from freshflow.registry import verify
from freshflow.temporal import load_model

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/"artifacts"/"v2"
WEIGHTS=ROOT/"docs"/"demo"/"data"/"weights.json"


def test_portable_matches_all_eval_series():
    report=json.loads((ART/"report.json").read_text())
    manifest=verify(ART)
    model=load_model(ART/"temporal_weights.pt",report["protocol"]["width"])
    portable=PortableTemporal(ART,WEIGHTS,report["protocol"]["width"],manifest)
    # The exported numbers must actually be the canonical trained tensors.
    for key,tensor in model.state_dict().items():
        np.testing.assert_array_equal(portable.weights[key],tensor.detach().numpy())
    torch.set_num_threads(2)
    with np.load(ART/"next_inputs.npz",allow_pickle=False) as f, torch.inference_mode():
        expected=[]; actual=[]
        for i in range(0,len(f["keys"]),128):
            x=f["x"][i:i+128]; c=f["calendar"][i:i+128]
            expected.append(model(torch.from_numpy(x),torch.from_numpy(c)).numpy())
            actual.append(portable.predict(x,c))
        assert len(f["keys"])==1200
        expected=blend(np.concatenate(expected)*f["scale"][:,None,None],f["rolling"],report["protocol"]["blend_weight"])
        actual=blend(np.concatenate(actual)*f["scale"][:,None,None],f["rolling"],report["protocol"]["blend_weight"])
        expected_lo,expected_hi=calibration_interval(expected,f["scale"],np.array(report["protocol"]["normalized_margins"]))
        actual_lo,actual_hi=calibration_interval(actual,f["scale"],np.array(report["protocol"]["normalized_margins"]))
        for a,b in [(actual,expected),(actual_lo,expected_lo),(actual_hi,expected_hi)]:
            np.testing.assert_allclose(a,b,rtol=2e-5,atol=2e-5)
        error=np.max(np.abs(actual-expected))
        print(f"NumPy/PyTorch parity: 1,200 series, 7 horizons, 5 values; max quantile error {error:.8g}")


def test_portable_rejects_changed_weights(tmp_path):
    bad=tmp_path/"weights.json"
    shutil.copyfile(WEIGHTS,bad)
    bad.write_bytes(bad.read_bytes()+b" ")
    report=json.loads((ART/"report.json").read_text())
    with pytest.raises(ValueError,match="integrity"):
        PortableTemporal(ART,bad,report["protocol"]["width"],verify(ART))
