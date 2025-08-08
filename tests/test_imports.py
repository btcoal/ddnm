import importlib

def test_import_ddnm():
    pkg = importlib.import_module("ddnm")
    assert hasattr(pkg, "structure")
    assert hasattr(pkg, "dlm_filter")
    assert hasattr(pkg, "tvar_model")
    assert hasattr(pkg, "model_select")
    assert hasattr(pkg, "forecasting")
    assert hasattr(pkg, "portfolio")
    assert hasattr(pkg, "utils")
