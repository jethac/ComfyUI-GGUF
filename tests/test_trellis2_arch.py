"""Regression tests for native TRELLIS2 (ComfyUI PR #14718) GGUF support.

Covers the two changes required to load/create a TRELLIS2 GGUF:
  1. ``loader.IMG_ARCH_LIST`` whitelists ``"trellis2"`` (otherwise ``gguf_sd_loader``
     rejects the file before ComfyUI's model_detection ever runs).
  2. ``tools/convert.py`` detects the arch and keeps the raw-parameter tensors
     (per-head qk RMSNorm gamma, shared modulation table) in full precision.

Runs without the ``gguf`` pip package (stubbed) so it works in any environment.
Run directly ``python tests/test_trellis2_arch.py`` or via pytest.
"""

import ast
import importlib.util
import os
import sys
import types

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _install_stubs():
    """Stub the runtime-only deps of tools/convert.py so it imports anywhere."""
    if "gguf" not in sys.modules:
        sys.modules["gguf"] = types.ModuleType("gguf")
    if "tqdm" not in sys.modules:
        tqdm_mod = types.ModuleType("tqdm")
        tqdm_mod.tqdm = lambda *a, **k: (a[0] if a else None)
        sys.modules["tqdm"] = tqdm_mod
    if "safetensors" not in sys.modules:
        st = types.ModuleType("safetensors")
        st_torch = types.ModuleType("safetensors.torch")
        st_torch.load_file = lambda *a, **k: {}
        st_torch.save_file = lambda *a, **k: None
        st.torch = st_torch
        sys.modules["safetensors"] = st
        sys.modules["safetensors.torch"] = st_torch


def _load_convert():
    _install_stubs()
    path = os.path.join(REPO_ROOT, "tools", "convert.py")
    spec = importlib.util.spec_from_file_location("_t2_convert", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _img_arch_list_from_source():
    """Parse IMG_ARCH_LIST out of loader.py without importing it (which would pull
    in gguf + comfy + relative imports)."""
    path = os.path.join(REPO_ROOT, "loader.py")
    with open(path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "IMG_ARCH_LIST":
                    return set(ast.literal_eval(node.value))
    raise AssertionError("IMG_ARCH_LIST not found in loader.py")


# --------------------------------------------------------------------------- #
def test_img_arch_list_has_trellis2():
    assert "trellis2" in _img_arch_list_from_source()


def test_convert_registers_trellis2():
    conv = _load_convert()
    assert conv.ModelTrellis2 in conv.arch_list
    assert conv.ModelTrellis2.arch == "trellis2"


def test_detect_arch_shape_model():
    conv = _load_convert()
    sd = {
        "img2shape.t_embedder.mlp.0.weight": object(),
        "structure_model.input_layer.weight": object(),
        "img2shape.blocks.0.self_attn.q_rms_norm.gamma": object(),
    }
    assert conv.detect_arch(sd).arch == "trellis2"


def test_detect_arch_texture_only():
    conv = _load_convert()
    sd = {"shape2txt.t_embedder.mlp.0.weight": object()}
    assert conv.detect_arch(sd).arch == "trellis2"


def test_hiprec_matches_raw_params_only():
    conv = _load_convert()
    hiprec = conv.ModelTrellis2.keys_hiprec

    def is_hiprec(key):
        return any(x in key for x in hiprec)

    # raw nn.Parameters that bypass operations.Linear -> must stay F32
    assert is_hiprec("img2shape.blocks.0.self_attn.q_rms_norm.gamma")
    assert is_hiprec("structure_model.blocks.5.cross_attn.k_rms_norm.gamma")
    assert is_hiprec("img2shape.blocks.0.modulation")
    # real Linear weights -> must remain quantizable (NOT hiprec)
    assert not is_hiprec("img2shape.blocks.0.adaLN_modulation.1.weight")
    assert not is_hiprec("img2shape.input_layer.weight")
    assert not is_hiprec("structure_model.blocks.0.self_attn.to_qkv.weight")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
            passed += 1
        except Exception as e:  # noqa: BLE001
            import traceback
            print(f"FAIL {fn.__name__}: {e}")
            traceback.print_exc()
            failed += 1
    print(f"\n{passed} passed, {failed} failed of {len(fns)}")
    sys.exit(1 if failed else 0)
