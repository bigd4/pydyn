import json
import zipfile

import pytest

from pydyn import DPA4CForceModel
from pydyn.forces.dpa4c_force import read_dpa4c_metadata
from pydyn.plugins import clear_plugins, list_plugins, register_plugin


def _metadata():
    return {
        "lower_input_kind": "dpa4c_canonical",
        "type_map": ["Ga", "N"],
        "rcut": 6.0,
        "output_keys": ["energy", "force", "virial"],
        "graph_edge_dtype": "float32",
    }


def _archive(tmp_path, value):
    path = tmp_path / "model.pt2"
    with zipfile.ZipFile(path, "w") as stream:
        stream.writestr("model/extra/metadata.json", json.dumps(value))
    return path


def test_metadata_and_lazy_export(tmp_path):
    value = _metadata()
    assert read_dpa4c_metadata(_archive(tmp_path, value)) == value

    from pydyn.forces import DPA4CForceModel as backend

    assert backend is DPA4CForceModel


@pytest.mark.parametrize(
    "key,value",
    [
        ("lower_input_kind", "nlist"),
        ("type_map", ["Ga", "Ga"]),
        ("type_map", ["not-an-element"]),
        ("rcut", 0),
        ("rcut", float("nan")),
        ("is_spin", True),
        ("has_message_passing", True),
        ("dim_fparam", 1),
        ("dim_aparam", 1),
        ("dim_chg_spin", 1),
        ("has_chg_spin_ebd", True),
        ("graph_edge_dtype", "float16"),
        ("output_keys", ["energy", "force"]),
    ],
)
def test_reject_unsupported_metadata(tmp_path, key, value):
    data = _metadata()
    data[key] = value
    with pytest.raises(ValueError):
        read_dpa4c_metadata(_archive(tmp_path, data))


def test_reject_non_deepmd_archive_and_wrong_suffix(tmp_path):
    path = tmp_path / "pygas.pt2"
    with zipfile.ZipFile(path, "w") as stream:
        stream.writestr("wrong.json", "{}")

    with pytest.raises(ValueError, match="Not a DeepMD"):
        read_dpa4c_metadata(path)
    with pytest.raises(ValueError, match=".pt2"):
        read_dpa4c_metadata(tmp_path / "model.pt")


def test_plugin_registration():
    register_plugin(DPA4CForceModel)
    try:
        assert "dpa4c" in list_plugins("force")["force"]
    finally:
        clear_plugins("force")
