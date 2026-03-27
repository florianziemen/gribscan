import json

import numpy as np
import pytest
import xarray as xr

from gribscan.gribscan import build_refs, is_zarr_key
from gribscan.magician import Magician


def _synthetic_inputs():
    magician = Magician()

    messages = [
        {
            "param": "t",
            "levtype": "surface",
            "posix_time": 0,
            "level": 0,
            "filename": "a.grib",
            "_offset": 0,
            "_length": 10,
        }
    ]

    coords = {
        "time": xr.DataArray(np.array([0], dtype=np.int64), dims=("time",), attrs={}),
        "level": xr.DataArray(
            np.array([0], dtype=np.int64),
            dims=("level",),
            attrs={"scale": np.float32(1.0)},
        ),
    }

    varinfo = {
        ("t", "surface"): {
            "name": "t",
            "attrs": {
                "missingValue": np.float32(9999),
                "scale_factor": np.float32(1.5),
            },
            "dims": ("time", "level"),
            "dim_id": (0, 1),
            "data_dims": (),
            "data_shape": (),
            "shape": (1, 1),
            "dtype": np.dtype("<f4").str,
        }
    }

    return messages, coords, varinfo, magician


def test_build_refs_zarr_v3_emits_group_and_array_metadata():
    messages, coords, varinfo, magician = _synthetic_inputs()

    refs = build_refs(
        messages,
        global_attrs={"title": "x", "answer": np.int64(42)},
        coords=coords,
        varinfo=varinfo,
        magician=magician,
        zarr_format=3,
    )

    assert "zarr.json" in refs
    assert "t/zarr.json" in refs
    assert ".zgroup" not in refs
    assert ".zmetadata" not in refs

    root = json.loads(refs["zarr.json"])
    arr = json.loads(refs["t/zarr.json"])

    assert root["zarr_format"] == 3
    assert root["node_type"] == "group"
    assert root["attributes"]["answer"] == 42

    assert arr["zarr_format"] == 3
    assert arr["node_type"] == "array"
    assert arr["codecs"][-1]["name"] == "gribscan.rawgrib"
    assert arr["fill_value"] == 9999.0
    assert arr["attributes"]["scale_factor"] == 1.5


def test_build_refs_zarr_v2_still_emits_legacy_metadata():
    messages, coords, varinfo, magician = _synthetic_inputs()

    refs = build_refs(
        messages,
        global_attrs={"title": "x"},
        coords=coords,
        varinfo=varinfo,
        magician=magician,
        zarr_format=2,
    )

    assert ".zgroup" in refs
    assert "t/.zarray" in refs
    assert "t/.zattrs" in refs
    assert "zarr.json" not in refs


def test_build_refs_rejects_invalid_zarr_format():
    messages, coords, varinfo, magician = _synthetic_inputs()

    with pytest.raises(ValueError, match="zarr_format must be 2 or 3"):
        build_refs(
            messages,
            global_attrs={},
            coords=coords,
            varinfo=varinfo,
            magician=magician,
            zarr_format=4,
        )


def test_is_zarr_key_supports_v3_metadata_key():
    assert is_zarr_key("foo/.zarray")
    assert is_zarr_key("foo/.zattrs")
    assert is_zarr_key("zarr.json")
    assert not is_zarr_key("foo/0.0")


def test_zarr_codec_plugin_registration_when_zarr_installed():
    pytest.importorskip("zarr")
    registry = pytest.importorskip("zarr.registry")

    codec_cls = registry.get_codec_class("gribscan.rawgrib")
    assert codec_cls.__name__ == "RawGribBytesCodec"
