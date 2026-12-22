"""Read only bounded numeric NumPy pickle records, never execute pickle globals."""

import io
import pickle

import numpy as np

from ...application.pose import validate_points


class NumericDtype:
    def __init__(self, code, *unused):
        if code not in ("f8", "f4"):
            raise ValueError("Yalnız sayısal kayan nokta dizileri desteklenir.")
        self.code, self.endian = code, "<"

    def __setstate__(self, state):
        if not isinstance(state, tuple) or len(state) < 2 or state[1] not in ("<", "=", ">"):
            raise ValueError("Geçersiz sayısal veri tipi.")
        self.endian = state[1]


class NumericArray:
    def __init__(self, *unused):
        self.value = None

    def __setstate__(self, state):
        version, shape, dtype, fortran, raw = state
        if not isinstance(dtype, NumericDtype) or not isinstance(raw, bytes):
            raise ValueError("Desteklenmeyen dizi kodlaması.")
        if (
            not isinstance(shape, tuple)
            or len(shape) not in (2, 3)
            or not all(type(x) is int and 0 < x <= 4096 for x in shape)
        ):
            raise ValueError("Dizi boyutları sınır dışında.")
        dt = np.dtype(dtype.endian + dtype.code)
        if len(raw) != int(np.prod(shape)) * dt.itemsize or len(raw) > 8_000_000:
            raise ValueError("Dizi bayt sayısı uyuşmuyor.")
        self.value = (
            np.frombuffer(raw, dtype=dt)
            .reshape(shape, order="F" if fortran else "C")
            .astype(np.float32)
        )


def reconstruct(subtype, shape, typecode):
    if subtype is not NumericArray or shape != (0,) or typecode != b"b":
        raise ValueError("Desteklenmeyen NumPy yeniden oluşturma isteği.")
    return NumericArray()


class NumericOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ("numpy.core.multiarray", "_reconstruct"): reconstruct,
            ("numpy._core.multiarray", "_reconstruct"): reconstruct,
            ("numpy", "ndarray"): NumericArray,
            ("numpy", "dtype"): NumericDtype,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"İzin verilmeyen pickle nesnesi: {module}.{name}")
        return allowed[module, name]


def read_numeric_pose(payload):
    if len(payload) > 8_000_000:
        raise ValueError("Nokta kaydı çok büyük.")
    value = NumericOnlyUnpickler(io.BytesIO(payload)).load()
    if not isinstance(value, dict) or set(value) != {"keypoints", "confidences"}:
        raise ValueError("Beklenmeyen nokta şeması.")
    if not all(isinstance(v, NumericArray) for v in value.values()):
        raise ValueError("Beklenmeyen nokta alanları.")
    return validate_points(value["keypoints"].value, value["confidences"].value)
