# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pandas.arrays as arrays
import pandas.core.dtypes.common as common
import pandas.core.indexers as indexers
import pyarrow as pa
import pyarrow.compute


@pd.api.extensions.register_extension_dtype
class JSONDtype(pd.api.extensions.ExtensionDtype):
    """Extension dtype for BigQuery JSON data."""

    name = "dbjson"

    @property
    def na_value(self) -> pd.NA:
        """Default NA value to use for this type."""
        pass

    @property
    def type(self) -> type[str]:
        """
        Return the scalar type for the array elements.
        The standard JSON data types can be one of `dict`, `list`, `str`, `int`, `float`,
        `bool` and `None`. However, this method returns a `str` type to indicate its
        storage type, because the union of multiple types are not supported well in pandas.
        """
        pass

    @property
    def pyarrow_dtype(self):
        """Return the pyarrow data type used for storing data in the pyarrow array."""
        pass

    @property
    def _is_numeric(self) -> bool:
        pass

    @property
    def _is_boolean(self) -> bool:
        pass

    @classmethod
    def construct_array_type(cls):
        """Return the array type associated with this dtype."""
        pass

    def __from_arrow__(self, array: pa.Array | pa.ChunkedArray) -> JSONArray:
        """Convert the pyarrow array to the extension array."""
        return JSONArray(array)


class JSONArray(arrays.ArrowExtensionArray):
    """Extension array that handles BigQuery JSON data, leveraging a string-based
    pyarrow array for storage. It enables seamless conversion to JSON objects when
    accessing individual elements."""

    _dtype = JSONDtype()

    def __init__(self, values) -> None:
        super().__init__(values)
        self._dtype = JSONDtype()
        if isinstance(values, pa.Array):
            pa_data = pa.chunked_array([values])
        elif isinstance(values, pa.ChunkedArray):
            pa_data = values
        else:
            raise NotImplementedError(
                f"Unsupported type '{type(values)}' for JSONArray"
            )

        # Ensures compatibility with pandas version 1.5.3
        if hasattr(self, "_data"):
            self._data = pa_data
        elif hasattr(self, "_pa_array"):
            self._pa_array = pa_data
        else:
            raise NotImplementedError(f"Unsupported pandas version: {pd.__version__}")

    def __arrow_array__(self, type=None):
        """Convert to an arrow array. This is required for pyarrow extension."""
        return pa.array(self.pa_data, type=JSONArrowType())

    @classmethod
    def _box_pa(
        cls, value, pa_type: pa.DataType | None = None
    ) -> pa.Array | pa.ChunkedArray | pa.Scalar:
        """Box value into a pyarrow Array, ChunkedArray or Scalar."""
        pass

    @classmethod
    def _box_pa_scalar(cls, value) -> pa.Scalar:
        """Box value into a pyarrow Scalar."""
        pass

    @classmethod
    def _box_pa_array(cls, value, copy: bool = False) -> pa.Array | pa.ChunkedArray:
        """Box value into a pyarrow Array or ChunkedArray."""
        pass

    @classmethod
    def _from_sequence(cls, scalars, *, dtype=None, copy=False):
        """Construct a new ExtensionArray from a sequence of scalars."""
        pass

    @staticmethod
    def _serialize_json(value):
        """A static method that converts a JSON value into a string representation."""
        pass

    @staticmethod
    def _deserialize_json(value):
        """A static method that converts a JSON string back into its original value."""
        pass

    @property
    def dtype(self) -> JSONDtype:
        """An instance of JSONDtype"""
        pass

    @property
    def pa_data(self):
        """An instance of stored pa data"""
        pass

    def _cmp_method(self, other, op):
        pass

    def __getitem__(self, item):
        """Select a subset of self."""
        item = indexers.check_array_indexer(self, item)

        if isinstance(item, np.ndarray):
            if not len(item):
                return type(self)(pa.chunked_array([], type=self.dtype.pyarrow_dtype))
            elif item.dtype.kind in "iu":
                return self.take(item)
            else:
                # `check_array_indexer` should verify that the assertion hold true.
                assert item.dtype.kind == "b"
                return type(self)(self.pa_data.filter(item))
        elif isinstance(item, tuple):
            item = indexers.unpack_tuple_and_ellipses(item)

        if common.is_scalar(item) and not common.is_integer(item):
            # e.g. "foo" or 2.5
            # exception message copied from numpy
            raise IndexError(
                r"only integers, slices (`:`), ellipsis (`...`), numpy.newaxis "
                r"(`None`) and integer or boolean arrays are valid indices"
            )

        value = self.pa_data[item]
        if isinstance(value, pa.ChunkedArray):
            return type(self)(value)
        elif isinstance(value, pa.ExtensionScalar):
            return value.as_py()
        else:
            scalar = JSONArray._deserialize_json(value.as_py())
            if scalar is None:
                return self._dtype.na_value
            else:
                return scalar

    def __iter__(self):
        """Iterate over elements of the array."""
        for value in self.pa_data:
            val = JSONArray._deserialize_json(value.as_py())
            if val is None:
                yield self._dtype.na_value
            else:
                yield val

    def _reduce(
        self, name: str, *, skipna: bool = True, keepdims: bool = False, **kwargs
    ):
        """Return a scalar result of performing the reduction operation."""
        pass

    def __array__(self, dtype=None, copy: bool | None = None) -> np.ndarray:
        """Correctly construct numpy arrays when passed to `np.asarray()`."""
        pa_type = self.pa_data.type
        data = self
        if dtype is None:
            empty = pa.array([], type=pa_type).to_numpy(zero_copy_only=False)
            dtype = empty.dtype
        result = np.empty(len(data), dtype=dtype)
        mask = data.isna()
        result[mask] = self._dtype.na_value
        result[~mask] = data[~mask].pa_data.to_numpy()
        return result


class JSONArrowType(pa.ExtensionType):
    """Arrow extension type for the `dbjson` Pandas extension type."""

    def __init__(self) -> None:
        super().__init__(pa.string(), "dbjson")

    def __arrow_ext_serialize__(self) -> bytes:
        return b""

    @classmethod
    def __arrow_ext_deserialize__(cls, storage_type, serialized) -> JSONArrowType:
        return JSONArrowType()

    def __hash__(self) -> int:
        return hash(str(self))

    def to_pandas_dtype(self):
        pass


# Register the type to be included in RecordBatches, sent over IPC and received in
# another Python process.
pa.register_extension_type(JSONArrowType())
