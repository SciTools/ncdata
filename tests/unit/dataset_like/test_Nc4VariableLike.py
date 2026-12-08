# Copyright SciTools contributors
#
# This file is part of SciTools/ncdata and is released under the BSD license.
# See LICENSE in the root of the repository for full licensing details.
"""
Tests for the 'group' override in :class:`ncdata.dataset_like.Nc4VariableLike`.

When a variable is wrapped within an :class:`~ncdata.dataset_like.Nc4DatasetLike`,
``var.group()`` must return the containing dataset, as it does for netCDF4.
"""

import numpy as np

from ncdata import NcData, NcVariable
from ncdata.dataset_like import Nc4DatasetLike, Nc4VariableLike


def _dataset_with_var(var_group: NcData | None = None) -> Nc4DatasetLike:
    ncvar = NcVariable(name="v", dimensions=(), dtype=np.float32, group=var_group)
    dataset = NcData(name="ds", variables=[ncvar])
    return Nc4DatasetLike(dataset)


def test_group_defaults_to_containing_dataset():
    ds = _dataset_with_var()
    assert ds.variables["v"].group() is ds._ncdata


def test_group_respects_wrapped_ncvariable_group():
    other = NcData(name="other")
    ds = _dataset_with_var(var_group=other)
    assert ds.variables["v"].group() is other


def test_group_is_none_when_not_in_a_dataset():
    ncvar = NcVariable(name="v", dimensions=(), data=np.array(1.0, dtype=np.float32))
    var = Nc4VariableLike._from_ncvariable(ncvar)
    assert var.group() is None
