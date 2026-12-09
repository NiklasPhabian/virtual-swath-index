"""Validation shared by collection admission and queries."""

import numbers

from .convention import ConventionError


def validate_unpacked_time_offsets(attrs, encoding=None):
    for metadata in (attrs, encoding or {}):
        for key, identity in (("scale_factor", 1), ("add_offset", 0)):
            if key not in metadata:
                continue
            value = metadata[key]
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or value != identity:
                raise ConventionError(f"sst_dtime {key} must be {identity}; packed offsets are not supported")
