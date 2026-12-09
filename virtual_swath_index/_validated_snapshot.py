"""Process-local handle binding one full validation to one pinned Icechunk snapshot.

The handle owns the repository object, a read-only session pinned to a snapshot
and the root opened from that session. Trusting that the snapshot's storage is
immutable is an operational assumption chosen by the caller, not a guarantee.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass

import icechunk
import zarr

from .collection import _open_collection_index, _read_collection_index
from .convention import POSITION_ENCODINGS, ConventionError
from .schemes import Scheme

VALIDATOR_VERSION = 1
INDEX_PATH = "collection/index"


@dataclass(frozen=True)
class ValidationRecord:
    snapshot_id: str
    index_path: str
    scheme_name: str
    encoding: str
    validator_version: int


_ISSUE = object()
_ISSUED: "weakref.WeakKeyDictionary[ValidatedSnapshot, tuple[ValidationRecord, object, zarr.Group]]" = weakref.WeakKeyDictionary()


class ValidatedSnapshot:
    """Only `prepare_validated_snapshot` may construct one; direct construction is refused."""

    __slots__ = ("_repo", "_session", "_root", "_record", "__weakref__")

    def __init__(self, repo, session, root, record, *, _issued_by=None):
        if _issued_by is not _ISSUE:
            raise TypeError("ValidatedSnapshot is issued only by prepare_validated_snapshot")
        self._repo = repo
        self._session = session
        self._root = root
        self._record = record

    @property
    def root(self) -> zarr.Group:
        return self._root

    @property
    def record(self) -> ValidationRecord:
        return self._record

    @property
    def snapshot_id(self) -> str:
        return self._record.snapshot_id

    @property
    def read_only(self) -> bool:
        return bool(self._session.read_only)


def prepare_validated_snapshot(
    repo: icechunk.Repository, snapshot_id: str, *, scheme: Scheme, trust_immutable: bool
) -> ValidatedSnapshot:
    """Fully validate the collection index of one pinned snapshot, then return its handle."""
    if trust_immutable is not True:
        raise ValueError("trust_immutable=True is required: storage is assumed immutable")
    if not isinstance(repo, icechunk.Repository):
        raise TypeError("repo must be an icechunk.Repository")
    if not isinstance(snapshot_id, str) or not snapshot_id:
        raise ValueError("snapshot_id must be a non-empty Icechunk snapshot ID")
    session = repo.readonly_session(snapshot_id=snapshot_id)
    if not session.read_only:
        raise ValueError("session for a validated snapshot must be read-only")
    root = zarr.open_group(session.store, mode="r")
    index = _open_collection_index(root, scheme)
    encoding = index.attrs["spatial_summary"]["position_encoding"]
    _read_collection_index(index)
    record = ValidationRecord(snapshot_id, INDEX_PATH, scheme.name, encoding, VALIDATOR_VERSION)
    handle = ValidatedSnapshot(repo, session, root, record, _issued_by=_ISSUE)
    _ISSUED[handle] = (record, session, root)
    return handle


def require_validated_snapshot(handle, root: zarr.Group, scheme: Scheme) -> ValidatedSnapshot:
    """Refuse unless `handle` was issued here for exactly `root`, `scheme` and the current validator."""

    def refuse(reason):
        raise ConventionError(f"validated snapshot refused: {reason}")

    if not isinstance(handle, ValidatedSnapshot) or handle not in _ISSUED:
        refuse("handle was not issued by prepare_validated_snapshot")
    record = handle.record
    issued_record, issued_session, issued_root = _ISSUED[handle]
    if record is None or record != issued_record:
        refuse("validation record is missing or altered")
    if handle._session is not issued_session or handle.root is not issued_root:
        refuse("handle's session or root differs from the one validated")
    if root is not handle.root:
        refuse("root is not the handle's own root")
    if not handle.read_only or handle._session.snapshot_id != record.snapshot_id:
        refuse("session is not a read-only session pinned to the validated snapshot")
    if record.validator_version != VALIDATOR_VERSION or record.index_path != INDEX_PATH:
        refuse("validation record is incompatible with this validator")
    if record.scheme_name != scheme.name or record.encoding != POSITION_ENCODINGS.get(scheme.name):
        refuse("validation record is for a different scheme or position encoding")
    return handle
