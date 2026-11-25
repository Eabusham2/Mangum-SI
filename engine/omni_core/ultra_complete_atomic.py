"""The one authoritative Complete JSON CAS, independent of a model object."""
from __future__ import annotations

import os
from pathlib import Path
import uuid

from .ultra_host_activity_state import canonical, metadata_bound
from .ultra_state_store import _Directory


def publish_complete_json(engine, metadata, validate, before, committed, *, resources, retain, root=None, publisher_owner=None,
        publication_state=None):
    from .ultra_complete_state import _disk_head, UltraCompleteStateError, UltraCompleteCommitUncertain
    from .root_metadata_publication import prepared_root_metadata_publication, RootMetadataPublicationUncertain
    engine = Path(engine)
    if publication_state is not None:
        from .ultra_complete_commit import UltraCompletePublicationState
        if type(publication_state) is not UltraCompletePublicationState:
            raise TypeError("atomic Complete tail needs the actual privately issued writer state")
        publication_state.require_atomic_publisher(root, publisher_owner, engine, metadata)
    memory = resources.hooks().acquire(metadata_bound(metadata) * 3 + 65536,
        "Ultra authoritative brain metadata encoded transfer")
    data = canonical(metadata)
    name = ".brain-ultra-" + uuid.uuid4().hex + ".tmp"
    temporary = final = identity = descriptor = None
    did_commit = False
    try:
        temporary = resources.reserve_spill(len(data) + 65536, "Ultra authoritative temporary metadata")
        final = resources.reserve_spill(len(data) + 65536, "Ultra authoritative committed metadata")
        with prepared_root_metadata_publication(engine, metadata, acquire=resources.hooks().acquire,
                retain=retain, committed=committed, root=root, publisher_owner=publisher_owner, policy=resources.policy) as publication:
            with (publication_state.atomic_directory() if publication_state is not None else _Directory.root(engine)) as directory:
                temporary.bind_path(engine / name); final.bind_path(engine / "brain.json")
                descriptor = directory.open(name, create=True, writable=True)
                info = os.fstat(descriptor); identity = info.st_dev, info.st_ino
                offset = 0
                while offset < len(data): offset += os.write(descriptor, data[offset:offset + 65536])
                os.fsync(descriptor); os.close(descriptor); descriptor = None
                temporary.commit(path=engine / name)
                publication.bind_candidate(name)
                if publication_state is not None:
                    publication_state.arm_atomic_tail(directory, final, publication)
                validate()
                if _disk_head(directory) != before:
                    raise UltraCompleteStateError("another checkpoint replaced brain.json before the complete Ultra CAS")
                publication.attempting()
                try: directory.replace(name, "brain.json")
                except BaseException as operation:
                    fate = publication.resolve_fate()
                    if fate == "selected":
                        did_commit = True
                        publication.replaced()
                    elif fate == "unknown":
                        did_commit = True  # Retain the uncertain candidate; never unlink it as an abort.
                        raise RootMetadataPublicationUncertain(publication, operation) from operation
                    raise
                did_commit = True
                publication.replaced()  # Existing real commit latch runs FIRST.
                try:
                    if publication_state is None:
                        final.commit(path=engine / "brain.json"); directory.fsync()
                    else: publication_state.acknowledge_atomic_tail()
                except BaseException as error: raise UltraCompleteCommitUncertain(metadata["ultra_state"], error) from error
    finally:
        if descriptor is not None: os.close(descriptor)
        if identity is not None and not did_commit:
            with _Directory.root(engine) as directory: directory.unlink_owned(name, identity)
        for value in (temporary, final, memory): retain(value)


__all__ = ["publish_complete_json"]
