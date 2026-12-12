# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Bounded byte reads and read-only mmap access for manifest shard ranges."""

import asyncio
import mmap
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from literesident.models.sharding.manifest import ShardSpec

StorageMode = Literal["bytes", "mmap"]
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


class ShardStorageError(RuntimeError):
    pass


@dataclass
class StoredShard:
    data: bytes | bytearray | mmap.mmap
    size_bytes: int
    data_offset: int = 0
    actual_bytes_read: int = 0
    mapped_bytes: int = 0

    def read(self, offset: int = 0, size: int | None = None) -> bytes:
        if offset < 0 or offset > self.size_bytes:
            raise ValueError("shard read offset is outside the shard")
        end = self.size_bytes if size is None else offset + size
        if (size is not None and size < 0) or end > self.size_bytes:
            raise ValueError("shard read range is outside the shard")
        start = self.data_offset + offset
        return bytes(self.data[start : start + (end - offset)])

    def close(self) -> None:
        if isinstance(self.data, mmap.mmap):
            self.data.close()


class ShardStorage(Protocol):
    mode: StorageMode

    async def load(self, shard: ShardSpec) -> StoredShard: ...


class BlobStorage:
    def __init__(self, models_root: str | Path, *, chunk_bytes: int = 1024 * 1024) -> None:
        self.models_root = Path(models_root).resolve()
        self.chunk_bytes = chunk_bytes
        if chunk_bytes < 1:
            raise ValueError("chunk_bytes must be positive")

    def path_for(self, shard: ShardSpec) -> Path:
        if not shard.uri.startswith("blob://"):
            raise ShardStorageError(f"unsupported shard URI: {shard.uri}")
        digest = shard.uri.removeprefix("blob://")
        if not _DIGEST.fullmatch(digest):
            raise ShardStorageError(f"invalid blob digest in URI: {shard.uri}")
        if shard.source_digest is not None and shard.source_digest != digest:
            raise ShardStorageError(f"shard {shard.id} URI and source digest disagree")
        return self.models_root / "blobs" / f"sha256-{digest.removeprefix('sha256:')}"

    def validate_range(self, shard: ShardSpec) -> tuple[Path, int]:
        path = self.path_for(shard)
        try:
            file_size = path.stat().st_size
        except OSError as exc:
            raise ShardStorageError(f"cannot stat shard source {path}: {exc}") from exc
        if shard.offset_bytes + shard.size_bytes > file_size:
            raise ShardStorageError(f"shard {shard.id} extends beyond its source blob")
        return path, file_size


class ByteShardStorage(BlobStorage):
    mode: StorageMode = "bytes"

    async def load(self, shard: ShardSpec) -> StoredShard:
        path, _ = self.validate_range(shard)
        data = await self._read_range(path, shard.offset_bytes, shard.size_bytes)
        return StoredShard(data=data, size_bytes=shard.size_bytes, actual_bytes_read=len(data))

    async def _read_range(self, path: Path, offset: int, size: int) -> bytearray:
        data = bytearray(size)
        view = memoryview(data)
        try:
            with path.open("rb") as stream:
                stream.seek(offset)
                position = 0
                while position < size:
                    count = min(self.chunk_bytes, size - position)
                    task = asyncio.create_task(
                        asyncio.to_thread(
                            stream.readinto,
                            view[position : position + count],
                        )
                    )
                    try:
                        read = await asyncio.shield(task)
                    except asyncio.CancelledError:
                        try:
                            await task
                        except OSError:
                            pass
                        raise
                    if read != count:
                        raise ShardStorageError(f"short read from {path}")
                    position += read
        except OSError as exc:
            raise ShardStorageError(f"cannot read shard source {path}: {exc}") from exc
        finally:
            view.release()
        return data


class MmapShardStorage(BlobStorage):
    mode: StorageMode = "mmap"

    async def load(self, shard: ShardSpec) -> StoredShard:
        path, _ = self.validate_range(shard)
        alignment = mmap.ALLOCATIONGRANULARITY
        aligned_offset = shard.offset_bytes // alignment * alignment
        prefix = shard.offset_bytes - aligned_offset
        mapped_length = prefix + shard.size_bytes
        try:
            with path.open("rb") as stream:
                mapped = mmap.mmap(
                    stream.fileno(),
                    mapped_length,
                    access=mmap.ACCESS_READ,
                    offset=aligned_offset,
                )
        except (OSError, ValueError) as exc:
            raise ShardStorageError(f"cannot mmap shard {shard.id}: {exc}") from exc
        return StoredShard(
            data=mapped,
            size_bytes=shard.size_bytes,
            data_offset=prefix,
            actual_bytes_read=0,
            mapped_bytes=shard.size_bytes,
        )
