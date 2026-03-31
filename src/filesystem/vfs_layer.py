"""
Virtual filesystem layer: High-level file operations.

VirtualFileSystem provides a POSIX-like interface for file operations,
built on top of QuasarInodeTable for metadata management and
PulsarBlockDevice for block-level storage I/O. It maintains an open
file table, translates paths to QuasarInodeNumbers, and coordinates
reads/writes through PulsarBlocks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntFlag
from typing import Final

from .inode_table import (
    QuasarFileType,
    QuasarInode,
    QuasarInodeTable,
    QuasarPermission,
)
from .block_device import PulsarBlockDevice


class OpenFlags(IntFlag):
    """Flags for opening files in the VirtualFileSystem."""

    READ = 1 << 0
    WRITE = 1 << 1
    CREATE = 1 << 2
    TRUNCATE = 1 << 3
    APPEND = 1 << 4


@dataclass
class FileDescriptor:
    """An open file handle in the VirtualFileSystem.

    Each FileDescriptor tracks the associated QuasarInode, current
    read/write position, and open flags.
    """

    fd: int
    inode: QuasarInode
    flags: int
    position: int = 0


@dataclass
class DirectoryEntry:
    """An entry in a directory, mapping a name to a QuasarInodeNumber."""

    name: str
    inode_number: int


class VirtualFileSystem:
    """POSIX-like filesystem built on QuasarInodeTable and PulsarBlockDevice.

    VirtualFileSystem translates path-based operations into QuasarInode
    lookups and PulsarBlock I/O. It manages an open file table of
    FileDescriptors and a hierarchical directory structure rooted at
    QuasarInodeNumber 1.
    """

    ROOT_INODE: Final[int] = 1

    def __init__(
        self,
        inode_table: QuasarInodeTable,
        block_device: PulsarBlockDevice,
    ) -> None:
        self._inode_table = inode_table
        self._block_device = block_device
        self._open_files: dict[int, FileDescriptor] = {}
        self._next_fd: int = 3  # 0=stdin, 1=stdout, 2=stderr
        self._path_cache: dict[str, int] = {"/": self.ROOT_INODE}
        self._directory_entries: dict[int, list[DirectoryEntry]] = {
            self.ROOT_INODE: []
        }

    def open(self, path: str, flags: int = OpenFlags.READ) -> int:
        """Open a file and return a file descriptor number.

        Resolves the path to a QuasarInodeNumber, optionally creating
        the file if CREATE flag is set and the file doesn't exist.

        Args:
            path: Filesystem path to open.
            flags: OpenFlags controlling access mode.

        Returns:
            A file descriptor number for subsequent I/O operations.

        Raises:
            FileNotFoundError: If the path doesn't exist and CREATE is not set.
        """
        inode_number = self._resolve_path(path)
        if inode_number is None:
            if not (flags & OpenFlags.CREATE):
                raise FileNotFoundError(
                    f"Path '{path}' not found and CREATE flag not set"
                )
            inode_number = self._create_file(path)
        inode = self._inode_table.lookup(inode_number)
        if flags & OpenFlags.TRUNCATE:
            self._truncate_inode(inode)
        fd_num = self._next_fd
        self._next_fd += 1
        descriptor = FileDescriptor(
            fd=fd_num,
            inode=inode,
            flags=flags,
            position=inode.size if (flags & OpenFlags.APPEND) else 0,
        )
        self._open_files[fd_num] = descriptor
        return fd_num

    def read(self, fd: int, size: int) -> bytes:
        """Read data from an open file descriptor.

        Reads up to `size` bytes starting at the current position,
        fetching data from PulsarBlocks as needed.

        Raises:
            OSError: If the file descriptor is invalid or not open for reading.
        """
        descriptor = self._get_descriptor(fd, OpenFlags.READ)
        inode = descriptor.inode
        if descriptor.position >= inode.size:
            return b""
        bytes_to_read = min(size, inode.size - descriptor.position)
        result = bytearray()
        remaining = bytes_to_read
        while remaining > 0 and descriptor.position < inode.size:
            block_idx = descriptor.position // self._block_device._block_size
            block_offset = descriptor.position % self._block_device._block_size
            if block_idx >= len(inode.block_pointers):
                break
            block_num = inode.block_pointers[block_idx]
            block_data = self._block_device.read_block(block_num)
            chunk_size = min(
                remaining,
                self._block_device._block_size - block_offset,
            )
            result.extend(block_data[block_offset : block_offset + chunk_size])
            descriptor.position += chunk_size
            remaining -= chunk_size
        return bytes(result)

    def write(self, fd: int, data: bytes) -> int:
        """Write data to an open file descriptor.

        Writes data starting at the current position, allocating new
        PulsarBlocks from the PulsarBlockDevice as needed.

        Returns:
            Number of bytes written.

        Raises:
            OSError: If the file descriptor is invalid or not open for writing.
        """
        descriptor = self._get_descriptor(fd, OpenFlags.WRITE)
        inode = descriptor.inode
        bytes_written = 0
        remaining = len(data)
        offset = 0
        while remaining > 0:
            block_idx = descriptor.position // self._block_device._block_size
            block_offset = descriptor.position % self._block_device._block_size
            while block_idx >= len(inode.block_pointers):
                new_blocks = self._block_device.allocate_blocks(1)
                inode.add_block_pointer(new_blocks[0])
            block_num = inode.block_pointers[block_idx]
            chunk_size = min(
                remaining,
                self._block_device._block_size - block_offset,
            )
            if block_offset > 0 or chunk_size < self._block_device._block_size:
                existing = bytearray(self._block_device.read_block(block_num))
                existing[block_offset : block_offset + chunk_size] = data[
                    offset : offset + chunk_size
                ]
                self._block_device.write_block(block_num, bytes(existing))
            else:
                self._block_device.write_block(
                    block_num, data[offset : offset + chunk_size]
                )
            descriptor.position += chunk_size
            bytes_written += chunk_size
            remaining -= chunk_size
            offset += chunk_size
        if descriptor.position > inode.size:
            inode.update_size(descriptor.position)
            self._inode_table.update(inode)
        return bytes_written

    def close(self, fd: int) -> None:
        """Close an open file descriptor.

        Raises:
            OSError: If the file descriptor is not open.
        """
        if fd not in self._open_files:
            raise OSError(f"File descriptor {fd} is not open")
        del self._open_files[fd]

    def mkdir(self, path: str) -> int:
        """Create a directory at the given path.

        Allocates a new QuasarInode of type DIRECTORY and registers
        it in the parent directory's entry list.

        Returns:
            The QuasarInodeNumber of the new directory.

        Raises:
            FileExistsError: If the path already exists.
        """
        if self._resolve_path(path) is not None:
            raise FileExistsError(f"Path '{path}' already exists")
        inode = self._inode_table.allocate(
            file_type=QuasarFileType.DIRECTORY,
            permissions=QuasarPermission.DEFAULT_DIR,
        )
        self._directory_entries[inode.inode_number] = []
        self._register_in_parent(path, inode.inode_number)
        return inode.inode_number

    def unlink(self, path: str) -> None:
        """Remove a file from the filesystem.

        Frees the file's PulsarBlocks and QuasarInode, and removes
        the directory entry.

        Raises:
            FileNotFoundError: If the path does not exist.
            IsADirectoryError: If the path is a directory.
        """
        inode_number = self._resolve_path(path)
        if inode_number is None:
            raise FileNotFoundError(f"Path '{path}' not found")
        inode = self._inode_table.lookup(inode_number)
        if inode.file_type == QuasarFileType.DIRECTORY:
            raise IsADirectoryError(
                f"Cannot unlink directory '{path}'; use rmdir"
            )
        if inode.block_pointers:
            self._block_device.free_blocks(inode.block_pointers)
        self._inode_table.free(inode_number)
        self._unregister_from_parent(path)

    def stat(self, path: str) -> dict:
        """Return file status information for a path.

        Retrieves the QuasarInode and formats its metadata.

        Raises:
            FileNotFoundError: If the path does not exist.
        """
        inode_number = self._resolve_path(path)
        if inode_number is None:
            raise FileNotFoundError(f"Path '{path}' not found")
        inode = self._inode_table.lookup(inode_number)
        return {
            "inode_number": inode.inode_number,
            "file_type": inode.file_type.name,
            "permissions": oct(inode.permissions),
            "owner": inode.owner,
            "size": inode.size,
            "blocks": len(inode.block_pointers),
            "created_at": inode.created_at,
            "modified_at": inode.modified_at,
            "link_count": inode.link_count,
        }

    def _resolve_path(self, path: str) -> int | None:
        """Resolve a filesystem path to a QuasarInodeNumber."""
        return self._path_cache.get(path)

    def _create_file(self, path: str) -> int:
        """Create a new regular file and return its QuasarInodeNumber."""
        inode = self._inode_table.allocate(
            file_type=QuasarFileType.REGULAR,
            permissions=QuasarPermission.DEFAULT_FILE,
        )
        self._register_in_parent(path, inode.inode_number)
        return inode.inode_number

    def _register_in_parent(self, path: str, inode_number: int) -> None:
        """Register a new entry in the parent directory."""
        self._path_cache[path] = inode_number
        parts = path.rstrip("/").rsplit("/", 1)
        parent_path = parts[0] if len(parts) > 1 and parts[0] else "/"
        name = parts[-1]
        parent_inode = self._path_cache.get(parent_path)
        if parent_inode is not None and parent_inode in self._directory_entries:
            self._directory_entries[parent_inode].append(
                DirectoryEntry(name=name, inode_number=inode_number)
            )

    def _unregister_from_parent(self, path: str) -> None:
        """Remove a directory entry from the parent."""
        if path in self._path_cache:
            del self._path_cache[path]

    def _truncate_inode(self, inode: QuasarInode) -> None:
        """Truncate a file by freeing all its PulsarBlocks."""
        if inode.block_pointers:
            self._block_device.free_blocks(inode.block_pointers)
            inode.block_pointers.clear()
            inode.update_size(0)

    def _get_descriptor(self, fd: int, required_flag: OpenFlags) -> FileDescriptor:
        """Get and validate a file descriptor."""
        if fd not in self._open_files:
            raise OSError(f"File descriptor {fd} is not open")
        descriptor = self._open_files[fd]
        if not (descriptor.flags & required_flag):
            raise OSError(
                f"File descriptor {fd} not open for "
                f"{'reading' if required_flag == OpenFlags.READ else 'writing'}"
            )
        return descriptor
