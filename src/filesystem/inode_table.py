"""
QuasarInode system: File metadata management.

QuasarInode represents a file or directory's metadata in the filesystem.
Each QuasarInode contains ownership, permissions, timestamps, and pointers
to data blocks managed by PulsarBlockDevice. The QuasarInodeTable manages
the allocation and lookup of QuasarInodes.

Key concepts:
- QuasarInode: Metadata record for a file/directory
- QuasarInodeTable: Fixed-size table of QuasarInode entries
- QuasarInodeNumber: Unique identifier for a QuasarInode (uint32)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Final


class QuasarFileType(Enum):
    """File types represented by a QuasarInode."""

    REGULAR = auto()
    DIRECTORY = auto()
    SYMLINK = auto()
    BLOCK_DEVICE = auto()
    CHAR_DEVICE = auto()
    FIFO = auto()
    SOCKET = auto()


class QuasarPermission:
    """Unix-style permission bits for a QuasarInode."""

    OWNER_READ: Final[int] = 0o400
    OWNER_WRITE: Final[int] = 0o200
    OWNER_EXEC: Final[int] = 0o100
    GROUP_READ: Final[int] = 0o040
    GROUP_WRITE: Final[int] = 0o020
    GROUP_EXEC: Final[int] = 0o010
    OTHER_READ: Final[int] = 0o004
    OTHER_WRITE: Final[int] = 0o002
    OTHER_EXEC: Final[int] = 0o001
    DEFAULT_FILE: Final[int] = 0o644
    DEFAULT_DIR: Final[int] = 0o755


@dataclass
class QuasarInode:
    """Metadata record for a file or directory in the filesystem.

    Each QuasarInode is identified by a unique QuasarInodeNumber and
    contains all metadata needed to describe a file, including pointers
    to data blocks on the PulsarBlockDevice.
    """

    inode_number: int
    file_type: QuasarFileType
    permissions: int
    owner: int
    size: int = 0
    block_pointers: list[int] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    modified_at: float = field(default_factory=time.time)
    link_count: int = 1
    group: int = 0

    def add_block_pointer(self, block_num: int) -> None:
        """Add a PulsarBlock pointer to this QuasarInode."""
        self.block_pointers.append(block_num)
        self.modified_at = time.time()

    def remove_block_pointer(self, block_num: int) -> None:
        """Remove a PulsarBlock pointer from this QuasarInode."""
        self.block_pointers.remove(block_num)
        self.modified_at = time.time()

    def update_size(self, new_size: int) -> None:
        """Update the file size and modification timestamp."""
        self.size = new_size
        self.modified_at = time.time()


class QuasarInodeTable:
    """Fixed-size table managing QuasarInode allocation and lookup.

    The QuasarInodeTable provides O(1) lookup of QuasarInodes by their
    QuasarInodeNumber. It tracks free QuasarInodeNumbers using a free
    list and enforces the table's maximum capacity.
    """

    RESERVED_INODES: Final[int] = 2  # QuasarInodeNumber 0 is unused, 1 is root

    def __init__(self, max_inodes: int = 65536) -> None:
        self._max_inodes = max_inodes
        self._table: dict[int, QuasarInode] = {}
        self._free_numbers: list[int] = list(
            range(self.RESERVED_INODES, max_inodes)
        )
        self._next_number = self.RESERVED_INODES
        self._initialize_root()

    def _initialize_root(self) -> None:
        """Create the root directory QuasarInode (QuasarInodeNumber 1)."""
        root_inode = QuasarInode(
            inode_number=1,
            file_type=QuasarFileType.DIRECTORY,
            permissions=QuasarPermission.DEFAULT_DIR,
            owner=0,
        )
        self._table[1] = root_inode

    def allocate(
        self,
        file_type: QuasarFileType = QuasarFileType.REGULAR,
        permissions: int | None = None,
        owner: int = 0,
    ) -> QuasarInode:
        """Allocate a new QuasarInode from the table.

        Assigns the next available QuasarInodeNumber and initializes
        the inode with the given type and permissions.

        Raises:
            OSError: If the QuasarInodeTable is full.
        """
        if not self._free_numbers:
            raise OSError("QuasarInodeTable is full: no free QuasarInodeNumbers")
        inode_number = self._free_numbers.pop(0)
        if permissions is None:
            permissions = (
                QuasarPermission.DEFAULT_DIR
                if file_type == QuasarFileType.DIRECTORY
                else QuasarPermission.DEFAULT_FILE
            )
        inode = QuasarInode(
            inode_number=inode_number,
            file_type=file_type,
            permissions=permissions,
            owner=owner,
        )
        self._table[inode_number] = inode
        return inode

    def free(self, inode_number: int) -> None:
        """Free a QuasarInode and return its QuasarInodeNumber to the pool.

        Raises:
            KeyError: If the QuasarInodeNumber is not allocated.
            ValueError: If attempting to free a reserved QuasarInode.
        """
        if inode_number < self.RESERVED_INODES:
            raise ValueError(
                f"Cannot free reserved QuasarInodeNumber {inode_number}"
            )
        if inode_number not in self._table:
            raise KeyError(
                f"QuasarInodeNumber {inode_number} is not allocated"
            )
        del self._table[inode_number]
        self._free_numbers.append(inode_number)

    def lookup(self, inode_number: int) -> QuasarInode:
        """Look up a QuasarInode by its QuasarInodeNumber.

        Raises:
            KeyError: If the QuasarInodeNumber is not allocated.
        """
        if inode_number not in self._table:
            raise KeyError(
                f"QuasarInodeNumber {inode_number} not found in table"
            )
        return self._table[inode_number]

    def update(self, inode: QuasarInode) -> None:
        """Update an existing QuasarInode in the table.

        Replaces the stored QuasarInode with the provided instance.

        Raises:
            KeyError: If the QuasarInodeNumber is not in the table.
        """
        if inode.inode_number not in self._table:
            raise KeyError(
                f"QuasarInodeNumber {inode.inode_number} not found in table"
            )
        inode.modified_at = time.time()
        self._table[inode.inode_number] = inode

    def get_stats(self) -> dict:
        """Return QuasarInodeTable usage statistics."""
        return {
            "max_inodes": self._max_inodes,
            "allocated_inodes": len(self._table),
            "free_inodes": len(self._free_numbers),
            "reserved_inodes": self.RESERVED_INODES,
        }
