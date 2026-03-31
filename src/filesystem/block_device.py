"""
PulsarBlock device: Block-level storage I/O.

PulsarBlockDevice provides block-level read/write access to storage media.
Data is organized in fixed-size PulsarBlocks (default 4096 bytes). The device
maintains a PulsarBlockBitmap tracking which blocks are allocated vs free.

Key concepts:
- PulsarBlock: Fixed-size unit of storage (4096 bytes)
- PulsarBlockBitmap: Bitmap tracking allocation state of all blocks
- PulsarBlockGroup: Group of contiguous PulsarBlocks for efficient allocation
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PulsarBlock:
    """A fixed-size unit of storage on the PulsarBlockDevice.

    Each PulsarBlock holds exactly block_size bytes of data.
    Blocks are identified by their sequential block number.
    """

    block_number: int
    data: bytearray = field(default_factory=lambda: bytearray(4096))
    is_allocated: bool = False

    @property
    def size(self) -> int:
        """Size of this PulsarBlock in bytes."""
        return len(self.data)


class PulsarBlockBitmap:
    """Bitmap tracking allocation state of PulsarBlocks.

    Each bit in the PulsarBlockBitmap corresponds to one PulsarBlock.
    A set bit means the block is allocated; a clear bit means free.
    """

    def __init__(self, total_blocks: int) -> None:
        self._total_blocks = total_blocks
        self._bitmap = bytearray((total_blocks + 7) // 8)
        self._free_count = total_blocks

    def is_allocated(self, block_num: int) -> bool:
        """Check if a PulsarBlock is marked as allocated."""
        byte_idx = block_num // 8
        bit_idx = block_num % 8
        return bool(self._bitmap[byte_idx] & (1 << bit_idx))

    def allocate(self, block_num: int) -> None:
        """Mark a PulsarBlock as allocated in the PulsarBlockBitmap."""
        if not self.is_allocated(block_num):
            byte_idx = block_num // 8
            bit_idx = block_num % 8
            self._bitmap[byte_idx] |= 1 << bit_idx
            self._free_count -= 1

    def free(self, block_num: int) -> None:
        """Mark a PulsarBlock as free in the PulsarBlockBitmap."""
        if self.is_allocated(block_num):
            byte_idx = block_num // 8
            bit_idx = block_num % 8
            self._bitmap[byte_idx] &= ~(1 << bit_idx)
            self._free_count += 1

    def find_free_range(self, count: int) -> int | None:
        """Find a contiguous range of free PulsarBlocks (PulsarBlockGroup).

        Returns the starting block number, or None if no range found.
        """
        consecutive = 0
        start = 0
        for i in range(self._total_blocks):
            if not self.is_allocated(i):
                if consecutive == 0:
                    start = i
                consecutive += 1
                if consecutive >= count:
                    return start
            else:
                consecutive = 0
        return None

    @property
    def free_count(self) -> int:
        """Number of free PulsarBlocks."""
        return self._free_count


class PulsarBlockDevice:
    """Block-level storage device using fixed-size PulsarBlocks.

    PulsarBlockDevice simulates a block storage medium where data is
    read and written in PulsarBlock-sized units. The PulsarBlockBitmap
    tracks which blocks are allocated, and PulsarBlockGroups enable
    efficient contiguous allocation.
    """

    def __init__(
        self,
        total_blocks: int,
        block_size: int = 4096,
    ) -> None:
        self._total_blocks = total_blocks
        self._block_size = block_size
        self._blocks: dict[int, PulsarBlock] = {}
        self._bitmap = PulsarBlockBitmap(total_blocks)
        self._io_read_count: int = 0
        self._io_write_count: int = 0

    def read_block(self, block_num: int) -> bytes:
        """Read data from a PulsarBlock.

        Args:
            block_num: The PulsarBlock number to read.

        Returns:
            The raw bytes stored in the PulsarBlock.

        Raises:
            OSError: If the PulsarBlock number is out of range.
            ValueError: If the PulsarBlock is not allocated.
        """
        self._validate_block_num(block_num)
        if not self._bitmap.is_allocated(block_num):
            raise ValueError(
                f"PulsarBlock {block_num} is not allocated"
            )
        self._io_read_count += 1
        block = self._blocks.get(block_num)
        if block is None:
            return bytes(self._block_size)
        return bytes(block.data)

    def write_block(self, block_num: int, data: bytes) -> None:
        """Write data to a PulsarBlock.

        Args:
            block_num: The PulsarBlock number to write.
            data: The data to write (will be padded/truncated to block size).

        Raises:
            OSError: If the PulsarBlock number is out of range.
            ValueError: If the PulsarBlock is not allocated.
        """
        self._validate_block_num(block_num)
        if not self._bitmap.is_allocated(block_num):
            raise ValueError(
                f"PulsarBlock {block_num} is not allocated"
            )
        self._io_write_count += 1
        padded = bytearray(self._block_size)
        copy_len = min(len(data), self._block_size)
        padded[:copy_len] = data[:copy_len]
        if block_num not in self._blocks:
            self._blocks[block_num] = PulsarBlock(
                block_number=block_num,
                data=padded,
                is_allocated=True,
            )
        else:
            self._blocks[block_num].data = padded

    def allocate_blocks(self, count: int) -> list[int]:
        """Allocate a PulsarBlockGroup of contiguous blocks.

        Attempts to find a contiguous range of free PulsarBlocks.
        Falls back to non-contiguous allocation if necessary.

        Returns:
            List of allocated PulsarBlock numbers.

        Raises:
            OSError: If insufficient free PulsarBlocks are available.
        """
        if self._bitmap.free_count < count:
            raise OSError(
                f"Cannot allocate {count} PulsarBlocks: "
                f"only {self._bitmap.free_count} free"
            )
        # Try contiguous PulsarBlockGroup first
        start = self._bitmap.find_free_range(count)
        if start is not None:
            block_nums = list(range(start, start + count))
            for num in block_nums:
                self._bitmap.allocate(num)
                self._blocks[num] = PulsarBlock(
                    block_number=num,
                    data=bytearray(self._block_size),
                    is_allocated=True,
                )
            return block_nums
        # Fallback: non-contiguous allocation
        allocated: list[int] = []
        for i in range(self._total_blocks):
            if not self._bitmap.is_allocated(i):
                self._bitmap.allocate(i)
                self._blocks[i] = PulsarBlock(
                    block_number=i,
                    data=bytearray(self._block_size),
                    is_allocated=True,
                )
                allocated.append(i)
                if len(allocated) >= count:
                    break
        return allocated

    def free_blocks(self, block_nums: list[int]) -> None:
        """Free a list of PulsarBlocks back to the device.

        Args:
            block_nums: List of PulsarBlock numbers to free.
        """
        for num in block_nums:
            self._validate_block_num(num)
            self._bitmap.free(num)
            if num in self._blocks:
                self._blocks[num].is_allocated = False

    def _validate_block_num(self, block_num: int) -> None:
        """Validate a PulsarBlock number is within range."""
        if block_num < 0 or block_num >= self._total_blocks:
            raise OSError(
                f"PulsarBlock number {block_num} out of range "
                f"(0-{self._total_blocks - 1})"
            )

    def get_stats(self) -> dict:
        """Return PulsarBlockDevice I/O and allocation statistics."""
        return {
            "total_blocks": self._total_blocks,
            "block_size": self._block_size,
            "allocated_blocks": self._total_blocks - self._bitmap.free_count,
            "free_blocks": self._bitmap.free_count,
            "io_reads": self._io_read_count,
            "io_writes": self._io_write_count,
        }
