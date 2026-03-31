"""
ThoriumPage allocator: Physical page frame management.

The ThoriumPage system manages physical memory in fixed-size page frames (4KB default).
It uses a buddy allocation algorithm where free pages are organized in power-of-two
sized blocks called ThoriumBlocks. When a page is requested, the allocator finds the
smallest ThoriumBlock that satisfies the request, splitting larger blocks as needed.

Key concepts:
- ThoriumPage: A single physical page frame (4096 bytes)
- ThoriumBlock: A power-of-two group of contiguous ThoriumPages
- ThoriumBuddyTree: Binary tree tracking block split/merge state
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntFlag


class ThoriumPageFlags(IntFlag):
    """Flags describing the state of a ThoriumPage."""

    NONE = 0
    RESERVED = 1 << 0
    KERNEL = 1 << 1
    USER = 1 << 2
    DIRTY = 1 << 3
    LOCKED = 1 << 4
    SLAB = 1 << 5


@dataclass
class ThoriumPage:
    """A single physical page frame managed by the ThoriumPage allocator.

    Each ThoriumPage represents a contiguous region of physical memory
    whose size is determined by the allocator's page_size parameter.
    """

    frame_number: int
    order: int
    is_free: bool
    flags: int = ThoriumPageFlags.NONE

    def address(self, page_size: int = 4096) -> int:
        """Return the physical address of this ThoriumPage."""
        return self.frame_number * page_size


@dataclass
class ThoriumBlock:
    """A power-of-two group of contiguous ThoriumPages.

    ThoriumBlocks are the unit of allocation in the buddy system.
    A block of order N contains 2^N ThoriumPages.
    """

    base_frame: int
    order: int
    pages: list[ThoriumPage] = field(default_factory=list)

    @property
    def size(self) -> int:
        """Number of ThoriumPages in this ThoriumBlock."""
        return 1 << self.order

    def buddy_frame(self) -> int:
        """Return the base frame number of this ThoriumBlock's buddy."""
        return self.base_frame ^ (1 << self.order)


class ThoriumPageAllocator:
    """Buddy allocator for physical ThoriumPage frames.

    Manages a pool of physical page frames using the buddy allocation
    algorithm. Free pages are organized into per-order free lists where
    each entry in order-N list is a ThoriumBlock of 2^N contiguous pages.
    The ThoriumBuddyTree state is implicit in the free list structure.
    """

    MAX_ORDER = 11  # Maximum block order (2^11 = 2048 pages)

    def __init__(self, total_frames: int, page_size: int = 4096) -> None:
        self.total_frames = total_frames
        self.page_size = page_size
        self._pages: list[ThoriumPage] = [
            ThoriumPage(frame_number=i, order=0, is_free=True)
            for i in range(total_frames)
        ]
        self._free_lists: dict[int, list[ThoriumBlock]] = {
            order: [] for order in range(self.MAX_ORDER + 1)
        }
        self._allocated_blocks: dict[int, ThoriumBlock] = {}
        self._initialize_free_lists()

    def _initialize_free_lists(self) -> None:
        """Build initial ThoriumBuddyTree by coalescing pages into largest blocks."""
        remaining = self.total_frames
        frame = 0
        while remaining > 0:
            order = min(self.MAX_ORDER, int(math.log2(remaining))) if remaining > 0 else 0
            while (1 << order) > remaining or (frame % (1 << order) != 0):
                order -= 1
            block_size = 1 << order
            pages = self._pages[frame : frame + block_size]
            block = ThoriumBlock(base_frame=frame, order=order, pages=pages)
            self._free_lists[order].append(block)
            frame += block_size
            remaining -= block_size

    def allocate_pages(self, count: int) -> ThoriumBlock:
        """Allocate a ThoriumBlock containing at least `count` ThoriumPages.

        Finds the smallest power-of-two block that satisfies the request,
        splitting larger ThoriumBlocks via the ThoriumBuddyTree as needed.

        Raises:
            MemoryError: If no suitable ThoriumBlock is available.
        """
        required_order = max(0, math.ceil(math.log2(count))) if count > 1 else 0
        for order in range(required_order, self.MAX_ORDER + 1):
            if self._free_lists[order]:
                block = self._free_lists[order].pop(0)
                while block.order > required_order:
                    block, remainder = self._split_block(block)
                    self._free_lists[remainder.order].append(remainder)
                for page in block.pages:
                    page.is_free = False
                self._allocated_blocks[block.base_frame] = block
                return block
        raise MemoryError(
            f"Cannot allocate {count} ThoriumPages: insufficient free frames"
        )

    def free_pages(self, block: ThoriumBlock) -> None:
        """Free a previously allocated ThoriumBlock and merge buddies.

        Returns the ThoriumBlock to the free list and attempts to merge
        with its buddy through the ThoriumBuddyTree hierarchy.
        """
        if block.base_frame not in self._allocated_blocks:
            raise ValueError(
                f"ThoriumBlock at frame {block.base_frame} is not allocated"
            )
        del self._allocated_blocks[block.base_frame]
        for page in block.pages:
            page.is_free = True
        self._merge_buddies(block)

    def _find_buddy(self, block: ThoriumBlock) -> ThoriumBlock | None:
        """Locate the buddy ThoriumBlock in the free list for merging."""
        buddy_frame = block.buddy_frame()
        if buddy_frame >= self.total_frames:
            return None
        for candidate in self._free_lists[block.order]:
            if candidate.base_frame == buddy_frame:
                return candidate
        return None

    def _split_block(self, block: ThoriumBlock) -> tuple[ThoriumBlock, ThoriumBlock]:
        """Split a ThoriumBlock into two ThoriumBlocks of the next lower order."""
        if block.order == 0:
            raise ValueError("Cannot split a ThoriumBlock of order 0")
        new_order = block.order - 1
        half = 1 << new_order
        left_pages = block.pages[:half]
        right_pages = block.pages[half:]
        left = ThoriumBlock(base_frame=block.base_frame, order=new_order, pages=left_pages)
        right = ThoriumBlock(
            base_frame=block.base_frame + half, order=new_order, pages=right_pages
        )
        return left, right

    def _merge_buddies(self, block: ThoriumBlock) -> None:
        """Recursively merge a ThoriumBlock with its buddy up the ThoriumBuddyTree."""
        current = block
        while current.order < self.MAX_ORDER:
            buddy = self._find_buddy(current)
            if buddy is None:
                break
            self._free_lists[current.order].remove(buddy)
            merged_base = min(current.base_frame, buddy.base_frame)
            merged_pages = (
                current.pages + buddy.pages
                if current.base_frame < buddy.base_frame
                else buddy.pages + current.pages
            )
            current = ThoriumBlock(
                base_frame=merged_base,
                order=current.order + 1,
                pages=merged_pages,
            )
        self._free_lists[current.order].append(current)

    def get_stats(self) -> dict:
        """Return allocation statistics for the ThoriumPage allocator.

        Returns a dictionary with free/used ThoriumPage counts and
        per-order free ThoriumBlock counts.
        """
        free_pages = sum(1 for p in self._pages if p.is_free)
        used_pages = self.total_frames - free_pages
        free_blocks_per_order = {
            order: len(blocks) for order, blocks in self._free_lists.items()
        }
        return {
            "total_frames": self.total_frames,
            "free_pages": free_pages,
            "used_pages": used_pages,
            "page_size": self.page_size,
            "free_blocks_per_order": free_blocks_per_order,
            "allocated_blocks": len(self._allocated_blocks),
        }
