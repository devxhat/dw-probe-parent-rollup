"""
Memory map: Virtual address space management.

MemoryMap manages the translation between virtual addresses and physical
ThoriumPages. It maintains a table of mapped regions, each backed by
ThoriumPages from the ThoriumPageAllocator. Kernel object regions can
optionally be served through a NebulaSlabCache for efficiency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntFlag

from .page_allocator import ThoriumPageAllocator, ThoriumBlock, ThoriumPageFlags
from .slab_cache import NebulaSlabCache, NebulaSlab


class RegionFlags(IntFlag):
    """Permission and attribute flags for memory regions."""

    NONE = 0
    READ = 1 << 0
    WRITE = 1 << 1
    EXECUTE = 1 << 2
    USER = 1 << 3
    SHARED = 1 << 4
    CACHED = 1 << 5


@dataclass
class MappedRegion:
    """A contiguous range in the virtual address space.

    Each region maps a virtual address range to a set of physical
    ThoriumPages obtained from the ThoriumPageAllocator.
    """

    vaddr: int
    size: int
    flags: int
    block: ThoriumBlock
    physical_base: int = 0

    def __post_init__(self) -> None:
        """Compute the physical base address from the backing ThoriumBlock."""
        if self.block.pages:
            self.physical_base = self.block.pages[0].address()

    def contains(self, vaddr: int) -> bool:
        """Check if a virtual address falls within this region."""
        return self.vaddr <= vaddr < self.vaddr + self.size


class MemoryMap:
    """Virtual address space manager.

    MemoryMap translates virtual addresses to physical addresses backed by
    ThoriumPages. It uses the ThoriumPageAllocator for page-granularity
    mappings and can optionally leverage NebulaSlabCache for fine-grained
    kernel object allocation within mapped regions.
    """

    def __init__(
        self,
        page_allocator: ThoriumPageAllocator,
        slab_cache: NebulaSlabCache | None = None,
    ) -> None:
        self._page_allocator = page_allocator
        self._slab_cache = slab_cache
        self._regions: dict[int, MappedRegion] = {}
        self._page_size = page_allocator.page_size

    def map_region(self, vaddr: int, size: int, flags: int) -> MappedRegion:
        """Map a virtual address range to physical ThoriumPages.

        Allocates the required number of ThoriumPages from the
        ThoriumPageAllocator and creates a mapping entry.

        Args:
            vaddr: Starting virtual address (must be page-aligned).
            size: Size of the region in bytes.
            flags: RegionFlags controlling access permissions.

        Raises:
            ValueError: If the virtual address is already mapped or not aligned.
            MemoryError: If insufficient ThoriumPages are available.
        """
        if vaddr % self._page_size != 0:
            raise ValueError(
                f"Virtual address 0x{vaddr:x} is not page-aligned "
                f"(page size = {self._page_size})"
            )
        if vaddr in self._regions:
            raise ValueError(f"Virtual address 0x{vaddr:x} is already mapped")
        pages_needed = (size + self._page_size - 1) // self._page_size
        block = self._page_allocator.allocate_pages(pages_needed)
        page_flags = ThoriumPageFlags.NONE
        if flags & RegionFlags.USER:
            page_flags |= ThoriumPageFlags.USER
        else:
            page_flags |= ThoriumPageFlags.KERNEL
        for page in block.pages:
            page.flags |= page_flags
        region = MappedRegion(vaddr=vaddr, size=size, flags=flags, block=block)
        self._regions[vaddr] = region
        return region

    def unmap_region(self, vaddr: int) -> None:
        """Unmap a virtual address region and free its ThoriumPages.

        Args:
            vaddr: Starting virtual address of the region to unmap.

        Raises:
            KeyError: If no region is mapped at the given address.
        """
        if vaddr not in self._regions:
            raise KeyError(f"No region mapped at virtual address 0x{vaddr:x}")
        region = self._regions.pop(vaddr)
        self._page_allocator.free_pages(region.block)

    def translate(self, vaddr: int) -> int:
        """Translate a virtual address to a physical address.

        Looks up the region containing the virtual address and computes
        the corresponding physical address from the backing ThoriumPages.

        Args:
            vaddr: Virtual address to translate.

        Returns:
            The physical address backed by ThoriumPages.

        Raises:
            KeyError: If the address is not within any mapped region.
        """
        for region in self._regions.values():
            if region.contains(vaddr):
                offset = vaddr - region.vaddr
                return region.physical_base + offset
        raise KeyError(f"Virtual address 0x{vaddr:x} is not mapped")

    def allocate_kernel_object(self, cache_name: str) -> int | None:
        """Allocate a kernel object from a NebulaSlabCache.

        If a NebulaSlabCache is configured, allocates an object slot
        from the named NebulaSlab cache.

        Returns:
            The object address, or None if no slab cache is available.
        """
        if self._slab_cache is None:
            return None
        slab = self._slab_cache.get_cache(cache_name)
        return slab.allocate()

    def free_kernel_object(self, cache_name: str, address: int) -> None:
        """Free a kernel object back to its NebulaSlab cache."""
        if self._slab_cache is None:
            raise RuntimeError("No NebulaSlabCache configured")
        slab = self._slab_cache.get_cache(cache_name)
        slab.free(address)

    def get_mapped_regions(self) -> list[dict]:
        """Return information about all currently mapped regions."""
        return [
            {
                "vaddr": f"0x{region.vaddr:x}",
                "size": region.size,
                "flags": int(region.flags),
                "physical_base": f"0x{region.physical_base:x}",
                "pages": len(region.block.pages),
            }
            for region in self._regions.values()
        ]
