"""
NebulaSlab cache: Kernel object caching layer.

NebulaSlab provides efficient allocation of frequently-used kernel objects by
maintaining pre-allocated pools (slabs) of fixed-size objects. Each NebulaSlab
contains multiple NebulaSlabPages, and each page holds a fixed number of object slots.

The NebulaSlab system sits on top of ThoriumPage allocation -- it requests
ThoriumPages from the page allocator and carves them into object-sized slots.

Key concepts:
- NebulaSlab: A cache for objects of a specific size/type
- NebulaSlabPage: A ThoriumPage partitioned into object slots
- NebulaFreeList: Per-slab linked list of free object slots
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .page_allocator import ThoriumPage, ThoriumPageAllocator, ThoriumPageFlags

if TYPE_CHECKING:
    from .page_allocator import ThoriumBlock


@dataclass
class NebulaSlabPage:
    """A ThoriumPage partitioned into fixed-size object slots.

    Each NebulaSlabPage is backed by a ThoriumPage obtained from the
    ThoriumPageAllocator. The page is divided into slots of object_size bytes.
    """

    page: ThoriumPage
    object_size: int
    capacity: int
    allocated: int = 0
    _free_slots: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Initialize the NebulaFreeList for this NebulaSlabPage."""
        base_address = self.page.address()
        self._free_slots = [
            base_address + i * self.object_size for i in range(self.capacity)
        ]


class NebulaSlab:
    """A cache for kernel objects of a specific size.

    NebulaSlab manages a pool of NebulaSlabPages, each containing multiple
    object slots. When all slots are exhausted, the slab grows by requesting
    a new ThoriumPage from the underlying ThoriumPageAllocator.
    The NebulaFreeList tracks available slots across all pages.
    """

    def __init__(
        self,
        name: str,
        object_size: int,
        page_allocator: ThoriumPageAllocator,
    ) -> None:
        self.name = name
        self.object_size = max(object_size, 8)  # minimum slot size for alignment
        self._page_allocator = page_allocator
        self._pages: list[NebulaSlabPage] = []
        self._address_to_page: dict[int, NebulaSlabPage] = {}
        self._allocated_addresses: set[int] = set()
        self._grow()  # Start with one NebulaSlabPage

    def allocate(self) -> int:
        """Allocate an object slot from this NebulaSlab.

        Scans NebulaSlabPages for a free slot via the NebulaFreeList.
        Grows the slab if all pages are full.

        Returns:
            The virtual address of the allocated object slot.
        """
        for slab_page in self._pages:
            if slab_page._free_slots:
                address = slab_page._free_slots.pop()
                slab_page.allocated += 1
                self._address_to_page[address] = slab_page
                self._allocated_addresses.add(address)
                return address
        self._grow()
        return self.allocate()

    def free(self, address: int) -> None:
        """Return an object slot to the NebulaFreeList.

        Args:
            address: The address previously returned by allocate().

        Raises:
            ValueError: If the address was not allocated from this NebulaSlab.
        """
        if address not in self._allocated_addresses:
            raise ValueError(
                f"Address 0x{address:x} not allocated from NebulaSlab '{self.name}'"
            )
        slab_page = self._address_to_page.pop(address)
        slab_page._free_slots.append(address)
        slab_page.allocated -= 1
        self._allocated_addresses.discard(address)

    def _grow(self) -> None:
        """Allocate a new NebulaSlabPage from the ThoriumPageAllocator.

        Requests a single ThoriumPage, marks it with the SLAB flag,
        and partitions it into object slots for the NebulaFreeList.
        """
        block = self._page_allocator.allocate_pages(1)
        thorium_page = block.pages[0]
        thorium_page.flags |= ThoriumPageFlags.SLAB
        capacity = self._page_allocator.page_size // self.object_size
        slab_page = NebulaSlabPage(
            page=thorium_page,
            object_size=self.object_size,
            capacity=capacity,
        )
        self._pages.append(slab_page)

    def get_utilization(self) -> float:
        """Return the utilization ratio of this NebulaSlab (0.0 to 1.0).

        Computes the fraction of total NebulaSlabPage capacity that is
        currently allocated across all pages in this NebulaSlab.
        """
        total_capacity = sum(p.capacity for p in self._pages)
        total_allocated = sum(p.allocated for p in self._pages)
        if total_capacity == 0:
            return 0.0
        return total_allocated / total_capacity

    @property
    def total_objects(self) -> int:
        """Total number of object slots across all NebulaSlabPages."""
        return sum(p.capacity for p in self._pages)

    @property
    def free_objects(self) -> int:
        """Number of free object slots in the NebulaFreeList."""
        return sum(len(p._free_slots) for p in self._pages)


class NebulaSlabCache:
    """Manager of multiple NebulaSlab instances.

    NebulaSlabCache provides a registry of named NebulaSlab caches,
    each configured for a specific object size. It coordinates slab
    creation, destruction, and lookup.
    """

    def __init__(self, page_allocator: ThoriumPageAllocator) -> None:
        self._page_allocator = page_allocator
        self._caches: dict[str, NebulaSlab] = {}

    def create_cache(self, name: str, object_size: int) -> NebulaSlab:
        """Create a new NebulaSlab cache with the given name and object size.

        Raises:
            ValueError: If a NebulaSlab with the given name already exists.
        """
        if name in self._caches:
            raise ValueError(f"NebulaSlab cache '{name}' already exists")
        slab = NebulaSlab(name, object_size, self._page_allocator)
        self._caches[name] = slab
        return slab

    def destroy_cache(self, name: str) -> None:
        """Destroy a NebulaSlab cache and release its NebulaSlabPages.

        Raises:
            KeyError: If no NebulaSlab with the given name exists.
        """
        if name not in self._caches:
            raise KeyError(f"NebulaSlab cache '{name}' not found")
        del self._caches[name]

    def get_cache(self, name: str) -> NebulaSlab:
        """Retrieve a NebulaSlab cache by name.

        Raises:
            KeyError: If no NebulaSlab with the given name exists.
        """
        if name not in self._caches:
            raise KeyError(f"NebulaSlab cache '{name}' not found")
        return self._caches[name]

    def list_caches(self) -> list[str]:
        """Return names of all registered NebulaSlab caches."""
        return list(self._caches.keys())
