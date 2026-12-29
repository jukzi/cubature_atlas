"""Physical-memory budgets for numerical search, not fixed problem-size caps.

Each calculation gets at most half the currently available physical RAM for
its estimated dense working set. Count temporary copies as well as arrays
explicitly retained by the solver. Refresh the budget before a new fit, so
other searches and applications reduce the allowance automatically.
"""
import ctypes
import os
from pathlib import Path
import sys


def windows_available_bytes():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
            *[(name, ctypes.c_uint64) for name in (
                "total_phys", "avail_phys", "total_page", "avail_page",
                "total_virtual", "avail_virtual", "avail_extended")],
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return int(status.avail_phys)
    return None


def cgroup_available_bytes(root=Path("/sys/fs/cgroup")):
    """Respect finite Linux container limits as well as host MemAvailable."""
    paths = [(root, "memory.max", "memory.current"),
             (root / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes")]
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            _, controllers, relative = line.split(":", 2)
            if not controllers:
                base = root
                maximum, current = "memory.max", "memory.current"
            elif "memory" in controllers.split(","):
                base = root / "memory"
                maximum, current = "memory.limit_in_bytes", "memory.usage_in_bytes"
            else:
                continue
            group = base / relative.lstrip("/")
            while group.is_relative_to(base):
                paths.append((group, maximum, current))
                if group == base:
                    break
                group = group.parent
    except (OSError, ValueError):
        pass
    available = []
    for path, maximum, current in paths:
        try:
            limit = int((path / maximum).read_text().strip())
            used = int((path / current).read_text().strip())
        except (OSError, ValueError):
            continue  # Missing controller or an unlimited ("max") cgroup.
        if 0 < limit < 2**60:  # Linux v1 represents unlimited as LONG_MAX.
            available.append(max(0, limit - used))
    return min(available, default=None)


def available_ram_bytes():
    """Return available physical bytes (None if the OS cannot report them)."""
    if sys.platform == "win32":
        try:
            return windows_available_bytes()
        except (AttributeError, OSError):
            return None
    available = None
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    break
        except (OSError, ValueError):
            pass
    if available is None:
        try:
            pages = os.sysconf("SC_AVPHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages >= 0 and page_size > 0:
                available = pages * page_size
        except (AttributeError, OSError, ValueError):
            pass
    if sys.platform.startswith("linux"):
        container = cgroup_available_bytes()
        if container is not None:
            available = container if available is None else min(available, container)
    return available


def workspace_budget_bytes():
    available = available_ram_bytes()
    # No arbitrary ceiling on systems without a supported RAM query.
    return sys.maxsize if available is None else available // 2


def dense_element_budget(explicit=None, *, copies=3):
    """Float64 entry allowance; copies accounts for simultaneous temporaries.

    An explicitly requested maximum may narrow the RAM-based allowance, never
    enlarge it beyond available memory.
    """
    budget = workspace_budget_bytes() // (8 * copies)
    return budget if explicit is None else min(budget, explicit)
