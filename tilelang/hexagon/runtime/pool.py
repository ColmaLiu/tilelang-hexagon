"""Pools of file records for Hexagon Sessions.

A kernel can use more data than fits in memory: a file on the device holds N
records, memory holds S of them, and the kernel asks for records by number while
it runs. Its side is ``tl_templates/hexagon/pool.h``. The generated agent
answers and reads (``tl_templates/hexagon/host/pool_service.h``), so this works
without the host. Both are compiled in only when a kernel calls ``tl_pool_*``.
"""

from __future__ import annotations

import math
import operator
import os
import re
import struct
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

from . import fastrpc

if TYPE_CHECKING:
    from .session import DeviceBuffer, Session

# Agent operations. Session has the lower numbers.
OP_POOL, OP_FREE, OP_CLEAR, OP_STATS, OP_ERROR = range(23, 28)
# The kernel status of a call in which a pool failed. 253 to 255 are taken.
STATUS = 252

MAX_POOLS = 16  # of a session
MAX_PIECES = 8
MAX_IDS = 256  # of one request
MAX_RECORDS = 1 << 24
PAGE = 4096
_MAX_PATH = 1023  # bytes of a path the agent accepts
_CONTROL_LINES = 66  # pool_protocol.h, TL_POOL_CLEAN
_TIMER_HZ = 19.2e6

# On the phone two reads at a time give all of its 4 GB/s, one gives 2.8.
# A reader can take several parts of a large record to overlap reads and copies.
READERS = 4
HINT_READERS = 2  # at most, so that a request always finds a free one
MIN_PART = 512 << 10
# The reads of a scan that may replace records at a time, enough to keep the
# readers busy.
SCAN_READS = 2 * READERS


class PoolStats(NamedTuple):
    """Counts since the pool was created."""

    requests: int  # tl_pool_request calls
    hits: int  # ids whose record was there
    misses: int  # ids that had to wait for a read
    prefetched: int  # records read for hints
    bytes_read: int
    wait_seconds: float  # summed over the workers that waited


def used_by(sources) -> bool:
    """Whether a kernel's source calls the pool's helpers."""
    return any(re.search(r"\btl_pool_(request|wait|release|prefetch)(_scan)?\b", source) for source in sources)


def scanned_by(sources) -> bool:
    """Whether a kernel's source has a request or a hint that is a scan."""
    return any(re.search(r"\btl_pool_(request|prefetch)_scan\b", source) for source in sources)


# Every FastRPC call that runs kernels passes through these, one per process.
_CALLS = r"""
static uint32_t* tl_pool_page(int fd) {
  for (int i = 0; i < MAX_BUFFERS; ++i)
    if (g_buffers[i].ptr && g_buffers[i].fd == fd) return (uint32_t*)g_buffers[i].ptr;
  return NULL;
}
static AEEResult tl_pool_run(int p, int32_t kernel, const int32_t* args, int n, const uint8_t* in, int ni, uint8_t* out, int no) {
  tl_pool_begin(p, NULL, NULL);
  return tl_pool_end(p, TL_IFACE_run(g_handles[p], kernel, args, n, in, ni, out, no));
}
static AEEResult tl_pool_pipeline(int p, int32_t kernel, const int32_t* args, int n, int32_t steps, int32_t stage, int32_t stages, int32_t turn) {
  tl_pool_begin(p, NULL, stages > 1 ? (uint32_t*)(g_turn + 128) : NULL);
  return tl_pool_end(p, TL_IFACE_pipeline(g_handles[p], kernel, args, n, steps, stage, stages, turn));
}
static AEEResult tl_pool_stages(int p, const int32_t* schedule, int words, int32_t steps, int32_t total, int32_t turn, uint32_t budget, int32_t flags) {
  uint32_t* page = flags & TL_POOL_DYNAMIC ? tl_pool_page(schedule[flags & TL_POOL_RECYCLE ? 2 : 0]) : NULL;
  uint32_t* end = page ? page + TL_SINGLE_ABORT : NULL;
  if (turn >= 0) {
    end = turn == g_turn_fd ? (uint32_t*)g_turn : tl_pool_page(turn);
    if (end) end += 32;
  }
  tl_pool_begin(p, page, end);
  return tl_pool_end(p, TL_IFACE_stages(g_handles[p], schedule, words, steps, total, turn, budget, flags));
}
// The callers name the process by its handle.
#define TL_IFACE_run(handle, ...) tl_pool_run((int)(&(handle) - g_handles), __VA_ARGS__)
#define TL_IFACE_pipeline(handle, ...) tl_pool_pipeline((int)(&(handle) - g_handles), __VA_ARGS__)
#define TL_IFACE_stages(handle, ...) tl_pool_stages((int)(&(handle) - g_handles), __VA_ARGS__)
"""


def _template(name: str) -> str:
    from tilelang.env import TILELANG_TEMPLATE_PATH

    with open(os.path.join(TILELANG_TEMPLATE_PATH, "tl_templates", "hexagon", name)) as f:
        return f.read()


def agent_source(iface: str, *, dynamic: int, recycle: int, scans: bool = False) -> str:
    """The agent's part, for after its event service. ``dynamic`` and
    ``recycle`` are the flags of a grouped call. ``scans`` adds the policy for
    ``pool_scan.h``."""
    constants = {
        "TL_POOL_STATUS_BASE": fastrpc.KERNEL_STATUS_BASE,
        "TL_POOL_STATUS": STATUS,
        "TL_POOL_MAX_POOLS": MAX_POOLS,
        "TL_POOL_MAX_RECORDS": f"{MAX_RECORDS}u",
        "TL_POOL_READERS": READERS,
        "TL_POOL_HINT_READERS": HINT_READERS,
        "TL_POOL_MIN_PART": f"{MIN_PART}u",
        "TL_POOL_DYNAMIC": dynamic,
        "TL_POOL_RECYCLE": recycle,
        "TL_POOL_SCANS": int(scans),
        "TL_POOL_SCAN_READS": SCAN_READS,
        "TL_OP_POOL": OP_POOL,
        "TL_OP_POOL_FREE": OP_FREE,
        "TL_OP_POOL_CLEAR": OP_CLEAR,
        "TL_OP_POOL_STATS": OP_STATS,
        "TL_OP_POOL_ERROR": OP_ERROR,
    }
    # Defined further down.
    declarations = "static int sync_buffer(int id, uint64_t offset, uint64_t size, int writeback);\n"
    return "".join(
        [
            *(f"#define {name} {value}\n" for name, value in constants.items()),
            declarations,
            _template("pool_protocol.h"),
            _template("pool_scan_protocol.h"),
            _template("host/pool_service.h"),
            _CALLS.replace("TL_IFACE", iface),
        ]
    )


# Include before the cooperative runtime, also in separate kernel units.
SKEL_INCLUDE = """#if defined(__HEXAGON_ARCH__) && __HEXAGON_ARCH__ == 73
#define TL_POOL_YIELD 1
#endif
#include <tl_templates/hexagon/pool.h>
"""


SKEL_STATUS = f"""
static int tl_pool_wrong;
__attribute__((visibility("hidden"))) void tl_pool_wrong_control() {{ __atomic_store_n(&tl_pool_wrong, 1, __ATOMIC_RELAXED); }}
template<class F> static AEEResult tl_pool_dispatch(F invoke) {{
#ifdef TL_POOL_YIELD
  tl_records::begin_kernel();
#endif
  AEEResult status = invoke();
  int wrong = __atomic_exchange_n(&tl_pool_wrong, 0, __ATOMIC_RELAXED);
  return wrong && status == AEE_SUCCESS ? {fastrpc.KERNEL_STATUS_BASE + STATUS:#x} : status;
}}
"""
# After tl_session_address. The agent entered every buffer of the pools into its
# table before a kernel runs, so that workers only read it.
SKEL = """
__attribute__((visibility("hidden"))) uint8_t* tl_pool_address(int fd) { return tl_session_address(fd); }
"""


def _integer(value, name: str, low: int, high: int) -> int:
    try:
        if isinstance(value, bool):
            raise TypeError
        value = operator.index(value)
    except TypeError:
        raise ValueError(f"a pool's {name} must be an integer") from None
    if not low <= value <= high:
        raise ValueError(f"a pool's {name} must be from {low} to {high}, not {value}")
    return value


def _setup_request(process, control, records, slots, start, stride, pieces) -> tuple[bytes, bytes]:
    """The two parts of a pool request separated by the file path length on the wire."""
    head = struct.pack("<BiiIIIQQ", OP_POOL, process, control, records, slots, len(pieces), start, stride)
    return head, b"".join(struct.pack("<iQQ", *piece) for piece in pieces)


class Pool:
    """Records of a file that kernels of one process load while they run.
    Made by :meth:`Session.pool`.

    ``buffers`` holds a :class:`DeviceBuffer` for each piece, ``[slots, bytes]``.
    Pass them and ``control`` to kernels. Kernels only read the buffers and call
    the helpers of ``pool.h`` with ``control``. The host may read the buffers but
    not write them.
    """

    def __init__(self, session: Session, path: str, records: int, pieces, slots: int, process: int, start: int, stride: int | None):
        if session._closed:
            raise ValueError("the Hexagon session is closed")
        if not session._pools_built:
            raise ValueError("no kernel of this session uses a pool. Build the session with a kernel that calls tl_pool_request")
        if len(session._pools) == MAX_POOLS:
            raise ValueError(f"a session has at most {MAX_POOLS} pools")
        if not isinstance(path, str) or not 0 < len(path.encode()) <= _MAX_PATH or "\0" in path:
            raise ValueError(f"a pool's path must be a string of 1 to {_MAX_PATH} bytes")
        records = _integer(records, "number of records", 1, MAX_RECORDS)
        slots = _integer(slots, "number of slots", 1, records)
        process = _integer(process, "process", 0, session.processes - 1)
        start = _integer(start, "start", 0, 1 << 59)
        if isinstance(pieces, (str, bytes)) or not isinstance(pieces, Sequence) or not 1 <= len(pieces) <= MAX_PIECES:
            raise ValueError(f"a pool's pieces must be a list of 1 to {MAX_PIECES} (offset, bytes) pairs")
        checked = []
        for i, piece in enumerate(pieces):
            if not isinstance(piece, Sequence) or len(piece) != 2:
                raise ValueError(f"piece {i} must be an (offset in the record, bytes) pair")
            offset = _integer(piece[0], f"offset of piece {i}", 0, (1 << 31) - 1)
            nbytes = _integer(piece[1], f"bytes of piece {i}", 1, (1 << 31) - 1)
            if nbytes % 128:
                raise ValueError(f"piece {i} has {nbytes} bytes. Slots start on cache lines, so pad it to a multiple of 128")
            if nbytes * slots >= 1 << 31:
                raise ValueError(
                    f"piece {i} needs a buffer of {nbytes * slots} bytes for {slots} slots, and a buffer holds less than 2 GiB. "
                    "Use fewer slots, or split the piece"
                )
            checked.append((offset, nbytes))
        span = max(offset + nbytes for offset, nbytes in checked)
        if stride is None:
            stride = math.ceil(span / PAGE) * PAGE
        stride = _integer(stride, "stride", 1, (1 << 32) - 1)
        if stride < span:
            raise ValueError(f"records of {span} bytes overlap with a stride of {stride}")
        for name, value in (("start", start), ("stride", stride)):
            if value % PAGE:
                raise ValueError(f"a pool reads the file past the page cache, so its {name} must be a multiple of {PAGE}, not {value}")

        self.session, self.path, self.process = session, path, process
        self.records, self.slots, self.pieces = records, slots, tuple(checked)
        self.start, self.stride = start, stride
        self.direct = False
        self._id = None
        buffers = []
        try:
            control = session.buffer(128 * _CONTROL_LINES + 8 * slots, [process])
            buffers.append(control)
            for _, nbytes in checked:
                buffers.append(session.buffer(nbytes * slots, [process]))
            self.control: DeviceBuffer = control
            self.buffers: tuple[DeviceBuffer, ...] = tuple(buffers[1:])
            self._id, self.direct = self._open()
            session._pools[self._id] = self
        except BaseException:
            if not session._closed:
                for buffer in buffers:
                    buffer.free()
            raise
        control._allocation.pool = "control"
        for buffer in self.buffers:
            buffer._allocation.pool = "slots"

    def _setup(self) -> tuple[bytes, bytes]:
        """The request without the file path or its length, as stored in a package."""
        pieces = [(buf.id, *piece) for buf, piece in zip(self.buffers, self.pieces, strict=True)]
        return _setup_request(self.process, self.control.id, self.records, self.slots, self.start, self.stride, pieces)

    def _open(self) -> tuple[int, bool]:
        from .session import _KernelError

        head, parts = self._setup()
        raw = self.path.encode()
        with self.session._exchange():
            self.session._sock.sendall(head + struct.pack("<I", len(raw)) + parts + raw)
            number, direct, length = struct.unpack("<iii", self.session._recv(12))
            error = self.session._recv(length).decode(errors="replace")
            if number < 0:
                raise _KernelError(f"Hexagon session: could not create the pool: {error}")
        return number, bool(direct)

    def _request(self, op: int) -> None:
        self.session._sock.sendall(struct.pack("<Bi", op, self._id))

    def _acknowledged(self, op: int) -> None:
        with self.session._exchange():
            self._request(op)
            if self.session._recv(1)[0]:
                raise RuntimeError(f"Hexagon session: a read of {self.path} does not end, closing the session")

    def stats(self) -> PoolStats:
        """What the pool did so far. A call counts once it has ended."""
        self._check_live()
        with self.session._exchange():
            self._request(OP_STATS)
            *counts, waited = struct.unpack("<6Q", self.session._recv(48))
        return PoolStats(*counts, waited * 16 / _TIMER_HZ)

    def clear(self) -> None:
        """Forget every record, as after creation. The counts of :meth:`stats` stay."""
        self._check_live()
        self._acknowledged(OP_CLEAR)

    def free(self) -> None:
        """Close the file and free the buffers."""
        self._check_live()
        self._acknowledged(OP_FREE)
        del self.session._pools[self._id]
        for buffer in (self.control, *self.buffers):
            buffer._allocation.pool = None
            buffer.free()

    def _check_live(self) -> None:
        # Before an exchange: a mistake of the caller must not end the session.
        if self.session._closed or self.session._pools.get(self._id) is not self:
            raise ValueError("the pool is no longer live")


def failure(session) -> str:
    """Why a pool failed in the last call. Inside an exchange."""
    session._sock.sendall(bytes([OP_ERROR]))
    (length,) = struct.unpack("<I", session._recv(4))
    return session._recv(length).decode(errors="replace")
