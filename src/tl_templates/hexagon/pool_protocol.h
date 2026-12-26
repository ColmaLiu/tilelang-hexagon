// The control buffer of a Session's record pool, shared by its kernels
// (pool.h) and the agent (host/pool_service.h, C). Offsets are in lines of 128
// bytes. A line has one writer, and the last word it writes is the first.
#ifndef TL_HEXAGON_POOL_PROTOCOL_H_
#define TL_HEXAGON_POOL_PROTOCOL_H_

enum {
  TL_POOL_MAGIC = 0x4c4f4f50,
  TL_POOL_LINE_WORDS = 32,
  TL_POOL_MAX_IDS = 256, // of one request or hint
  TL_POOL_MAX_PIECES = 8,

  // The agent writes these when it creates the pool: magic, slots, records,
  // pieces, then from word 8 on the fd and the bytes of each piece.
  TL_POOL_HEADER = 0,
  TL_POOL_PIECES_WORD = 8,
  // And this: the last request and hint it took, the number of the call.
  TL_POOL_STATE = 1,

  // A kernel writes these. A request is its ids, then their number and the
  // number of all ids requested before, then the ticket. A hint has no such
  // sum. A release is the number of all ids requested up to the last one that
  // is no longer used.
  TL_POOL_REQUEST = 2,
  TL_POOL_RELEASE = 3,
  TL_POOL_HINT = 4,
  TL_POOL_FAILED = 5, // the call that a kernel gave up on, and why
  TL_POOL_WAITED = 6, // time spent waiting, in units of 16 timer ticks
  TL_POOL_REQUEST_COUNT = 7,
  TL_POOL_HINT_COUNT = 8,
  TL_POOL_REQUEST_IDS = 16,
  TL_POOL_HINT_IDS = 24,

  // The agent writes these: ticket, slot, generation of each requested id.
  // Every record read into a slot gives it a new generation. Generation 0
  // means that the call has failed.
  TL_POOL_REPLIES = 32,
  TL_POOL_REPLY_WORDS = 4,

  // The rest belongs to the DSP: what its workers share, then two words for
  // each slot, the generation that a worker claimed and the one whose stale
  // cache lines are gone.
  TL_POOL_LOCAL = 64,
  TL_POOL_CLEAN = 66,
};

// Why a kernel gave up.
enum {
  TL_POOL_EXPIRED = 1, // no answer in time
  TL_POOL_MISUSED = 2, // a wrong index or number of ids, or no request
  TL_POOL_CACHE = 3,   // cache maintenance failed
};

#endif // TL_HEXAGON_POOL_PROTOCOL_H_
