// Which requests and hints of a record pool are scans (pool_scan.h). More lines
// of the control buffer in pool_protocol.h, for kernels and the agent (C).
#ifndef TL_HEXAGON_POOL_SCAN_PROTOCOL_H_
#define TL_HEXAGON_POOL_SCAN_PROTOCOL_H_

enum {
  // A kernel writes these before the request or hint itself. The ticket of a
  // scan is in the word that its lowest bit selects, so the last one stays
  // until the agent took it. Any other request leaves the line alone.
  // Words 2 and 3 hold the corresponding group sizes. A nonzero size
  // asks to keep the first id's group for consecutive scans of it.
  TL_POOL_SCAN = 9,
  TL_POOL_HINT_SCAN = 10,
};

#endif // TL_HEXAGON_POOL_SCAN_PROTOCOL_H_
