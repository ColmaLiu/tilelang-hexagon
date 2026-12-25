// Linux builds only. With a cross sysroot of glibc 2.38 or later, C++ sources
// and the static libstdc++ use symbols that an older glibc on the board lacks.
// Define them on top of older ones. This file must not define _GNU_SOURCE,
// which would select the same new symbols here. The C23 functions differ from
// the plain ones only in accepting a 0b prefix.
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/random.h>

long __isoc23_strtol(const char *s, char **end, int base) {
  return strtol(s, end, base);
}
unsigned long __isoc23_strtoul(const char *s, char **end, int base) {
  return strtoul(s, end, base);
}
long long __isoc23_strtoll(const char *s, char **end, int base) {
  return strtoll(s, end, base);
}
unsigned long long __isoc23_strtoull(const char *s, char **end, int base) {
  return strtoull(s, end, base);
}
int __isoc23_sscanf(const char *s, const char *format, ...) {
  va_list args;
  va_start(args, format);
  int count = vsscanf(s, format, args);
  va_end(args);
  return count;
}
int __isoc23_fscanf(FILE *f, const char *format, ...) {
  va_list args;
  va_start(args, format);
  int count = vfscanf(f, format, args);
  va_end(args);
  return count;
}

// glibc 2.36, for std::random_device.
uint32_t arc4random(void) {
  uint32_t value;
  if (getrandom(&value, sizeof(value), 0) != sizeof(value))
    abort();
  return value;
}
