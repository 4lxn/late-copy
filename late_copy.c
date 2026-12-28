// late_copy.c - makes a legal but rare CUDA timing happen every time.
//
// A synchronous cuMemcpyHtoD from pageable host memory may return before the data has reached the device. The copy is
// ordered with the legacy default stream and with blocking streams, but not with streams created with
// CU_STREAM_NON_BLOCKING. Work on such a stream can read the old contents of the buffer; whether it does depends on
// timing, so a missing wait can go unnoticed.
//
// This library stands in front of libcuda. It stages every pageable cuMemcpyHtoD above 64 KB, zeroes the destination,
// and delivers the data only when the program does something that CUDA orders after that copy (the wrappers below).
// Code that relies on one of those operations reads its data. Code that does not reads zeros.
//
// LATE_COPY_FIX=1 delivers right after every copy. It is the reference run: whatever still fails is not this problem.
//
// Linux only. No NVIDIA header is needed: the few types used are declared here.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef int Result;                // CUresult, 0 is success
typedef unsigned long long DevPtr; // CUdeviceptr
typedef void *Handle;              // CUstream, CUcontext, CUevent, CUfunction, CUarray, CUgraphExec
typedef struct {                   // CUDA_LAUNCH_PARAMS, up to the stream
  unsigned grid[3], block[3], shared_bytes;
  Handle stream;
} LaunchConfig;

enum { SMALL_COPY = 65536, NON_BLOCKING = 1, POINTER_MEMORY_TYPE = 2 };

typedef struct { DevPtr dst, base; Handle ctx; void *data; size_t size; } Copy;
static Copy *held;
static size_t held_count, held_capacity;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

enum Reason { BY_STREAM_SYNC, BY_CTX_SYNC, BY_OTHER, BY_FIX, REASONS };
static unsigned long n_held, n_dropped, n_direct, n_errors, n_delivered[REASONS];
static int fix;
static void *libcuda;

static Result (*real_htod)(DevPtr, const void *, size_t);
static Result (*real_memset)(DevPtr, unsigned char, size_t);
static Result (*real_stream_sync)(Handle);
static Result (*real_stream_flags)(Handle, unsigned *);
static Result (*real_ctx_get)(Handle *);
static Result (*real_pointer_attribute)(void *, int, DevPtr);
static Result (*real_address_range)(DevPtr *, size_t *, DevPtr);

static void *find(const char *name)
{
  void *f = dlsym(libcuda, name);
  if (!f) { fprintf(stderr, "late_copy: %s not found in libcuda.so.1\n", name); _exit(97); }
  return f;
}

__attribute__((constructor)) static void start(void)
{
  libcuda = dlopen("libcuda.so.1", RTLD_NOW);
  if (!libcuda) { fprintf(stderr, "late_copy: %s\n", dlerror()); _exit(97); }
  real_htod = find("cuMemcpyHtoD_v2");
  real_memset = find("cuMemsetD8_v2");
  real_stream_sync = find("cuStreamSynchronize");
  real_stream_flags = find("cuStreamGetFlags");
  real_ctx_get = find("cuCtxGetCurrent");
  real_pointer_attribute = find("cuPointerGetAttribute");
  real_address_range = find("cuMemGetAddressRange_v2");
  const char *value = getenv("LATE_COPY_FIX");
  fix = value && *value && strcmp(value, "0");
  fprintf(stderr, "late_copy: loaded, fix=%d\n", fix);
}

__attribute__((destructor)) static void finish(void)
{
  fprintf(stderr,
          "late_copy: held=%lu delivered: stream sync=%lu context sync=%lu other ordered work=%lu fix=%lu | "
          "freed before delivery=%lu still held=%zu passed through=%lu errors=%lu\n",
          n_held, n_delivered[BY_STREAM_SYNC], n_delivered[BY_CTX_SYNC], n_delivered[BY_OTHER], n_delivered[BY_FIX],
          n_dropped, held_count, n_direct, n_errors);
}

// Call with the lock held. Delivers, in order, the copies made in the current context, and waits for them to arrive.
static void deliver_locked(enum Reason reason)
{
  Handle ctx = NULL;
  size_t kept = 0, sent = 0;
  if (!held_count) return;
  if (real_ctx_get(&ctx)) n_errors++;
  for (size_t i = 0; i < held_count; i++) {
    if (held[i].ctx != ctx) { held[kept++] = held[i]; continue; }
    if (real_htod(held[i].dst, held[i].data, held[i].size)) n_errors++;
    free(held[i].data);
    sent++;
  }
  held_count = kept;
  n_delivered[reason] += sent;
  if (sent && real_stream_sync(NULL)) n_errors++;
}

static void deliver(enum Reason reason)
{
  pthread_mutex_lock(&lock);
  deliver_locked(reason);
  pthread_mutex_unlock(&lock);
}

// Is this stream ordered with the copy? Yes for NULL, CU_STREAM_LEGACY (1), CU_STREAM_PER_THREAD (2) and every stream
// created without CU_STREAM_NON_BLOCKING.
static int ordered(Handle stream)
{
  unsigned flags;
  if ((uintptr_t)stream <= 2) return 1;
  return !real_stream_flags(stream, &flags) && !(flags & NON_BLOCKING);
}

static void before_work_on(Handle stream)
{
  if (ordered(stream)) deliver(BY_OTHER);
}

Result cuMemcpyHtoD_v2(DevPtr dst, const void *src, size_t size)
{
  unsigned type;
  DevPtr base = 0;
  size_t range;
  void *data = NULL;
  Handle ctx = NULL;
  Copy *grown;
  // Not held: copies up to 64 KB (never seen late in our measurements) and copies from memory CUDA knows, such as
  // pinned memory (documented as synchronous). For any other pointer the attribute query fails.
  int pageable = size > SMALL_COPY && real_pointer_attribute(&type, POINTER_MEMORY_TYPE, (DevPtr)(uintptr_t)src) != 0;

  pthread_mutex_lock(&lock);
  if (pageable && !real_address_range(&base, &range, dst) && !real_ctx_get(&ctx)) data = malloc(size);
  if (data && held_count == held_capacity) {
    size_t capacity = held_capacity ? held_capacity * 2 : 64;
    if ((grown = realloc(held, capacity * sizeof *held))) { held = grown; held_capacity = capacity; }
    else { free(data); data = NULL; }
  }
  if (!data) {
    if (pageable) n_errors++;
    n_direct++;
    deliver_locked(BY_OTHER);
    pthread_mutex_unlock(&lock);
    return real_htod(dst, src, size);
  }
  memcpy(data, src, size);
  Result r = real_memset(dst, 0, size);
  if (real_stream_sync(NULL)) n_errors++;
  held[held_count++] = (Copy){dst, base, ctx, data, size};
  n_held++;
  if (fix) deliver_locked(BY_FIX);
  pthread_mutex_unlock(&lock);
  return r;
}

// Every wrapper below delivers first and then calls the real function.
#define WRAP(name, params, args, before) \
  Result name params \
  { \
    static Result(*real) params; \
    if (!real) real = find(#name); \
    before; \
    return real args; \
  }

// Explicit waits.
WRAP(cuStreamSynchronize, (Handle s), (s), if (ordered(s)) deliver(BY_STREAM_SYNC))
WRAP(cuStreamQuery, (Handle s), (s), if (ordered(s)) deliver(BY_STREAM_SYNC))
WRAP(cuCtxSynchronize, (void), (), deliver(BY_CTX_SYNC))

// Work and events on the default stream or on a blocking stream.
WRAP(cuLaunchKernel,
     (Handle f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned shared, Handle s,
      void **params, void **extra),
     (f, gx, gy, gz, bx, by, bz, shared, s, params, extra), before_work_on(s))
WRAP(cuLaunchKernelEx, (const LaunchConfig *c, Handle f, void **params, void **extra), (c, f, params, extra),
     if (c) before_work_on(c->stream))
WRAP(cuLaunchHostFunc, (Handle s, void (*f)(void *), void *data), (s, f, data), before_work_on(s))
WRAP(cuStreamAddCallback, (Handle s, void (*f)(Handle, Result, void *), void *data, unsigned flags), (s, f, data, flags),
     before_work_on(s))
WRAP(cuGraphLaunch, (Handle g, Handle s), (g, s), before_work_on(s))
WRAP(cuEventRecord, (Handle e, Handle s), (e, s), before_work_on(s))
WRAP(cuEventRecordWithFlags, (Handle e, Handle s, unsigned flags), (e, s, flags), before_work_on(s))
WRAP(cuStreamWaitEvent, (Handle s, Handle e, unsigned flags), (s, e, flags), before_work_on(s))
WRAP(cuMemcpyAsync, (DevPtr d, DevPtr a, size_t n, Handle s), (d, a, n, s), before_work_on(s))
WRAP(cuMemcpyHtoDAsync_v2, (DevPtr d, const void *a, size_t n, Handle s), (d, a, n, s), before_work_on(s))
WRAP(cuMemcpyDtoHAsync_v2, (void *d, DevPtr a, size_t n, Handle s), (d, a, n, s), before_work_on(s))
WRAP(cuMemcpyDtoDAsync_v2, (DevPtr d, DevPtr a, size_t n, Handle s), (d, a, n, s), before_work_on(s))
WRAP(cuMemcpy2DAsync_v2, (const void *p, Handle s), (p, s), before_work_on(s))
WRAP(cuMemcpy3DAsync_v2, (const void *p, Handle s), (p, s), before_work_on(s))
WRAP(cuMemsetD8Async, (DevPtr d, unsigned char v, size_t n, Handle s), (d, v, n, s), before_work_on(s))
WRAP(cuMemsetD16Async, (DevPtr d, unsigned short v, size_t n, Handle s), (d, v, n, s), before_work_on(s))
WRAP(cuMemsetD32Async, (DevPtr d, unsigned v, size_t n, Handle s), (d, v, n, s), before_work_on(s))

// Calls without a stream argument run on the default stream.
WRAP(cuMemcpy, (DevPtr d, DevPtr a, size_t n), (d, a, n), deliver(BY_OTHER))
WRAP(cuMemcpyDtoH_v2, (void *d, DevPtr a, size_t n), (d, a, n), deliver(BY_OTHER))
WRAP(cuMemcpyDtoD_v2, (DevPtr d, DevPtr a, size_t n), (d, a, n), deliver(BY_OTHER))
WRAP(cuMemcpyDtoA_v2, (Handle d, size_t o, DevPtr a, size_t n), (d, o, a, n), deliver(BY_OTHER))
WRAP(cuMemcpy2D_v2, (const void *p), (p), deliver(BY_OTHER))
WRAP(cuMemcpy2DUnaligned_v2, (const void *p), (p), deliver(BY_OTHER))
WRAP(cuMemcpy3D_v2, (const void *p), (p), deliver(BY_OTHER))
WRAP(cuMemsetD8_v2, (DevPtr d, unsigned char v, size_t n), (d, v, n), deliver(BY_OTHER))
WRAP(cuMemsetD16_v2, (DevPtr d, unsigned short v, size_t n), (d, v, n), deliver(BY_OTHER))
WRAP(cuMemsetD32_v2, (DevPtr d, unsigned v, size_t n), (d, v, n), deliver(BY_OTHER))

// Freeing the destination: that copy no longer reaches anyone.
static void drop(DevPtr base)
{
  size_t kept = 0;
  pthread_mutex_lock(&lock);
  for (size_t i = 0; i < held_count; i++) {
    if (held[i].base == base) { free(held[i].data); n_dropped++; }
    else held[kept++] = held[i];
  }
  held_count = kept;
  pthread_mutex_unlock(&lock);
}
WRAP(cuMemFree_v2, (DevPtr p), (p), drop(p))
