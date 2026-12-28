/* stale_read.c - upload a buffer, read it at once from a kernel, and check what the kernel saw.
 *
 *   stale_read [mode]
 *     nonblocking  kernel on a CU_STREAM_NON_BLOCKING stream, no wait     (wrong: may read old data)
 *     wait         the same, after cuStreamSynchronize(NULL)              (correct)
 *     context      the same, after cuCtxSynchronize()                     (correct)
 *     event        the same, after an event recorded on the default stream (correct)
 *     pinned       the same as nonblocking, but uploading from pinned memory (correct)
 *     default      kernel on the default stream, no wait                  (correct)
 *     blocking     kernel on a blocking stream, no wait                   (correct)
 *
 * Exit status: 0 every read was right, 1 at least one stale read, 2 CUDA error or bad usage.
 * No CUDA toolkit is needed, only the driver. Built with -DUSE_DLOPEN it loads libcuda.so at run time.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef unsigned long long DevPtr;
typedef void *Handle;

#define CUDA_FUNCTIONS(F) \
  F(cuInit, (unsigned)) \
  F(cuDeviceGet, (int *, int)) \
  F(cuDeviceGetName, (char *, int, int)) \
  F(cuDevicePrimaryCtxRetain, (Handle *, int)) \
  F(cuCtxSetCurrent, (Handle)) \
  F(cuCtxSynchronize, (void)) \
  F(cuModuleLoadData, (Handle *, const void *)) \
  F(cuModuleGetFunction, (Handle *, Handle, const char *)) \
  F(cuStreamCreate, (Handle *, unsigned)) \
  F(cuStreamSynchronize, (Handle)) \
  F(cuStreamWaitEvent, (Handle, Handle, unsigned)) \
  F(cuEventCreate, (Handle *, unsigned)) \
  F(cuEventRecord, (Handle, Handle)) \
  F(cuMemAlloc_v2, (DevPtr *, size_t)) \
  F(cuMemFree_v2, (DevPtr)) \
  F(cuMemHostAlloc, (void **, size_t, unsigned)) \
  F(cuMemcpyHtoD_v2, (DevPtr, const void *, size_t)) \
  F(cuMemcpyDtoH_v2, (void *, DevPtr, size_t)) \
  F(cuLaunchKernel, (Handle, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, Handle, void **, void **))

#ifdef USE_DLOPEN
#  define DECLARE(name, args) static int(*name) args;
#else
#  define DECLARE(name, args) extern int name args;
#endif
CUDA_FUNCTIONS(DECLARE)

#define OK(call) \
  do { \
    int r_ = (call); \
    if (r_) { fprintf(stderr, "%s failed: %d\n", #call, r_); exit(2); } \
  } while (0)

/* dst[i] = src[i], one thread per element, blocks of 256 threads */
static const char *PTX =
    ".version 6.0\n.target sm_60\n.address_size 64\n"
    ".visible .entry copy(.param .u64 src, .param .u64 dst)\n{\n"
    " .reg .b32 %r<5>; .reg .b64 %d<6>;\n"
    " ld.param.u64 %d1, [src]; ld.param.u64 %d2, [dst];\n"
    " mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r1, 256, %r2;\n"
    " mul.wide.u32 %d3, %r3, 4; add.u64 %d4, %d1, %d3; add.u64 %d5, %d2, %d3;\n"
    " ld.global.u32 %r4, [%d4]; st.global.u32 [%d5], %r4; ret;\n}\n";

enum { COUNT = 256 * 256, BYTES = COUNT * 4, ROUNDS = 500, NON_BLOCKING = 1 };

int main(int argc, char **argv)
{
  static const char *const modes[] = {"nonblocking", "wait", "context", "event", "pinned", "default", "blocking"};
  const char *mode = argc > 1 ? argv[1] : modes[0];
  size_t known = 0;
  while (known < sizeof modes / sizeof *modes && strcmp(mode, modes[known])) known++;
  if (argc > 2 || known == sizeof modes / sizeof *modes) { fprintf(stderr, "unknown mode, see stale_read.c\n"); return 2; }
#define IS(name) (!strcmp(mode, name))

#ifdef USE_DLOPEN
  void *lib = dlopen("libcuda.so", RTLD_NOW);
  if (!lib) { fprintf(stderr, "%s\n", dlerror()); return 2; }
#  define LOAD(name, args) \
    if (!(name = dlsym(lib, #name))) { fprintf(stderr, "%s not found\n", #name); return 2; }
  CUDA_FUNCTIONS(LOAD)
#endif

  int device;
  char name[128];
  Handle ctx, module, kernel, stream = NULL, event;
  DevPtr src, dst, scratch;
  uint32_t *host, *back = malloc(BYTES);
  OK(cuInit(0));
  OK(cuDeviceGet(&device, 0));
  OK(cuDeviceGetName(name, sizeof name, device));
  OK(cuDevicePrimaryCtxRetain(&ctx, device));
  OK(cuCtxSetCurrent(ctx));
  OK(cuModuleLoadData(&module, PTX));
  OK(cuModuleGetFunction(&kernel, module, "copy"));
  OK(cuEventCreate(&event, 0));
  if (!IS("default")) OK(cuStreamCreate(&stream, IS("blocking") ? 0 : NON_BLOCKING));
  OK(cuMemAlloc_v2(&src, BYTES));
  OK(cuMemAlloc_v2(&dst, BYTES));
  if (IS("pinned")) OK(cuMemHostAlloc((void **)&host, BYTES, 0));
  else host = malloc(BYTES);
  if (!host || !back) return 2;

  int stale = 0;
  for (uint32_t round = 1; round <= ROUNDS; round++) {
    for (int i = 0; i < COUNT; i++) host[i] = round;
    OK(cuMemcpyHtoD_v2(src, host, BYTES));
    /* Real programs often allocate between the copy and the work. It changes the timing, but it is not a wait. */
    OK(cuMemAlloc_v2(&scratch, 4 << 20));
    if (IS("wait")) OK(cuStreamSynchronize(NULL));
    if (IS("context")) OK(cuCtxSynchronize());
    if (IS("event")) { OK(cuEventRecord(event, NULL)); OK(cuStreamWaitEvent(stream, event, 0)); }
    void *args[] = {&src, &dst};
    OK(cuLaunchKernel(kernel, COUNT / 256, 1, 1, 256, 1, 1, 0, stream, args, NULL));
    OK(cuStreamSynchronize(stream));
    OK(cuMemcpyDtoH_v2(back, dst, BYTES));
    OK(cuMemFree_v2(scratch));
    for (int i = 0; i < COUNT; i++)
      if (back[i] != round) { stale++; break; }
  }
  printf("%s, %s: %d stale reads in %d rounds\n", name, mode, stale, ROUNDS);
  return stale ? 1 : 0;
}
