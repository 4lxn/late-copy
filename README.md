# late-copy

A small library that sits in front of `libcuda` on Linux and delivers large `cuMemcpyHtoD` copies as late as CUDA allows. A program that waits correctly still works, apart from the cases listed below; a program that forgets to wait reads zeros every time instead of failing once in a while.

## Why

`cuMemcpyHtoD` is called synchronous, but for pageable memory (ordinary `malloc`) the [CUDA documentation](https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html) says:

> The function will return once the pageable buffer has been copied to the staging memory for DMA transfer to device memory, but the DMA to final destination may not have completed.

The [legacy default stream](https://docs.nvidia.com/cuda/cuda-driver-api/stream-sync-behavior.html) and blocking streams are ordered with that copy. A stream created with `CU_STREAM_NON_BLOCKING` is not, so work on it can read the old contents of the buffer. Whether it does depends on timing, so a program can look fine for a long time. (Checked against the CUDA Driver API manual 13.5.)

## Use

```sh
make
LD_LIBRARY_PATH=$PWD/lib your_program    # if it loads CUDA with dlopen("libcuda.so")
LD_PRELOAD=$PWD/lib/libcuda.so your_program    # if it is linked against libcuda
```

It needs the NVIDIA driver, not the CUDA toolkit. At exit it prints how many copies it held; if `held=0`, it tested nothing. Run it again with `LATE_COPY_FIX=1`, which delivers right after every copy: if the failure stays, it is not this problem; if it goes away, look for a missing wait. The usual fix is `cuStreamSynchronize(NULL)` between the copy and the work.

`make test` checks it with [`examples/stale_read.c`](examples/stale_read.c): one incorrect program that must be caught and several correct ones that must not. Not every wrapped function has a test.

## What it shows, and what it does not

The failure is **forced**. It shows that the program does not wait, not how often it fails on its own. A clean run only covers the copies that were held and the code that ran.

**Held:** `cuMemcpyHtoD` above 64 KB from pageable memory. The 64 KB limit is not in the documentation: it is where late copies started in our measurements.

**Delivered before:** `cuStreamSynchronize`, `cuStreamQuery`, kernel launches, graph launches, host functions, callbacks, events, `cuStreamWaitEvent`, copies and memsets, on the default stream or a blocking stream; and `cuCtxSynchronize`.

**It may accuse a correct program** that relies on ordering the library cannot see:

- OptiX, or any other library that receives the default stream or a blocking stream and submits work itself
- `cuCtxSynchronize_v2`, `cuCtxRecordEvent`, `cuCtxWaitEvent`
- graphics interop, external semaphores, batched copies, peer copies, `cuMemAllocAsync`, `cuMemFreeAsync`, and array copies other than `cuMemcpyDtoA`, 2D and 3D, on the default stream or a blocking stream
- a legacy `cuLaunch` or `cuLaunchGrid`

If you get a failure, confirm in the code that the wait is really missing.

**It does not see:**

- programs that use the CUDA runtime API (`cudaMemcpy`), PyTorch and similar, because they find the driver functions another way (`cuGetProcAddress`)
- code built with `CUDA_API_PER_THREAD_DEFAULT_STREAM`
- programs that load `libcuda.so.1` by that name with `dlopen`
- asynchronous, 2D, 3D and array uploads

Linux only. Only one library can stand in for `libcuda.so` at a time. Tested only with driver 580.196.07 on an RTX 3060 and an RTX 4060.

## The case it was written for

Angelo 2.4.0 to 3.3.2 built its OptiX acceleration structures on a non-blocking stream without waiting for the uploads. Frames came out wrong now and then, with exit code 0: [call-me-sensei-app/angelo#13](https://github.com/call-me-sensei-app/angelo/issues/13). With this library, the same scene on each card gave:

| Wrong frames | Angelo 3.2.0 | Angelo 4.0.0 (fixed) |
|---|---|---|
| RTX 3060 | 10 of 10 | 0 of 10 |
| RTX 4060 | 10 of 10 | 0 of 10 |

## License

MIT
