CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra

all: lib/libcuda.so stale_read stale_read_dlopen

# The file must be called libcuda.so so that programs that dlopen("libcuda.so") find it. Linking against the real
# library lets dlsym() on this one reach every function that is not wrapped.
lib/libcuda.so: late_copy.c
	mkdir -p lib
	$(CC) $(CFLAGS) -shared -fPIC -pthread -Wl,-soname,liblate_copy.so -o $@ $< -Wl,--no-as-needed -l:libcuda.so.1 -ldl

stale_read: examples/stale_read.c
	$(CC) $(CFLAGS) -o $@ $< -l:libcuda.so.1

stale_read_dlopen: examples/stale_read.c
	$(CC) $(CFLAGS) -DUSE_DLOPEN -o $@ $< -ldl

test: all
	./test.sh

clean:
	rm -rf lib stale_read stale_read_dlopen

.PHONY: all test clean
