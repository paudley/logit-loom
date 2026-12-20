// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Model-free check of the weight loader's page-cache release (core/page_release.h
// in the patched stable-diffusion.cpp tree). Usage: page_release_test WORK_DIR
//
// Protects three behaviors of the loader's per-tensor release:
//   1. after a tensor's file range has been read, release() drops exactly that
//      range from the page cache and leaves the neighbouring ranges resident;
//   2. a file that cannot be opened is reported with its errno, so the load fails
//      instead of continuing without a descriptor;
//   3. an advisory failure is returned as an error number, never thrown, so the
//      loader can warn and continue.
//
// The kernel may ignore the advice, and tmpfs ignores it entirely, so the first
// check reports SKIP (exit 77) on tmpfs rather than a false pass or failure.

#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "core/page_release.h"

namespace {

constexpr size_t kPage  = 4096;
constexpr size_t kPages = 1024;  // 4 MiB

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) {
        ++failures;
    }
}

// Number of resident pages of [first_page, first_page + count) in `path`.
size_t resident_pages(const std::string& path, size_t first_page, size_t count) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::perror("open");
        std::exit(2);
    }
    void* map = ::mmap(nullptr, kPages * kPage, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        std::perror("mmap");
        std::exit(2);
    }
    std::vector<unsigned char> vec(kPages);
    if (::mincore(map, kPages * kPage, vec.data()) != 0) {
        std::perror("mincore");
        std::exit(2);
    }
    size_t resident = 0;
    for (size_t i = first_page; i < first_page + count; ++i) {
        resident += vec[i] & 1u;
    }
    ::munmap(map, kPages * kPage);
    ::close(fd);
    return resident;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s WORK_DIR\n", argv[0]);
        return 2;
    }
    const std::string path = std::string(argv[1]) + "/weights.bin";

    // A weight file read the way the loader reads it: buffered stream reads.
    {
        std::vector<char> data(kPages * kPage, 'w');
        std::ofstream out(path, std::ios::binary);
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
        out.close();
        int fd = ::open(path.c_str(), O_RDONLY);
        ::fsync(fd);  // dirty pages are not droppable
        ::close(fd);
        std::ifstream in(path, std::ios::binary);
        in.read(data.data(), static_cast<std::streamsize>(data.size()));
        if (!in) {
            std::fprintf(stderr, "read back failed\n");
            return 2;
        }
    }

    struct statfs fs {};
    if (::statfs(argv[1], &fs) != 0) {
        std::perror("statfs");
        return 2;
    }
    constexpr long kTmpfsMagic = 0x01021994;
    if (fs.f_type == kTmpfsMagic) {
        std::printf("SKIP: %s is tmpfs, which ignores the advice\n", argv[1]);
        return 77;
    }

    constexpr size_t kFirst = 256;
    constexpr size_t kCount = 512;
    check(resident_pages(path, 0, kPages) == kPages, "file is fully cached before release");

    PageRelease release;
    check(release.open(path) == 0, "open succeeds for an existing file");
    check(release.release(kFirst * kPage, kCount * kPage) == 0, "release of a range reports success");
    check(resident_pages(path, kFirst, kCount) == 0, "released range leaves the page cache");
    check(resident_pages(path, 0, kFirst) == kFirst, "pages before the range stay cached");
    check(resident_pages(path, kFirst + kCount, kPages - kFirst - kCount) == kPages - kFirst - kCount,
          "pages after the range stay cached");

    PageRelease missing;
    check(missing.open(std::string(argv[1]) + "/absent.bin") == ENOENT, "an unopenable file reports its errno");
    check(missing.release(0, kPage) == EBADF, "release without a descriptor returns EBADF instead of throwing");

    return failures == 0 ? 0 : 1;
}
