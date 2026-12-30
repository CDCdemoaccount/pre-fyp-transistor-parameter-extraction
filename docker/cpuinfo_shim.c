#define _GNU_SOURCE

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

/*
 * ONNX Runtime's bundled cpuinfo library expects these sysfs files, which are
 * absent in AWS Lambda ARM64. Supply the online CPU range only when the real
 * file is unavailable; all other filesystem calls pass through unchanged.
 */
static const char *const CPU_POSSIBLE =
    "/sys/devices/system/cpu/possible";
static const char *const CPU_PRESENT =
    "/sys/devices/system/cpu/present";

static int is_cpu_topology_path(const char *path) {
    return path != NULL &&
           (strcmp(path, CPU_POSSIBLE) == 0 ||
            strcmp(path, CPU_PRESENT) == 0);
}

static int cpu_range_string(char *buffer, size_t size) {
    long cpu_count = sysconf(_SC_NPROCESSORS_ONLN);
    if (cpu_count <= 0) {
        cpu_count = 1;
    }
    return snprintf(buffer, size, "0-%ld\n", cpu_count - 1);
}

static FILE *open_synthetic_file(void) {
    char content[32];
    int length = cpu_range_string(content, sizeof(content));
    if (length < 0 || (size_t)length >= sizeof(content)) {
        errno = EIO;
        return NULL;
    }

    FILE *stream = fmemopen(NULL, (size_t)length, "w+");
    if (stream == NULL) {
        return NULL;
    }
    if (fwrite(content, 1, (size_t)length, stream) != (size_t)length ||
        fflush(stream) != 0 ||
        fseek(stream, 0, SEEK_SET) != 0) {
        int saved_errno = errno;
        fclose(stream);
        errno = saved_errno;
        return NULL;
    }
    return stream;
}

FILE *fopen(const char *restrict path, const char *restrict mode) {
    FILE *(*real_fopen)(const char *, const char *) =
        (FILE *(*)(const char *, const char *))dlsym(RTLD_NEXT, "fopen");
    if (real_fopen == NULL) {
        errno = ENOSYS;
        return NULL;
    }

    FILE *stream = real_fopen(path, mode);
    if (stream != NULL || !is_cpu_topology_path(path)) {
        return stream;
    }
    return open_synthetic_file();
}

static int open_needs_mode(int flags) {
    if ((flags & O_CREAT) != 0) {
        return 1;
    }
#ifdef O_TMPFILE
    return (flags & O_TMPFILE) == O_TMPFILE;
#else
    return 0;
#endif
}

int open(const char *path, int flags, ...) {
    int (*real_open)(const char *, int, ...) =
        (int (*)(const char *, int, ...))dlsym(RTLD_NEXT, "open");
    if (real_open == NULL) {
        errno = ENOSYS;
        return -1;
    }

    int file_descriptor;
    if (open_needs_mode(flags)) {
        va_list arguments;
        va_start(arguments, flags);
        mode_t mode = va_arg(arguments, mode_t);
        va_end(arguments);
        file_descriptor = real_open(path, flags, mode);
    } else {
        file_descriptor = real_open(path, flags);
    }

    if (file_descriptor >= 0 || !is_cpu_topology_path(path)) {
        return file_descriptor;
    }

    char content[32];
    int length = cpu_range_string(content, sizeof(content));
    if (length < 0 || (size_t)length >= sizeof(content)) {
        errno = EIO;
        return -1;
    }

    int synthetic_descriptor = memfd_create("cpuinfo_shim", 0);
    if (synthetic_descriptor < 0) {
        return -1;
    }
    size_t written = 0;
    while (written < (size_t)length) {
        ssize_t result = write(
            synthetic_descriptor,
            content + written,
            (size_t)length - written
        );
        if (result < 0 && errno == EINTR) {
            continue;
        }
        if (result <= 0) {
            int saved_errno = result < 0 ? errno : EIO;
            close(synthetic_descriptor);
            errno = saved_errno;
            return -1;
        }
        written += (size_t)result;
    }
    if (lseek(synthetic_descriptor, 0, SEEK_SET) < 0) {
        int saved_errno = errno;
        close(synthetic_descriptor);
        errno = saved_errno;
        return -1;
    }
    return synthetic_descriptor;
}
