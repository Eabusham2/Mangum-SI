/* Atomic bundle publication for the verified macOS portable update runner.
 * No shell, deletion, traversal, or two-rename fallback. The caller owns the
 * durable old/new receipt journal and validates both complete bundles first. */
#define _DARWIN_C_SOURCE 1
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int integer(const char *text, uintmax_t *result) {
    char *end = NULL;
    if (!*text || strspn(text, "0123456789") != strlen(text)) return 0;
    errno = 0;
    *result = strtoumax(text, &end, 10);
    return errno == 0 && end && *end == '\0';
}

static int app_leaf(const char *name) {
    const size_t length = strlen(name);
    return length > 4 && !strchr(name, '/') && !strchr(name, '\\') &&
        !strcmp(name + length - 4, ".app");
}

static int exact_directory(int fd, const char *leaf, uintmax_t device, uintmax_t inode) {
    struct stat status;
    const int observed = leaf ? fstatat(fd, leaf, &status, AT_SYMLINK_NOFOLLOW) : fstat(fd, &status);
    return observed == 0 && S_ISDIR(status.st_mode) && (uintmax_t)status.st_dev == device &&
        (uintmax_t)status.st_ino == inode;
}

static int refuse(const char *message) {
    fputs(message, stderr);
    fputc('\n', stderr);
    return 1;
}

int main(int argc, char **argv) {
    uintmax_t device, parent_inode, old_inode, staged_inode;
    if (argc != 8 || argv[1][0] != '/' || !app_leaf(argv[2]) || !app_leaf(argv[3]) ||
        !strcmp(argv[2], argv[3]) || !integer(argv[4], &device) || !integer(argv[5], &parent_inode) ||
        !integer(argv[6], &old_inode) || !integer(argv[7], &staged_inode) || old_inode == staged_inode) {
        return refuse("Invalid atomic bundle exchange arguments.");
    }
    const int fd = open(argv[1], O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (fd == -1) return refuse("Could not open the verified parent directory.");
    int code = 0;
    if (!exact_directory(fd, NULL, device, parent_inode)) {
        code = refuse("The verified parent identity changed.");
    } else if (!exact_directory(fd, argv[2], device, old_inode) || !exact_directory(fd, argv[3], device, staged_inode)) {
        code = refuse("The verified bundle identity changed.");
    } else if (renameatx_np(fd, argv[2], fd, argv[3], RENAME_SWAP) != 0) {
        code = refuse("The filesystem refused atomic bundle exchange.");
    } else if (!exact_directory(fd, argv[2], device, staged_inode) || !exact_directory(fd, argv[3], device, old_inode)) {
        code = refuse("Could not confirm the exchanged bundle identities. Recovery must inspect both copies.");
    } else if (fsync(fd) != 0 && errno != EINVAL && errno != ENOTSUP) {
        // If the OS has no directory flush, the atomic exchange still leaves
        // one complete version at the launch path. The journal selects it.
        code = refuse("Could not flush the exchanged parent. Recovery must inspect both copies.");
    }
    close(fd);
    return code;
}
