#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <netinet/in.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

/*
 * Small namespace-free launcher for SLA workers.  The policy is assembled
 * by trusted Python code and applies to the complete Codex process tree.
 */

#if defined(__x86_64__)
#define SLA_AUDIT_ARCH AUDIT_ARCH_X86_64
#elif defined(__aarch64__)
#define SLA_AUDIT_ARCH AUDIT_ARCH_AARCH64
#else
#error "unsupported architecture for SLA seccomp filter"
#endif

#define SLA_SOCK_TYPE_MASK 0x0f

/*
 * Vendor the small Landlock ABI 4 UAPI surface used by this launcher instead
 * of depending on the host's linux-libc-dev version.  Ubuntu 20.04 images can
 * run on a new enough host kernel while still shipping pre-Landlock headers.
 * These layouts and values are stable Linux UAPI.
 */
#ifndef SYS_landlock_create_ruleset
#define SYS_landlock_create_ruleset 444
#endif
#ifndef SYS_landlock_add_rule
#define SYS_landlock_add_rule 445
#endif
#ifndef SYS_landlock_restrict_self
#define SYS_landlock_restrict_self 446
#endif

#define LANDLOCK_CREATE_RULESET_VERSION (1U << 0)
#define LANDLOCK_RULE_PATH_BENEATH 1
#define LANDLOCK_RULE_NET_PORT 2

#define LANDLOCK_ACCESS_FS_EXECUTE (1ULL << 0)
#define LANDLOCK_ACCESS_FS_WRITE_FILE (1ULL << 1)
#define LANDLOCK_ACCESS_FS_READ_FILE (1ULL << 2)
#define LANDLOCK_ACCESS_FS_READ_DIR (1ULL << 3)
#define LANDLOCK_ACCESS_FS_REMOVE_DIR (1ULL << 4)
#define LANDLOCK_ACCESS_FS_REMOVE_FILE (1ULL << 5)
#define LANDLOCK_ACCESS_FS_MAKE_CHAR (1ULL << 6)
#define LANDLOCK_ACCESS_FS_MAKE_DIR (1ULL << 7)
#define LANDLOCK_ACCESS_FS_MAKE_REG (1ULL << 8)
#define LANDLOCK_ACCESS_FS_MAKE_SOCK (1ULL << 9)
#define LANDLOCK_ACCESS_FS_MAKE_FIFO (1ULL << 10)
#define LANDLOCK_ACCESS_FS_MAKE_BLOCK (1ULL << 11)
#define LANDLOCK_ACCESS_FS_MAKE_SYM (1ULL << 12)
#define LANDLOCK_ACCESS_FS_REFER (1ULL << 13)
#define LANDLOCK_ACCESS_FS_TRUNCATE (1ULL << 14)
#define LANDLOCK_ACCESS_NET_BIND_TCP (1ULL << 0)
#define LANDLOCK_ACCESS_NET_CONNECT_TCP (1ULL << 1)

struct landlock_ruleset_attr {
    uint64_t handled_access_fs;
    uint64_t handled_access_net;
};

struct landlock_path_beneath_attr {
    uint64_t allowed_access;
    int32_t parent_fd;
} __attribute__((packed));

struct landlock_net_port_attr {
    uint64_t allowed_access;
    uint64_t port;
};

/*
 * Landlock ABI 4 restricts TCP ports but deliberately has no UDP policy.
 * Codex reaches its HTTPS proxy over TCP and needs no UDP socket inside the
 * worker.  Deny datagram/raw sockets, and io_uring setup so it cannot be used
 * as an alternate socket-creation surface.  Also deny creation of a new
 * session so the trusted manager can reap all descendant process groups by
 * session ID before evaluation.  Codex still needs setpgid for unified exec.
 * Other ordinary shell/Python syscalls remain available.
 */
static int restrict_unproxied_network(int isolate_ipc) {
    struct sock_filter filter[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
                 offsetof(struct seccomp_data, arch)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SLA_AUDIT_ARCH, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
                 offsetof(struct seccomp_data, nr)),
#ifdef __NR_io_uring_setup
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_io_uring_setup, 8, 0),
#else
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, UINT32_MAX, 8, 0),
#endif
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_setsid, 7, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_socket, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
                 offsetof(struct seccomp_data, args[1])),
        BPF_STMT(BPF_ALU | BPF_AND | BPF_K, SLA_SOCK_TYPE_MASK),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SOCK_DGRAM, 2, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SOCK_RAW, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA)),
    };
    /*
     * The rootless mount/PID sandbox shares the manager's network namespace
     * to reach its existing loopback proxy. Abstract UNIX sockets also share
     * that namespace, so opt-in IPC isolation must deny socket() outside TCP.
     * Stream socketpair() remains available within the worker process tree;
     * datagram pairs are denied because sendto() could reach host UNIX IPC.
     * Close unrelated inherited descriptors in the trusted launcher before exec.
     * Session keyrings survive user namespaces and exec, so deny all three
     * key-management syscalls instead of exposing the manager's inherited keys.
     * x32 shares AUDIT_ARCH_X86_64 but uses other syscall numbers.
     */
    struct sock_filter isolated_filter[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
                 offsetof(struct seccomp_data, arch)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SLA_AUDIT_ARCH, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
                 offsetof(struct seccomp_data, nr)),
#ifdef __NR_keyctl
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_keyctl, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA)),
#endif
#ifdef __NR_add_key
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_add_key, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA)),
#endif
#ifdef __NR_request_key
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_request_key, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA)),
#endif
#if defined(__x86_64__)
        BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, 0x40000000U, 18, 0),
#else
        BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, 0, 18, 0),
#endif
#ifdef __NR_io_uring_setup
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_io_uring_setup, 17, 0),
#else
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, UINT32_MAX, 17, 0),
#endif
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_setsid, 16, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_socket, 3, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_socketpair, 0, 13),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
                 offsetof(struct seccomp_data, args[0])),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AF_UNIX, 4, 12),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
                 offsetof(struct seccomp_data, args[0])),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AF_INET, 2, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AF_INET6, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA)),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
                 offsetof(struct seccomp_data, args[1])),
        BPF_STMT(BPF_ALU | BPF_AND | BPF_K, SLA_SOCK_TYPE_MASK),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SOCK_STREAM, 0, 5),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
                 offsetof(struct seccomp_data, args[2])),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, 0, 2, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, IPPROTO_TCP, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA)),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA)),
    };
    struct sock_fprog program = {
        .len = isolate_ipc
            ? (unsigned short)(sizeof(isolated_filter) / sizeof(isolated_filter[0]))
            : (unsigned short)(sizeof(filter) / sizeof(filter[0])),
        .filter = isolate_ipc ? isolated_filter : filter,
    };
    return prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program);
}

static uint64_t fs_read_rights(void) {
    return LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_READ_FILE |
           LANDLOCK_ACCESS_FS_READ_DIR;
}

static uint64_t fs_write_rights(int abi) {
    uint64_t rights = fs_read_rights() | LANDLOCK_ACCESS_FS_WRITE_FILE |
                      LANDLOCK_ACCESS_FS_REMOVE_DIR |
                      LANDLOCK_ACCESS_FS_REMOVE_FILE |
                      LANDLOCK_ACCESS_FS_MAKE_CHAR |
                      LANDLOCK_ACCESS_FS_MAKE_DIR |
                      LANDLOCK_ACCESS_FS_MAKE_REG |
                      LANDLOCK_ACCESS_FS_MAKE_SOCK |
                      LANDLOCK_ACCESS_FS_MAKE_FIFO |
                      LANDLOCK_ACCESS_FS_MAKE_BLOCK |
                      LANDLOCK_ACCESS_FS_MAKE_SYM;
    if (abi >= 2) rights |= LANDLOCK_ACCESS_FS_REFER;
    if (abi >= 3) rights |= LANDLOCK_ACCESS_FS_TRUNCATE;
    return rights;
}

static int add_path_rule(int ruleset_fd, const char *path, uint64_t rights) {
    struct stat st;
    if (stat(path, &st) != 0) {
        fprintf(stderr, "landlock: unavailable allow path: %s\n", path);
        return -1;
    }
    if (!S_ISDIR(st.st_mode)) {
        rights &= LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_READ_FILE |
                  LANDLOCK_ACCESS_FS_WRITE_FILE | LANDLOCK_ACCESS_FS_TRUNCATE;
    }
    int parent_fd = open(path, O_PATH | O_CLOEXEC);
    if (parent_fd < 0) return -1;
    struct landlock_path_beneath_attr rule = {
        .allowed_access = rights,
        .parent_fd = parent_fd,
    };
    int rc = syscall(SYS_landlock_add_rule, ruleset_fd,
                     LANDLOCK_RULE_PATH_BENEATH, &rule, 0);
    close(parent_fd);
    return rc;
}

static int add_port_rule(int ruleset_fd, uint16_t port, uint64_t rights) {
    struct landlock_net_port_attr rule = {
        .allowed_access = rights,
        .port = port,
    };
    return syscall(SYS_landlock_add_rule, ruleset_fd,
                   LANDLOCK_RULE_NET_PORT, &rule, 0);
}

static unsigned long parse_port(const char *text) {
    char *end = NULL;
    errno = 0;
    unsigned long port = strtoul(text, &end, 10);
    if (errno || !end || *end || port > 65535) {
        fprintf(stderr, "landlock: invalid port\n");
        exit(125);
    }
    return port;
}

int main(int argc, char **argv) {
    int abi = syscall(SYS_landlock_create_ruleset, NULL, 0,
                      LANDLOCK_CREATE_RULESET_VERSION);
    if (abi < 4) {
        fprintf(stderr, "landlock: ABI 4 or newer is required\n");
        return 125;
    }

    uint64_t read_rights = fs_read_rights();
    uint64_t write_rights = fs_write_rights(abi);
    struct landlock_ruleset_attr ruleset = {
        .handled_access_fs = write_rights,
        .handled_access_net = LANDLOCK_ACCESS_NET_BIND_TCP |
                              LANDLOCK_ACCESS_NET_CONNECT_TCP,
    };
    int ruleset_fd = syscall(SYS_landlock_create_ruleset, &ruleset,
                             sizeof(ruleset), 0);
    if (ruleset_fd < 0) {
        perror("landlock_create_ruleset");
        return 125;
    }

    int isolate_ipc = 0;
    int i = 1;
    for (; i < argc; i++) {
        if (strcmp(argv[i], "--") == 0) {
            i++;
            break;
        }
        if (strcmp(argv[i], "--isolate-ipc") == 0) {
            isolate_ipc = 1;
            continue;
        }
        if (i + 1 >= argc) {
            fprintf(stderr, "landlock: missing argument\n");
            return 125;
        }
        if (strcmp(argv[i], "--ro") == 0) {
            if (add_path_rule(ruleset_fd, argv[++i], read_rights) != 0) {
                perror("landlock_add_rule(ro)");
                return 125;
            }
        } else if (strcmp(argv[i], "--rw") == 0) {
            if (add_path_rule(ruleset_fd, argv[++i], write_rights) != 0) {
                perror("landlock_add_rule(rw)");
                return 125;
            }
        } else if (strcmp(argv[i], "--connect-port") == 0) {
            unsigned long port = parse_port(argv[++i]);
            if (add_port_rule(ruleset_fd, (uint16_t)port,
                              LANDLOCK_ACCESS_NET_CONNECT_TCP) != 0) {
                perror("landlock_add_rule(connect)");
                return 125;
            }
        } else if (strcmp(argv[i], "--bind-port") == 0) {
            unsigned long port = parse_port(argv[++i]);
            if (add_port_rule(ruleset_fd, (uint16_t)port,
                              LANDLOCK_ACCESS_NET_BIND_TCP) != 0) {
                perror("landlock_add_rule(bind)");
                return 125;
            }
        } else {
            fprintf(stderr, "landlock: unknown option\n");
            return 125;
        }
    }
    if (i >= argc || argv[i] == NULL) {
        fprintf(stderr, "landlock: missing command\n");
        return 125;
    }

    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
        perror("prctl(PR_SET_NO_NEW_PRIVS)");
        return 125;
    }
    if (syscall(SYS_landlock_restrict_self, ruleset_fd, 0) != 0) {
        perror("landlock_restrict_self");
        return 125;
    }
    close(ruleset_fd);
    if (restrict_unproxied_network(isolate_ipc) != 0) {
        perror("prctl(PR_SET_SECCOMP)");
        return 125;
    }
    execvp(argv[i], &argv[i]);
    perror("landlock exec");
    return 126;
}
