#define _GNU_SOURCE

/*
 * Root-only launcher for the untrusted KernelBuilder process.
 *
 * This is deliberately a small, dependency-free seccomp implementation.  It
 * chroots before dropping privileges and installs the filter before execing
 * Python.  The Python process can read only its per-invocation chroot.
 */
#include <errno.h>
#include <grp.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

#if !defined(__x86_64__)
#error "sandbox_launcher currently supports Linux x86-64 only"
#endif

#define SC_DENY(nr)                                                         \
    BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (nr), 0, 1),                       \
    BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA))

static int set_limit(int resource, rlim_t soft, rlim_t hard) {
    struct rlimit lim = {.rlim_cur = soft, .rlim_max = hard};
    return setrlimit(resource, &lim);
}

static int install_filter(void) {
    struct sock_filter filter[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
                 (uint32_t)offsetof(struct seccomp_data, arch)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_X86_64, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
                 (uint32_t)offsetof(struct seccomp_data, nr)),
#ifdef __X32_SYSCALL_BIT
        /* AUDIT_ARCH_X86_64 is shared by the x32 ABI; reject that alternate
         * syscall-number space so deny rules cannot be bypassed. */
        BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, __X32_SYSCALL_BIT, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
#endif

        /* Networking. */
#ifdef __NR_socket
        SC_DENY(__NR_socket),
#endif
#ifdef __NR_socketpair
        SC_DENY(__NR_socketpair),
#endif
#ifdef __NR_connect
        SC_DENY(__NR_connect),
#endif
#ifdef __NR_accept
        SC_DENY(__NR_accept),
#endif
#ifdef __NR_accept4
        SC_DENY(__NR_accept4),
#endif
#ifdef __NR_bind
        SC_DENY(__NR_bind),
#endif
#ifdef __NR_listen
        SC_DENY(__NR_listen),
#endif
#ifdef __NR_sendto
        SC_DENY(__NR_sendto),
#endif
#ifdef __NR_recvfrom
        SC_DENY(__NR_recvfrom),
#endif
#ifdef __NR_sendmsg
        SC_DENY(__NR_sendmsg),
#endif
#ifdef __NR_recvmsg
        SC_DENY(__NR_recvmsg),
#endif
#ifdef __NR_sendmmsg
        SC_DENY(__NR_sendmmsg),
#endif
#ifdef __NR_recvmmsg
        SC_DENY(__NR_recvmmsg),
#endif
#ifdef __NR_shutdown
        SC_DENY(__NR_shutdown),
#endif
#ifdef __NR_setsockopt
        SC_DENY(__NR_setsockopt),
#endif
#ifdef __NR_getsockopt
        SC_DENY(__NR_getsockopt),
#endif

        /* Process creation, cross-process inspection, and namespaces. */
#ifdef __NR_clone
        SC_DENY(__NR_clone),
#endif
#ifdef __NR_clone3
        SC_DENY(__NR_clone3),
#endif
#ifdef __NR_fork
        SC_DENY(__NR_fork),
#endif
#ifdef __NR_vfork
        SC_DENY(__NR_vfork),
#endif
#ifdef __NR_ptrace
        SC_DENY(__NR_ptrace),
#endif
#ifdef __NR_process_vm_readv
        SC_DENY(__NR_process_vm_readv),
#endif
#ifdef __NR_process_vm_writev
        SC_DENY(__NR_process_vm_writev),
#endif
#ifdef __NR_kill
        SC_DENY(__NR_kill),
#endif
#ifdef __NR_tkill
        SC_DENY(__NR_tkill),
#endif
#ifdef __NR_tgkill
        SC_DENY(__NR_tgkill),
#endif
#ifdef __NR_pidfd_open
        SC_DENY(__NR_pidfd_open),
#endif
#ifdef __NR_pidfd_send_signal
        SC_DENY(__NR_pidfd_send_signal),
#endif
#ifdef __NR_unshare
        SC_DENY(__NR_unshare),
#endif
#ifdef __NR_setns
        SC_DENY(__NR_setns),
#endif

        /* Mount and newer mount APIs. */
#ifdef __NR_mount
        SC_DENY(__NR_mount),
#endif
#ifdef __NR_umount2
        SC_DENY(__NR_umount2),
#endif
#ifdef __NR_pivot_root
        SC_DENY(__NR_pivot_root),
#endif
#ifdef __NR_chroot
        SC_DENY(__NR_chroot),
#endif
#ifdef __NR_move_mount
        SC_DENY(__NR_move_mount),
#endif
#ifdef __NR_fsopen
        SC_DENY(__NR_fsopen),
#endif
#ifdef __NR_fsconfig
        SC_DENY(__NR_fsconfig),
#endif
#ifdef __NR_fsmount
        SC_DENY(__NR_fsmount),
#endif
#ifdef __NR_open_tree
        SC_DENY(__NR_open_tree),
#endif
#ifdef __NR_mount_setattr
        SC_DENY(__NR_mount_setattr),
#endif

        /* Kernel attack surface and privileged system management. */
#ifdef __NR_bpf
        SC_DENY(__NR_bpf),
#endif
#ifdef __NR_perf_event_open
        SC_DENY(__NR_perf_event_open),
#endif
#ifdef __NR_userfaultfd
        SC_DENY(__NR_userfaultfd),
#endif
#ifdef __NR_io_uring_setup
        SC_DENY(__NR_io_uring_setup),
#endif
#ifdef __NR_io_uring_enter
        SC_DENY(__NR_io_uring_enter),
#endif
#ifdef __NR_io_uring_register
        SC_DENY(__NR_io_uring_register),
#endif
#ifdef __NR_keyctl
        SC_DENY(__NR_keyctl),
#endif
#ifdef __NR_add_key
        SC_DENY(__NR_add_key),
#endif
#ifdef __NR_request_key
        SC_DENY(__NR_request_key),
#endif
#ifdef __NR_open_by_handle_at
        SC_DENY(__NR_open_by_handle_at),
#endif
#ifdef __NR_name_to_handle_at
        SC_DENY(__NR_name_to_handle_at),
#endif
#ifdef __NR_reboot
        SC_DENY(__NR_reboot),
#endif
#ifdef __NR_kexec_load
        SC_DENY(__NR_kexec_load),
#endif
#ifdef __NR_kexec_file_load
        SC_DENY(__NR_kexec_file_load),
#endif
#ifdef __NR_init_module
        SC_DENY(__NR_init_module),
#endif
#ifdef __NR_finit_module
        SC_DENY(__NR_finit_module),
#endif
#ifdef __NR_delete_module
        SC_DENY(__NR_delete_module),
#endif
#ifdef __NR_swapon
        SC_DENY(__NR_swapon),
#endif
#ifdef __NR_swapoff
        SC_DENY(__NR_swapoff),
#endif
#ifdef __NR_acct
        SC_DENY(__NR_acct),
#endif
#ifdef __NR_quotactl
        SC_DENY(__NR_quotactl),
#endif

        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    struct sock_fprog prog = {
        .len = (unsigned short)(sizeof(filter) / sizeof(filter[0])),
        .filter = filter,
    };
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) return -1;
    if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) != 0) return -1;
    return 0;
}

static void fail(const char *message) {
    dprintf(STDERR_FILENO, "sandbox launcher: %s\n", message);
    _exit(125);
}

int main(int argc, char **argv) {
    if (argc != 4) fail("invalid arguments");
    if (geteuid() != 0) fail("root is required");

    if (clearenv() != 0) fail("clearenv failed");
    if (chdir(argv[1]) != 0 || chroot(".") != 0 || chdir("/") != 0)
        fail("chroot failed");

    if (set_limit(RLIMIT_CPU, 20, 21) != 0 ||
        set_limit(RLIMIT_AS, 768U * 1024U * 1024U, 768U * 1024U * 1024U) != 0 ||
        set_limit(RLIMIT_FSIZE, 8U * 1024U * 1024U, 8U * 1024U * 1024U) != 0 ||
        set_limit(RLIMIT_NOFILE, 24, 24) != 0 ||
        /* clone/fork are denied by seccomp.  Keep this above one because the
         * kernel accounts RLIMIT_NPROC across all concurrent uid-65534 jobs. */
        set_limit(RLIMIT_NPROC, 64, 64) != 0 ||
        set_limit(RLIMIT_CORE, 0, 0) != 0 ||
        set_limit(RLIMIT_STACK, 64U * 1024U * 1024U, 64U * 1024U * 1024U) != 0)
        fail("resource limit setup failed");

    if (setgroups(0, NULL) != 0 || setgid(65534) != 0 || setuid(65534) != 0)
        fail("privilege drop failed");
    if (getuid() != 65534 || geteuid() != 65534 || getgid() != 65534)
        fail("privilege drop verification failed");
    if (prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0) fail("dumpable setup failed");
    if (install_filter() != 0) fail("seccomp setup failed");

    char *const py_argv[] = {
        (char *)"python3", (char *)"-I", (char *)"-S", (char *)"-B",
        argv[2], argv[3], NULL,
    };
    char *const empty_env[] = {NULL};
    execve("/usr/bin/python3", py_argv, empty_env);
    fail("python exec failed");
    return 125;
}
