/* Test-only system() forwarding observer. Never linked into the Simulator. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static pthread_once_t resolve_once = PTHREAD_ONCE_INIT;
static int (*libc_system)(const char *);
static void resolve(void) { *(void **)(&libc_system) = dlsym(RTLD_NEXT, "system"); }
static double clock_seconds(clockid_t clock) {
  struct timespec t;
  clock_gettime(clock, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}
static double cpu(const struct rusage *r) {
  return r->ru_utime.tv_sec + r->ru_utime.tv_usec * 1e-6 +
         r->ru_stime.tv_sec + r->ru_stime.tv_usec * 1e-6;
}
static const char *category(const char *s) {
  if (!s) return "null";
  if (!strncmp(s, "python3 ", 8) && strstr(s + 8, "/generate_rt_ptxinfo.py "))
    return "ptxinfo";
  if (!strncmp(s, "mkdir -p ", 9)) return "mkdir";
  if (!strncmp(s, "rm -rf ", 7)) return "rm";
  return "other";
}
int system(const char *command) {
  pthread_once(&resolve_once, resolve);
  if (!libc_system) { errno = ENOSYS; return -1; }
  const char *mode = getenv("STARTUP_CHILD_MODE");
  const char *kind = category(command);
  const int strip = command && mode && !strcmp(mode, "strip") &&
                    strcmp(kind, "other");
  char *isolated = NULL;
  if (strip) {
    static const char prefix[] = "unset LD_PRELOAD; ";
    isolated = malloc(sizeof(prefix) + strlen(command));
    if (!isolated) { errno = ENOMEM; return -1; }
    strcpy(isolated, prefix);
    strcat(isolated, command);
  }
  struct rusage self0, self1, child0, child1;
  getrusage(RUSAGE_SELF, &self0); getrusage(RUSAGE_CHILDREN, &child0);
  const double start = clock_seconds(CLOCK_MONOTONIC);
  const double thread0 = clock_seconds(CLOCK_THREAD_CPUTIME_ID);
  const int status = libc_system(isolated ? isolated : command);
  const int saved_errno = errno;
  const double thread1 = clock_seconds(CLOCK_THREAD_CPUTIME_ID);
  const double end = clock_seconds(CLOCK_MONOTONIC);
  getrusage(RUSAGE_SELF, &self1); getrusage(RUSAGE_CHILDREN, &child1);
  free(isolated);
  const char *path = getenv("STARTUP_SYSTEM_LOG");
  if (path) {
    char line[4096];
    int len = snprintf(line, sizeof(line),
      "%ld\t%ld\t%s\t%d\t%.9f\t%.9f\t%.9f\t%.9f\t%.9f\t%ld\t%ld\t%d\t%.1800s\n",
      (long)getpid(), (long)syscall(SYS_gettid), kind, strip, start, end,
      cpu(&self1)-cpu(&self0), thread1-thread0, cpu(&child1)-cpu(&child0),
      child1.ru_minflt-child0.ru_minflt, child1.ru_majflt-child0.ru_majflt,
      status, command ? command : "<NULL>");
    if (len > 0 && len < (int)sizeof(line)) {
      int fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
      if (fd >= 0) {
        ssize_t written = write(fd, line, len);
        (void)written;
        close(fd);
      }
    }
  }
  errno = saved_errno;
  return status;
}
