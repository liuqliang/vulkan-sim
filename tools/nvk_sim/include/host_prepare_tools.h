#ifndef VSIM_HOST_PREPARE_TOOLS_H
#define VSIM_HOST_PREPARE_TOOLS_H

#include <errno.h>
#include <spawn.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

extern char **environ;

/* Host preparation only: do not inject the Simulator into compiler tools.
 * Build an independent envp; never change the multithreaded parent's env.
 * Return the same encoded child status used by the old system() callers.
 */
static inline int vsim_run_prepare_tool(char *const argv[])
{
   size_t count = 0;
   while (environ[count]) ++count;
   char **child_env = (char **)malloc((count + 1) * sizeof(char *));
   if (!child_env) return -1;
   size_t used = 0;
   for (size_t i = 0; i < count; ++i)
      if (strncmp(environ[i], "LD_PRELOAD=", 11))
         child_env[used++] = environ[i];
   child_env[used] = NULL;
   pid_t child;
   int error = posix_spawnp(&child, argv[0], NULL, NULL, argv, child_env);
   free(child_env);
   if (error) { errno = error; return -1; }
   int status;
   while (waitpid(child, &status, 0) < 0)
      if (errno != EINTR) return -1;
   return status;
}

#endif
