#define _XOPEN_SOURCE 700

#include "sparkpipe_release_manager_agent.h"
#include "sparkpipe_release_manager_cli_helpers.h"

int main(int argc, char **argv) {
    int32_t ac = (int32_t)argc;
    signal(SIGPIPE, SIG_IGN);
    if (ac < 2) {
        return CliUsage();
    }
    if (strcmp(argv[1], "example") == 0) {
        return CliRunExample(ac, argv);
    }
    if (strcmp(argv[1], "validate") == 0) {
        return CliRunValidate(ac, argv);
    }
    if (strcmp(argv[1], "plan") == 0) {
        return CliRunPlan(ac, argv);
    }
    if (strcmp(argv[1], "sync") == 0) {
        return CliRunSync(ac, argv);
    }
    if (strcmp(argv[1], "agent") == 0) {
        return SparkReleaseManagerRunAgent(ac, argv);
    }
    if (strcmp(argv[1], "serve") == 0) {
        return CliRunServe(ac, argv);
    }
    return CliUsage();
}
