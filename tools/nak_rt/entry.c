#include <stdio.h>
extern int nak_vsim_compile(const char *input, const char *output);
int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: nak-vsim-compile input output\n");
        return 2;
    }
    return nak_vsim_compile(argv[1], argv[2]);
}
