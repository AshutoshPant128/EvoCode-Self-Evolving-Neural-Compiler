#include <stdio.h>
#include <stdlib.h>

int main() {
    int n = 2000000;
    char *buf = malloc(n + 1);
    for (int i = 0; i < n; i++) {
        if (i % 10 == 0) buf[i] = ',';
        else if (i % 50 == 0) buf[i] = '\n';
        else buf[i] = 'a' + (i % 26);
    }
    buf[n] = '\0';
    long fields = 0, lines = 0;
    int in_field = 0;
    for (int rep = 0; rep < 20; rep++) {
        for (int i = 0; i < n; i++) {
            if (buf[i] == ',') { fields++; in_field = 0; }
            else if (buf[i] == '\n') { lines++; fields++; in_field = 0; }
            else { if (!in_field) { in_field = 1; } }
        }
    }
    printf("%ld %ld\n", fields, lines);
    free(buf);
    return 0;
}
