#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main() {
    int n = 5000000;
    char *sieve = calloc(n + 1, 1);
    int count = 0;
    for (int i = 2; i <= n; i++) {
        if (!sieve[i]) {
            count++;
            if ((long)i * i <= n) {
                for (int j = i * i; j <= n; j += i)
                    sieve[j] = 1;
            }
        }
    }
    printf("%d\n", count);
    free(sieve);
    return 0;
}
