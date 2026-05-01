#include <stdio.h>
#include <string.h>

#define MAX_N 50
long memo[MAX_N + 1];
int computed[MAX_N + 1];

long fib(int n) {
    if (n <= 1) return n;
    if (computed[n]) return memo[n];
    computed[n] = 1;
    memo[n] = fib(n - 1) + fib(n - 2);
    return memo[n];
}

int main() {
    long total = 0;
    for (int rep = 0; rep < 50000000; rep++) {
        memset(computed, 0, sizeof(computed));
        total += fib(45);
    }
    printf("%ld\n", total);
    return 0;
}
