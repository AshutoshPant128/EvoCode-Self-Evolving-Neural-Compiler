#include <stdio.h>
#include <string.h>

#define MAXN 45

long long memo[MAXN + 1];

long long fib(int n) {
    if (n <= 1) return n;
    if (memo[n] != -1) return memo[n];
    memo[n] = fib(n - 1) + fib(n - 2);
    return memo[n];
}

int main() {
    long long total = 0;
    for (int rep = 0; rep < 1000000; rep++) {
        memset(memo, -1, sizeof(memo));
        total += fib(MAXN);
    }
    printf("%lld\n", total);
    return 0;
}

