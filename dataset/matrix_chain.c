#include <stdio.h>
#include <limits.h>

#define N 300
int p[N + 1];
long dp[N][N];

int main() {
    for (int i = 0; i <= N; i++) p[i] = (i * 23 + 10) % 100 + 5;

    for (int i = 0; i < N; i++) dp[i][i] = 0;

    for (int len = 2; len <= N; len++) {
        for (int i = 0; i <= N - len; i++) {
            int j = i + len - 1;
            dp[i][j] = LONG_MAX;
            for (int k = i; k < j; k++) {
                long cost = dp[i][k] + dp[k+1][j] + (long)p[i] * p[k+1] * p[j+1];
                if (cost < dp[i][j]) dp[i][j] = cost;
            }
        }
    }

    printf("%ld\n", dp[0][N-1]);
    return 0;
}
