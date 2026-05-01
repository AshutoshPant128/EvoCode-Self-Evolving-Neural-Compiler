#include <stdio.h>
#include <stdlib.h>

int min3(int a, int b, int c) {
    int m = a < b ? a : b;
    return m < c ? m : c;
}

int main() {
    int n = 2000;
    char *a = malloc(n + 1);
    char *b = malloc(n + 1);
    for (int i = 0; i < n; i++) { a[i] = 'a' + (i * 13) % 26; b[i] = 'a' + (i * 19) % 26; }
    a[n] = b[n] = '\0';

    int **dp = malloc((n + 1) * sizeof(int *));
    for (int i = 0; i <= n; i++) dp[i] = malloc((n + 1) * sizeof(int));

    for (int i = 0; i <= n; i++) dp[i][0] = i;
    for (int j = 0; j <= n; j++) dp[0][j] = j;

    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= n; j++) {
            if (a[i-1] == b[j-1]) dp[i][j] = dp[i-1][j-1];
            else dp[i][j] = 1 + min3(dp[i-1][j], dp[i][j-1], dp[i-1][j-1]);
        }
    }

    printf("%d\n", dp[n][n]);
    for (int i = 0; i <= n; i++) free(dp[i]);
    free(dp); free(a); free(b);
    return 0;
}
