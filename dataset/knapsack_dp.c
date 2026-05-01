#include <stdio.h>
#include <stdlib.h>

int main() {
    int n = 500, W = 10000;
    int *wt = malloc(n * sizeof(int));
    int *val = malloc(n * sizeof(int));
    int *dp = calloc(W + 1, sizeof(int));

    for (int i = 0; i < n; i++) {
        wt[i] = (i * 17 + 3) % 100 + 1;
        val[i] = (i * 31 + 7) % 200 + 1;
    }

    for (int i = 0; i < n; i++) {
        for (int w = W; w >= wt[i]; w--) {
            int with_item = dp[w - wt[i]] + val[i];
            if (with_item > dp[w]) dp[w] = with_item;
        }
    }

    printf("%d\n", dp[W]);
    free(wt); free(val); free(dp);
    return 0;
}
