#include <stdio.h>

#define N 500
int A[N][N], B[N][N];

int main() {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            A[i][j] = i * N + j;
    for (int rep = 0; rep < 200; rep++) {
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++)
                B[j][i] = A[i][j];
    }
    printf("%d\n", B[N/2][N/2]);
    return 0;
}
