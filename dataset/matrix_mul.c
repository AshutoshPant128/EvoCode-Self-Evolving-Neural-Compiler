#include <stdio.h>

#define N 500

int main() {

    static int A[N][N], B[N][N], C[N][N];

    for(int i=0;i<N;i++)
        for(int j=0;j<N;j++) {
            A[i][j] = i+j;
            B[i][j] = i-j;
            C[i][j] = 0;
        }

    for(int rep = 0; rep < 3; rep++) {
        for(int i=0;i<N;i++)
            for(int j=0;j<N;j++) {
                C[i][j] = 0;
                for(int k=0;k<N;k++)
                    C[i][j] += A[i][k]*B[k][j];
            }
    }

    printf("%d\n",C[0][0]);
}