#include <stdio.h>

#define N 10000

int main() {
    static int arr[N];
    for (int rep = 0; rep < 5; rep++) {
        for (int i = 0; i < N; i++) arr[i] = N - i;
        for (int i = 1; i < N; i++) {
            int key = arr[i], j = i - 1;
            while (j >= 0 && arr[j] > key) { arr[j + 1] = arr[j]; j--; }
            arr[j + 1] = key;
        }
    }
    printf("%d\n", arr[0]);
    return 0;
}

