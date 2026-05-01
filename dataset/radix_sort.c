#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void counting_sort(int *arr, int n, int exp) {
    int *output = malloc(n * sizeof(int));
    int count[10] = {0};
    for (int i = 0; i < n; i++) count[(arr[i] / exp) % 10]++;
    for (int i = 1; i < 10; i++) count[i] += count[i - 1];
    for (int i = n - 1; i >= 0; i--) {
        output[count[(arr[i] / exp) % 10] - 1] = arr[i];
        count[(arr[i] / exp) % 10]--;
    }
    memcpy(arr, output, n * sizeof(int));
    free(output);
}

int main() {
    int n = 100000;
    int *arr = malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) arr[i] = (i * 7919) % 1000000;
    int max_val = 999999;
    for (int exp = 1; max_val / exp > 0; exp *= 10)
        counting_sort(arr, n, exp);
    printf("%d\n", arr[n/2]);
    free(arr);
    return 0;
}
