#include <stdio.h>
#include <stdlib.h>

void merge(int *arr, int *tmp, int left, int mid, int right) {
    int i = left, j = mid + 1, k = left;
    while (i <= mid && j <= right) {
        if (arr[i] <= arr[j]) tmp[k++] = arr[i++];
        else tmp[k++] = arr[j++];
    }
    while (i <= mid) tmp[k++] = arr[i++];
    while (j <= right) tmp[k++] = arr[j++];
    for (i = left; i <= right; i++) arr[i] = tmp[i];
}

void merge_sort(int *arr, int *tmp, int left, int right) {
    if (left < right) {
        int mid = (left + right) / 2;
        merge_sort(arr, tmp, left, mid);
        merge_sort(arr, tmp, mid + 1, right);
        merge(arr, tmp, left, mid, right);
    }
}

int main() {
    int n = 100000;
    int *arr = malloc(n * sizeof(int));
    int *tmp = malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) arr[i] = n - i;
    merge_sort(arr, tmp, 0, n - 1);
    printf("%d\n", arr[n/2]);
    free(arr); free(tmp);
    return 0;
}
