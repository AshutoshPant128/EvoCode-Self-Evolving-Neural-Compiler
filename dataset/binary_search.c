#include <stdio.h>

int binary_search(int *arr, int n, int target) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (arr[mid] == target) return mid;
        else if (arr[mid] < target) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

int main() {
    int n = 10000;
    int arr[10000];
    for (int i = 0; i < n; i++) arr[i] = i * 2;
    long found = 0;
    for (int i = 0; i < 5000000; i++) {
        if (binary_search(arr, n, i % 20000) >= 0) found++;
    }
    printf("%ld\n", found);
    return 0;
}
