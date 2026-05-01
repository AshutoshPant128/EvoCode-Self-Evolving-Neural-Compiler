#include <stdio.h>

int main() {
    int n = 20000;
    int arr[20000];
    for (int i = 0; i < n; i++) arr[i] = n - i;
    for (int i = 1; i < n; i++) {
        int key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
    printf("%d\n", arr[n/2]);
    return 0;
}
