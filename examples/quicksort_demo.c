#include <stdio.h>

#define N 5000

static int arr[N];

void swap(int *a, int *b) {
    int t = *a;
    *a = *b;
    *b = t;
}

int partition(int low, int high) {
    int pivot = arr[high];
    int i = low - 1;
    for (int j = low; j < high; j++) {
        if (arr[j] < pivot) {
            i++;
            swap(&arr[i], &arr[j]);
        }
    }
    swap(&arr[i + 1], &arr[high]);
    return i + 1;
}

void quicksort(int low, int high) {
    if (low < high) {
        int pi = partition(low, high);
        quicksort(low, pi - 1);
        quicksort(pi + 1, high);
    }
}

int main() {
    long long checksum = 0;

    for (int rep = 0; rep < 200; rep++) {
        for (int i = 0; i < N; i++)
            arr[i] = (N - i + rep * 7) % N;

        quicksort(0, N - 1);

        for (int i = 0; i < N; i++)
            checksum += arr[i] * (i + 1);
    }

    printf("Checksum: %lld\n", checksum);
    return 0;
}

