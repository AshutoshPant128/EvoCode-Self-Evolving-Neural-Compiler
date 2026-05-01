#include <stdio.h>
#include <stdlib.h>

#define N 5000000

void quicksort(int arr[], int low, int high) {

    if(low >= high)
        return;

    int pivot = arr[high];
    int i = low - 1;

    for(int j=low;j<high;j++) {

        if(arr[j] < pivot) {

            i++;

            int t = arr[i];
            arr[i] = arr[j];
            arr[j] = t;
        }
    }

    int t = arr[i+1];
    arr[i+1] = arr[high];
    arr[high] = t;

    int p = i+1;

    quicksort(arr, low, p-1);
    quicksort(arr, p+1, high);
}

int main() {

    static int arr[N];

    // Initialize with pseudo-random data
    for(int i=0;i<N;i++)
        arr[i] = (i * 1103515245 + 12345) & 0x7fffffff;

    quicksort(arr,0,N-1);

    printf("%d\n",arr[0]);
    return 0;
}