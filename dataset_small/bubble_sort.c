#include <stdio.h>

#define N 50000

int main() {

    static int arr[N];

    for(int i=0;i<N;i++)
        arr[i] = N-i;

    for(int rep = 0; rep < 5; rep++) {
        // Reset array each rep
        for(int i=0;i<N;i++)
            arr[i] = N-i;

        for(int i=0;i<N;i++) {
            for(int j=0;j<N-1;j++) {

                if(arr[j] > arr[j+1]) {

                    int temp = arr[j];
                    arr[j] = arr[j+1];
                    arr[j+1] = temp;
                }
            }
        }
    }

    printf("%d\n",arr[0]);
}