#include <stdio.h>

#define N 10000000

int main() {

    static int arr[N];

    for(int i=0;i<N;i++)
        arr[i] = i;

    int *p = arr;

    long long sum = 0;

    for(int rep = 0; rep < 20; rep++) {
        for(int i=0;i<N;i++)
            sum += *(p+i);
    }

    printf("%lld\n",sum);
}