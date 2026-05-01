#include <stdio.h>

#define N 10000000

int main() {

    static int arr[N];

    for(int i=0;i<N;i++)
        arr[i] = i;

    long long sum = 0;

    for(int rep = 0; rep < 10; rep++) {
        for(int i=0;i<N;i++)
            sum += arr[i];
    }

    printf("%lld\n",sum);
    return 0;
}