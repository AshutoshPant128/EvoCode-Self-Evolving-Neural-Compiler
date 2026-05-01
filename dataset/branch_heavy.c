#include <stdio.h>

#define N 50000000

int main() {

    long long sum = 0;

    for(int i=0;i<N;i++) {

        if(i % 3 == 0)
            sum += i;

        else if(i % 3 == 1)
            sum -= i;

        else
            sum += i/2;
    }

    printf("%lld\n",sum);
}