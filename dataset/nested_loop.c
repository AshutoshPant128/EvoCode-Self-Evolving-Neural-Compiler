#include <stdio.h>

#define N 10000

int main() {
    long long sum = 0;

    for(int rep = 0; rep < 50; rep++) {
        for(int i=0;i<N;i++) {
            for(int j=0;j<N;j++) {
                sum += i*j;
            }
        }
    }

    printf("%lld\n",sum);
}