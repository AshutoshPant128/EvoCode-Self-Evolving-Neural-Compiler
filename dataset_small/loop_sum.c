#include <stdio.h>

#define N 5000000

int main() {
    long long sum = 0;

    for(int rep = 0; rep < 20; rep++) {
        for(int i = 0; i < N; i++) {
            sum += i;
        }
    }

    printf("%lld\n", sum);
    return 0;
}