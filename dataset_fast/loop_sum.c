#include <stdio.h>

int main() {
    long long sum = 0;
    for (int rep = 0; rep < 100; rep++)
        for (int i = 0; i < 100000; i++)
            sum += i * (i + 1);
    printf("%lld\n", sum);
    return 0;
}

