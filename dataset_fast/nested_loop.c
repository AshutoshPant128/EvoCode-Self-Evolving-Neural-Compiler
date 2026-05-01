#include <stdio.h>

int main() {
    long long total = 0;
    for (int i = 0; i < 500; i++)
        for (int j = 0; j < 500; j++)
            for (int k = 0; k < 500; k++)
                total += (i ^ j ^ k);
    printf("%lld\n", total);
    return 0;
}

