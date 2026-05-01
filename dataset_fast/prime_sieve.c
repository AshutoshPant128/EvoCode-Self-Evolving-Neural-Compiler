#include <stdio.h>
#include <string.h>

#define LIMIT 500000

static char sieve[LIMIT + 1];

int main() {
    int count = 0;
    for (int rep = 0; rep < 20; rep++) {
        memset(sieve, 1, sizeof(sieve));
        sieve[0] = sieve[1] = 0;
        for (int i = 2; i * i <= LIMIT; i++)
            if (sieve[i])
                for (int j = i * i; j <= LIMIT; j += i)
                    sieve[j] = 0;
        count = 0;
        for (int i = 2; i <= LIMIT; i++)
            if (sieve[i]) count++;
    }
    printf("%d\n", count);
    return 0;
}

