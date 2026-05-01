#include <stdio.h>

#define N 1000000

static int arr[N];

int main() {
    for (int i = 0; i < N; i++) arr[i] = i * 3 + 7;

    int found = 0;
    for (int rep = 0; rep < 200; rep++)
        for (int i = 0; i < N; i++)
            if (arr[i] == rep * 1000 + 1) found++;

    printf("%d\n", found);
    return 0;
}

