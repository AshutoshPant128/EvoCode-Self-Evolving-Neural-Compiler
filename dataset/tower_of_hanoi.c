#include <stdio.h>

long count = 0;

void hanoi(int n, int from, int to, int aux) {
    if (n <= 0) return;
    hanoi(n - 1, from, aux, to);
    count++;
    hanoi(n - 1, aux, to, from);
}

int main() {
    hanoi(25, 1, 3, 2);
    printf("%ld\n", count);
    return 0;
}
