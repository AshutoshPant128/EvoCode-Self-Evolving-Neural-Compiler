#include <stdio.h>

int fib(int n) {
    if(n <= 1)
        return n;

    return fib(n-1) + fib(n-2);
}

int main() {
    int sum = 0;
    for(int i = 35; i <= 42; i++) {
        sum += fib(i);
    }
    printf("%d\n", sum);
}