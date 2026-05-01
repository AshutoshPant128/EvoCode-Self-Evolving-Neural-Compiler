#include <stdio.h>

int main() {
    int n = 5000;
    int arr[5000];
    for (int i = 0; i < n; i++) arr[i] = i * 3;
    long found = 0;
    for (int rep = 0; rep < 2000000; rep++) {
        int target = (rep * 7) % 15000;
        for (int i = 0; i < n; i++) {
            if (arr[i] == target) { found++; break; }
        }
    }
    printf("%ld\n", found);
    return 0;
}
