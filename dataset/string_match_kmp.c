#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void compute_lps(const char *pattern, int m, int *lps) {
    int len = 0;
    lps[0] = 0;
    int i = 1;
    while (i < m) {
        if (pattern[i] == pattern[len]) { len++; lps[i] = len; i++; }
        else if (len != 0) { len = lps[len - 1]; }
        else { lps[i] = 0; i++; }
    }
}

int kmp_search(const char *text, int n, const char *pattern, int m, int *lps) {
    int count = 0, i = 0, j = 0;
    while (i < n) {
        if (pattern[j] == text[i]) { i++; j++; }
        if (j == m) { count++; j = lps[j - 1]; }
        else if (i < n && pattern[j] != text[i]) {
            if (j != 0) j = lps[j - 1];
            else i++;
        }
    }
    return count;
}

int main() {
    int n = 1000000;
    char *text = (char *)malloc(n + 1);
    for (int i = 0; i < n; i++) text[i] = 'a' + (i % 4);
    text[n] = '\0';
    const char *pattern = "abcd";
    int m = 4;
    int lps[4];
    long total = 0;
    for (int rep = 0; rep < 50; rep++) {
        compute_lps(pattern, m, lps);
        total += kmp_search(text, n, pattern, m, lps);
    }
    printf("%ld\n", total);
    free(text);
    return 0;
}
