#include <stdio.h>

int main() {
    double coeffs[10] = {1.0, -2.5, 3.1, -0.7, 2.2, -1.3, 0.8, -3.4, 1.1, -0.5};
    int degree = 9;
    double total = 0.0;
    for (int i = 0; i < 10000000; i++) {
        double x = (double)(i % 1000) / 100.0;
        double result = coeffs[degree];
        for (int j = degree - 1; j >= 0; j--)
            result = result * x + coeffs[j];
        total += result;
    }
    printf("%.6f\n", total);
    return 0;
}
