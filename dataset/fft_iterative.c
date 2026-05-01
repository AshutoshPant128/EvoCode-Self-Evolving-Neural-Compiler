#include <stdio.h>
#include <math.h>
#include <stdlib.h>

#define N 65536
#define PI 3.14159265358979323846

double real_part[N], imag_part[N];

void bit_reverse(int n) {
    int j = 0;
    for (int i = 1; i < n; i++) {
        int bit = n >> 1;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j ^= bit;
        if (i < j) {
            double tr = real_part[i]; real_part[i] = real_part[j]; real_part[j] = tr;
            double ti = imag_part[i]; imag_part[i] = imag_part[j]; imag_part[j] = ti;
        }
    }
}

void fft(int n) {
    bit_reverse(n);
    for (int len = 2; len <= n; len <<= 1) {
        double ang = 2 * PI / len;
        double wreal = cos(ang), wimag = sin(ang);
        for (int i = 0; i < n; i += len) {
            double curreal = 1.0, curimag = 0.0;
            for (int j = 0; j < len / 2; j++) {
                double ur = real_part[i+j], ui = imag_part[i+j];
                double vr = real_part[i+j+len/2]*curreal - imag_part[i+j+len/2]*curimag;
                double vi = real_part[i+j+len/2]*curimag + imag_part[i+j+len/2]*curreal;
                real_part[i+j] = ur + vr; imag_part[i+j] = ui + vi;
                real_part[i+j+len/2] = ur - vr; imag_part[i+j+len/2] = ui - vi;
                double newreal = curreal*wreal - curimag*wimag;
                curimag = curreal*wimag + curimag*wreal;
                curreal = newreal;
            }
        }
    }
}

int main() {
    for (int i = 0; i < N; i++) { real_part[i] = (double)(i % 256); imag_part[i] = 0.0; }
    for (int rep = 0; rep < 5; rep++) fft(N);
    printf("%.6f\n", real_part[1]);
    return 0;
}
