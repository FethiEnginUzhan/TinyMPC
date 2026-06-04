// Cross-validation: aynı 5 input için Python ile birebir eşleşmeli
#include <cstdio>
#include "nn_inference.h"

int main() {
    float test_inputs[5][3] = {
        { 0.10f, -0.20f, 0.05f },
        { 0.50f,  0.30f, 0.00f },
        { 0.00f,  0.00f, 0.00f },
        {-0.40f,  0.40f, 0.10f },
        { 0.15f, -0.05f, 0.20f },
    };

    printf("%-30s %-50s\n", "Input", "Output (C)");
    printf("%s\n", "----------------------------------------------------------------------");
    for (int k = 0; k < 5; ++k) {
        float y[3];
        nn_inference(test_inputs[k], y);
        printf("[%6.3f, %6.3f, %6.3f]      [%14.10e, %14.10e, %14.10e]\n",
               test_inputs[k][0], test_inputs[k][1], test_inputs[k][2],
               y[0], y[1], y[2]);
    }
    return 0;
}
