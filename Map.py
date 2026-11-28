import random
import math
import numpy as np
import matplotlib.pyplot as plt


def tent_map(n):
    """iterate a tent map with x as the initial condition in the domain of x in (0,1), with n steps (default n=5)"""
    x = random.random()
    inputs = []
    outputs = []
    x_input = []
    #print(x)
    for i in range(0, n):
        x_input.append(i)
        inputs.append(x)
        if x < 0.5:
            x = 1.503 * x
        elif x > 0.5:
            x = 1.503 - 1.503 * x
        
        outputs.append(x)
    #print("Input", inputs)
    #print("Output", outputs)
    plt.plot(inputs, outputs)
    plt.show()
    plt.plot(x_input, outputs)
    plt.show()
    return list(outputs)

def combined_sine_logistic_map(dim):
    x = random.random()
    inputs = []
    outputs = []
    x_input = []

    for i in range(0, dim):
        x_input.append(i)
        inputs.append(x)
        x = np.sin(np.pi * 4 * x * (1 - x) * 10**5)
        outputs.append(x)
        
    plt.plot(inputs, outputs)
    plt.show()
    plt.plot(x_input, outputs)
    plt.show()
    return list(outputs)


def ImprovedCircleChaotic_map(dim):
    xxx= random.random()
    YY = [1] * dim
    X = []
    Y = []
    for i in range(dim):
        X.append(i)
        Y.append(xxx)
        xxx = (xxx + 0.4204 - (0.0305 / math.pi) * math.sin(2 * math.pi * xxx)) % 1
        YY[i] = xxx

    print(YY)
    plt.plot(Y, YY)
    plt.show()
    plt.plot(X, YY)
    plt.show()
    return list(YY)
#example
#tent_map(1000)
ImprovedCircleChaotic_map(1000)
#combined_sine_logistic_map(1000)
