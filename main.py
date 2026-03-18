import numpy as np

# Entradas
x = np.array([1, 2]) # x1 = 1, x2 = 2

# Pesos da camada escondida (3 neurônios, 2 entradas)
W1 = np.array([
[0.5,-0.4], # Neurônio 1
[0.3, 0.8],
# Neurônio 2
[-0.6,-0.2] # Neurônio 3
])

# Bias da camada escondida
b1 = np.array([0.1, 0.2, 0.05])

# Função de ativação ReLU
def relu(z):
    return np.maximum(0, z)

# Camada escondida (z = Wx + b)
z1 = W1 @ x + b1
a1 = relu(z1)

# Pesos e bias da camada de saída
W2 = np.array([0.7,-0.5, 0.9])
b2 = 0.2

# Saída (z = Wa + b)
z2 = W2 @ a1 + b2



# Função sigmóide (para classificação)
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
# Saída final

y_regressao = z2
y_classificacao = sigmoid(z2)
# Exibir resultados

print("Saída para regressão:", y_regressao)
print("Saída para classificação (probabilidade):",
y_classificacao)