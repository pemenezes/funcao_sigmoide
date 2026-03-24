# 🧠 Rede Neural — Propagação Direta (Forward Pass) Manual

> Implementação didática do cálculo de forward pass em uma rede neural artificial com camada escondida, utilizando apenas NumPy.

---

## 👤 Autor

**Pedro Henrique Menezes Mariano Silva**  

---

## 🎯 Objetivo

Demonstrar de forma manual e transparente como funciona a **propagação direta** (*forward pass*) em uma rede neural com:

- Camada de entrada com 2 features
- Camada escondida com 3 neurônios e ativação **ReLU**
- Camada de saída com 1 neurônio — suportando tanto **regressão** quanto **classificação binária**

---

## 🏗️ Arquitetura da Rede

```
Entrada (x)         Camada Escondida        Saída
                    (3 neurônios, ReLU)
                                            → Regressão:    z2 (valor contínuo)
  x1 = 1   ──────►  Neurônio 1  ──────►
  x2 = 2   ──────►  Neurônio 2  ──────►    → Classificação: sigmoid(z2) (probabilidade)
            ──────►  Neurônio 3  ──────►
```

---

## ⚙️ Parâmetros da Rede

### Camada Escondida

**Pesos (W1)** — shape `(3, 2)`:

| Neurônio | w₁ | w₂ |
|---|---|---|
| Neurônio 1 | 0.5 | -0.4 |
| Neurônio 2 | 0.3 | 0.8 |
| Neurônio 3 | -0.6 | -0.2 |

**Bias (b1):** `[0.1, 0.2, 0.05]`

### Camada de Saída

**Pesos (W2):** `[0.7, -0.5, 0.9]`  
**Bias (b2):** `0.2`

---

## 🔄 Fluxo de Cálculo

```
z1 = W1 @ x + b1      # Combinação linear — camada escondida
a1 = ReLU(z1)         # Ativação ReLU — zera valores negativos

z2 = W2 @ a1 + b2     # Combinação linear — camada de saída

y_regressao     = z2            # Saída bruta (valor contínuo)
y_classificacao = sigmoid(z2)   # Saída como probabilidade (0 a 1)
```

---

## 📐 Funções de Ativação

### ReLU *(Rectified Linear Unit)*
```
f(z) = max(0, z)
```
Zera valores negativos e mantém os positivos. Usada na camada escondida.

### Sigmóide
```
f(z) = 1 / (1 + e^(-z))
```
Comprime a saída para o intervalo `[0, 1]`, interpretável como probabilidade. Usada para classificação binária.

---

## 🛠️ Tecnologias Utilizadas

- **Python 3.x**
- **NumPy** — operações matriciais e funções matemáticas

---

## 📦 Instalação das Dependências

```bash
pip install numpy
```

---

## ▶️ Como Executar

```bash
python main.py
```

---

## 📊 Exemplo de Saída

```
Saída para regressão: <valor contínuo>
Saída para classificação (probabilidade): <valor entre 0 e 1>
```

---

## 📝 Observações

- Este script implementa **apenas o forward pass** — não há treinamento, backpropagation ou atualização de pesos.
- O objetivo é educacional: visualizar como os dados fluem camada por camada em uma rede neural.
- Para classificação binária, um limiar típico é `0.5`: probabilidade ≥ 0.5 → classe 1, caso contrário → classe 0.
- A mesma rede pode ser usada para **regressão** (saída `z2`) ou **classificação** (saída `sigmoid(z2)`), bastando escolher a função de saída adequada.
