import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

a = np.random.uniform(1, 10)
b = np.random.uniform(1, 10)
n = 150
x = np.random.uniform(0, 5, n)
e = np.random.normal(0, 0.3, n)
y = a * x + b + e

xx = np.linspace(0, 5, 100)
yy_true = a * xx + b

plt.figure(figsize=(7, 5))
plt.scatter(x, y, label='Сгенерированные точки', c='blue')
plt.plot(xx, yy_true, linestyle='--', label=f'Истинная прямая y = {a:.2f}x + {b:.2f}')
plt.xlabel('x'); plt.ylabel('y'); plt.legend()
plt.title('Сгенерированные данные')
plt.show()

dist_to_line = np.abs(y - (a * x + b))
sorted_indices = np.argsort(dist_to_line)

x_sorted = x[sorted_indices]
y_sorted = y[sorted_indices]
train_size = 120
train_x = x_sorted[:train_size]
train_y = y_sorted[:train_size]
test_x = x_sorted[train_size:]
test_y = y_sorted[train_size:]

# Нормализация только для обучения
train_x_norm = (train_x - np.mean(train_x)) / np.std(train_x)
train_y_norm = (train_y - np.mean(train_y)) / np.std(train_y)
test_x_norm = (test_x - np.mean(test_x)) / np.std(test_x)
test_y_norm = (test_y - np.mean(test_y)) / np.std(test_y)
train_features = np.vstack([train_x_norm, train_y_norm]).T
test_features = np.vstack([test_x_norm, test_y_norm]).T

pairs = []
labels = []
for i in range(train_size):
    for j in range(i + 1, train_size):
        xi = train_features[i]
        xj = train_features[j]
        di = np.abs(train_y_norm[i] - (a * train_x_norm[i] + b)) / np.std(train_y)
        dj = np.abs(train_y_norm[j] - (a * train_x_norm[j] + b)) / np.std(train_y)
        if di < dj:
            pairs.append(xi - xj)
            labels.append(1)
        else:
            pairs.append(xj - xi)
            labels.append(1)

X_pairs = np.array(pairs)
y_pairs = np.ones(X_pairs.shape[0])

def compute_grad(w, X, y, lambd):
    w0 = w[0]
    w_rest = w[1:]
    margins = y * (w0 + X.dot(w_rest))
    mask = (margins < 1).astype(float)
    grad_w0 = -np.sum(y * mask)
    grad_wrest = - (X.T @ (y * mask)) + 2 * lambd * w_rest
    return np.concatenate(([grad_w0], grad_wrest))

w = np.zeros(3)
alpha = 0.005
lambd = 0.05
iterations = 5000
m = X_pairs.shape[0]

for it in range(iterations):
    grad = compute_grad(w, X_pairs, y_pairs, lambd)
    w -= alpha * grad / m

print(f"Обученные веса: w0 = {w[0]:.4f}, w1 = {w[1]:.4f}, w2 = {w[2]:.4f}")

test_scores = w[0] + test_features.dot(w[1:])
pred_order = np.argsort(-test_scores)
pred_sorted_x = test_x[pred_order]
pred_sorted_y = test_y[pred_order]

true_dist_test = np.abs(test_y - (a * test_x + b))
true_order = np.argsort(true_dist_test)
true_sorted_x = test_x[true_order]
true_sorted_y = test_y[true_order]

def pairwise_accuracy(features, y_true, scores):
    correct = 0
    total = 0
    n = len(scores)
    for i in range(n):
        for j in range(i + 1, n):
            di = np.abs(y_true[i] - (a * features[i, 0] + b)) / np.std(y_true)
            dj = np.abs(y_true[j] - (a * features[j, 0] + b)) / np.std(y_true)
            true_label = 1 if di < dj else -1
            pred_label = 1 if scores[i] > scores[j] else -1
            if true_label == pred_label:
                correct += 1
            total += 1
    return correct / total if total > 0 else 0.0

acc = pairwise_accuracy(test_features, test_y, test_scores)
print(f"Доля правильно упорядоченных пар на тесте: {acc:.4f}")

plt.figure(figsize=(8, 5))
plt.scatter(test_x, test_y, label='Тестовые точки (в пространстве)', c='blue')
for i, (xxi, yyi) in enumerate(zip(test_x, test_y)):
    plt.text(xxi, yyi, str(i), fontsize=9)
plt.plot(xx, yy_true, linestyle='--', label='Истинная прямая')
plt.title('Тестовые точки (номера — индексы в test set)')
plt.xlabel('x'); plt.ylabel('y'); plt.legend(); plt.grid(True)
plt.show()

plt.figure(figsize=(9, 5))
# Денормализуем предсказанные y для графика (но порядок остаётся тем же)
plt.plot(range(len(pred_sorted_y)), pred_sorted_y, marker='o', label='RankingSVM (предсказано)')
plt.plot(range(len(true_sorted_y)), true_sorted_y, marker='s', label='Истинный порядок (по dist)')
plt.xlabel('Индекс в отсортированном списке (0 — наиболее релевантная)')
plt.ylabel('y')
plt.title('Сравнение порядков: предсказанный vs истинный (на тесте)')
plt.legend(); plt.grid(True)
plt.show()

print("\nTop-10 тестовых точек: (idx_in_test, x, y, true_rank_pos, pred_rank_pos)")

pred_pos = np.empty(len(test_x), dtype=int)
true_pos = np.empty(len(test_x), dtype=int)
for idx in range(len(test_x)):
    pred_pos[idx] = np.where(pred_order == idx)[0][0]
    true_pos[idx] = np.where(true_order == idx)[0][0]

for i in np.argsort(true_pos)[:10]:
    print(f"idx={i:2d}, x={test_x[i]:.3f}, y={test_y[i]:.3f}, true_pos={true_pos[i]}, pred_pos={pred_pos[i]}")