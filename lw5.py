import math
import random
import matplotlib.pyplot as plt

FIXED_SEED = False
SEED = 42
if FIXED_SEED:
    random.seed(SEED)
else:
    random.seed()

N1 = 33
N2 = 33
N3 = 34
MU = 0.0
SIGMA = 0.3
K = 3
TOL = 1e-6
MAX_ITER = 100

def generate_points():
    a = random.uniform(0, 1)
    b = random.uniform(0, 1)
    points = []
    for _ in range(N1):
        x = a + random.gauss(MU, SIGMA)
        y = b + random.gauss(MU, SIGMA)
        points.append((x, y))
    for _ in range(N2):
        x = a + 1 + random.gauss(MU, SIGMA)
        y = b + 1 + random.gauss(MU, SIGMA)
        points.append((x, y))
    for _ in range(N3):
        x = a + 2 + random.gauss(MU, SIGMA)
        y = b + 2 + random.gauss(MU, SIGMA)
        points.append((x, y))
    return points, (a, b)

def euclidean(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def mean_point(points):
    if not points:
        return (0.0, 0.0)
    x = sum(p[0] for p in points) / len(points)
    y = sum(p[1] for p in points) / len(points)
    return (x, y)

def silhouette_score(data, labels, k):
    clusters = [[] for _ in range(k)]
    for i, c in enumerate(labels):
        clusters[c].append(i)
    silhouettes = []
    for i, p in enumerate(data):
        ci = labels[i]
        same_cluster = clusters[ci]
        if len(same_cluster) <= 1:
            a_i = 0.0
        else:
            a_i = sum(euclidean(p, data[j]) for j in same_cluster if j != i) / (len(same_cluster) - 1)
        b_i = math.inf
        for cj in range(k):
            if cj == ci or not clusters[cj]:
                continue
            dist = sum(euclidean(p, data[j]) for j in clusters[cj]) / len(clusters[cj])
            b_i = min(b_i, dist)
        s_i = 0 if (a_i == 0 and b_i == 0) else (b_i - a_i) / max(a_i, b_i)
        silhouettes.append(s_i)
    return sum(silhouettes) / len(silhouettes)

def kmeans(data, k=3, max_iter=100, tol=1e-6):
    centers = random.sample(data, k)
    labels = [0] * len(data)
    silhouettes = []
    for it in range(max_iter):
        changed = False
        for i, p in enumerate(data):
            d = [euclidean(p, c) for c in centers]
            new_label = d.index(min(d))
            if labels[i] != new_label:
                labels[i] = new_label
                changed = True
        new_centers = []
        for j in range(k):
            cluster_points = [data[i] for i in range(len(data)) if labels[i] == j]
            new_centers.append(mean_point(cluster_points))
        s = silhouette_score(data, labels, k)
        silhouettes.append(s)
        print(f"Итерация {it + 1}: средний силуэт = {s:.4f}")
        max_shift = max(euclidean(centers[i], new_centers[i]) for i in range(k))
        centers = new_centers
        if max_shift < tol or not changed:
            print(f"Сходимость достигнута на итерации {it + 1}")
            break
    return centers, labels, silhouettes

def plot_clusters(data, labels, centers, filename=None):
    markers = ['o', 's', '^']
    plt.figure(figsize=(8, 6))
    for j in range(K):
        pts = [data[i] for i in range(len(data)) if labels[i] == j]
        if pts:
            xs, ys = zip(*pts)
            plt.scatter(xs, ys, marker=markers[j], label=f'Кластер {j + 1}', alpha=0.7)
    cx, cy = zip(*centers)
    plt.scatter(cx, cy, c='black', s=200, marker='X', label='Центры кластеров')
    plt.title("K-means (Лабораторная №5)")
    plt.legend()
    plt.grid(True)
    if filename:
        plt.savefig(filename, dpi=200)
    plt.show()

def plot_silhouette_history(silhouettes, filename=None):
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(silhouettes) + 1), silhouettes, marker='o')
    plt.title("Изменение среднего коэффициента силуэта по итерациям")
    plt.xlabel("Итерация")
    plt.ylabel("Средний силуэт")
    plt.grid(True)
    if filename:
        plt.savefig(filename, dpi=200)
    plt.show()

def main():
    data, base = generate_points()
    print(f"Базовые числа: a = {base[0]:.4f}, b = {base[1]:.4f}")
    print(f"Сгенерировано {len(data)} точек.\n")
    centers, labels, silhouettes = kmeans(data, K, MAX_ITER, TOL)
    with open("results.txt", "w", encoding="utf-8") as f:
        f.write("Лабораторная работа №5. Метод K-средних\n")
        f.write(f"Базовые числа: a={base[0]:.4f}, b={base[1]:.4f}\n\n")
        for i, s in enumerate(silhouettes, start=1):
            f.write(f"Итерация {i}: средний силуэт = {s:.4f}\n")
        f.write("\nФинальные центры кластеров:\n")
        for i, c in enumerate(centers, start=1):
            f.write(f"  Центр {i}: ({c[0]:.4f}, {c[1]:.4f})\n")
    print("\nРезультаты сохранены в файл results.txt")
    plot_clusters(data, labels, centers, filename="clusters.png")
    plot_silhouette_history(silhouettes, filename="silhouette_history.png")
    print("Графики сохранены: clusters.png, silhouette_history.png")

if __name__ == "__main__":
    main()
