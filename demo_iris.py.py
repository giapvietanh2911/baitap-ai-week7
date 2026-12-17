from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

# 1. Tải dữ liệu và chia tập train/test (70/30)
X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 2. Chuẩn hóa đặc trưng (chỉ học tham số trên tập train)
sc = StandardScaler().fit(X_tr)
X_tr_sc = sc.transform(X_tr)
X_te_sc = sc.transform(X_te)

# 3. Huấn luyện và đánh giá k-NN (k=5)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_tr_sc, y_tr)
print("k-NN accuracy (test):", round(knn.score(X_te_sc, y_te), 3))

# 4. Huấn luyện và đánh giá MLP (2 lớp ẩn: 16 và 8 nơ-ron)
mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0)
mlp.fit(X_tr_sc, y_tr)
print("MLP accuracy (test):", round(mlp.score(X_te_sc, y_te), 3))