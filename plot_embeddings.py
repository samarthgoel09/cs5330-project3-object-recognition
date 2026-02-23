import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

##PYTHON FILE FOR 2D PLOTTING

# Load embeddings
labels = []
embeddings = []

with open('training_data/embeddings.csv', 'r') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split(',')
        labels.append(parts[0])
        embeddings.append([float(x) for x in parts[1:]])

embeddings = np.array(embeddings)

# PCA to 2D
pca = PCA(n_components=2)
reduced = pca.fit_transform(embeddings)

# Plot
plt.figure(figsize=(10, 8))
colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))

for i, (label, point) in enumerate(zip(labels, reduced)):
    plt.scatter(point[0], point[1], color=colors[i], s=200, zorder=5)
    plt.annotate(label, (point[0], point[1]),
                textcoords="offset points", xytext=(10, 5), fontsize=12)

plt.title('ResNet18 Embeddings Projected to 2D via PCA', fontsize=14)
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('embedding_plot.png', dpi=150)
plt.show()
print("Saved: embedding_plot.png")