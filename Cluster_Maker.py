import numpy as np
from sklearn.cluster import AgglomerativeClustering

# ==========================
# CONFIGURATION
# ==========================
EMBEDDING_FILE = "paper_embeddings.npy"
OUTPUT_CLUSTER_FILE = "paper_clusters.npy"

# Cosine distance threshold (tune this)
DISTANCE_THRESHOLD = 0.35

# ==========================
# MAIN CLUSTERING LOGIC
# ==========================

def main():
    try:
        data = np.load(EMBEDDING_FILE, allow_pickle=True)
    except FileNotFoundError:
        print(f"[ERROR] Embedding file not found: {EMBEDDING_FILE}")
        return

    if len(data) == 0:
        print("[INFO] No embeddings to cluster.")
        return

    # Extract embeddings
    embeddings = np.vstack(data[:, 2])

    # ==========================
    # HIERARCHICAL CLUSTERING
    # ==========================
    clustering_model = AgglomerativeClustering(
        metric="cosine",
        linkage="average",
        distance_threshold=DISTANCE_THRESHOLD,
        n_clusters=None
    )

    cluster_labels = clustering_model.fit_predict(embeddings)

    # ==========================
    # STORE RESULTS
    # ==========================
    clustered_data = []

    for idx, label in enumerate(cluster_labels):
        clustered_data.append([
            data[idx][0],   # filename
            data[idx][1],   # directory
            data[idx][2],   # embedding
            label           # cluster ID
        ])

    clustered_array = np.array(clustered_data, dtype=object)

    np.save(OUTPUT_CLUSTER_FILE, clustered_array)

    print("[SUCCESS] Clustering completed.")
    print(f"Total clusters formed: {len(set(cluster_labels))}")
    print(f"Results saved to: {OUTPUT_CLUSTER_FILE}")


# if __name__ == "__main__":
#     main()
