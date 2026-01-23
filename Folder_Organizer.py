import os
import shutil
import numpy as np

# ==========================
# CONFIGURATION
# ==========================
CLUSTER_FILE = "paper_clusters.npy"
OUTPUT_BASE_DIR = "clustered_papers"

# ==========================
# HELPER FUNCTION
# ==========================

def clear_folder(folder_path):
    """
    Deletes all files inside a folder but keeps the folder itself.
    """
    for item in os.listdir(folder_path):
        item_path = os.path.join(folder_path, item)
        if os.path.isfile(item_path):
            os.remove(item_path)

# ==========================
# MAIN ORGANIZATION LOGIC
# ==========================

def main():
    try:
        data = np.load(CLUSTER_FILE, allow_pickle=True)
    except FileNotFoundError:
        print(f"[ERROR] Cluster file not found: {CLUSTER_FILE}")
        return

    if len(data) == 0:
        print("[INFO] No clustered data found.")
        return

    # Create base output directory
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

    # Track initialized clusters to avoid clearing multiple times
    initialized_clusters = set()

    for entry in data:
        filename = entry[0]
        original_dir = entry[1]
        cluster_id = entry[3]

        source_path = original_dir
        cluster_folder = os.path.join(OUTPUT_BASE_DIR, f"Cluster_{cluster_id}")
        destination_path = os.path.join(cluster_folder, filename)

        # Create cluster folder if not exists
        os.makedirs(cluster_folder, exist_ok=True)

        # Clear cluster folder ONLY once
        if cluster_id not in initialized_clusters:
            clear_folder(cluster_folder)
            initialized_clusters.add(cluster_id)

        # Copy file if it exists
        if os.path.exists(source_path):
            shutil.copy2(source_path, destination_path)
        else:
            print(f"[WARNING] File not found: {source_path}")

    print("[SUCCESS] Papers copied into clean cluster folders.")
    print(f"Output directory: {OUTPUT_BASE_DIR}")


# if __name__ == "__main__":
#     main()
