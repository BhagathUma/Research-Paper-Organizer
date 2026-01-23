import os
import fitz
import numpy as np
import sentence_transformers 
from sentence_transformers import SentenceTransformer

import Folder_Organizer
import Cluster_Maker

DIR = "D:\VIT\sem 6\WRM\DA"
OUTPUT_EMBEDDING_FILE = "paper_embeddings.npy"

valid_extensions = [".pdf", ".docx"]
MODEL_NAME = "all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)


def extract_abstract_block(pdf_path):
    """
    Extracts the abstract block from the first page using get_text('blocks').
    Returns cleaned abstract text or None.
    """
    try:
        doc = fitz.open(pdf_path)
        

        first_page = doc.load_page(0)
        blocks = first_page.get_text("blocks")

        for block in blocks:
            text = block[4].strip()
            if 'abstract' in text.lower():
                cleaned = text.lower().replace("abstract", "", 1).strip()
                return cleaned

        return None

    except Exception as e:
        print(f"[WARNING] Failed to extract abstract from {os.path.basename(pdf_path)}: {e}")
        return None

def directory_validation(dir):
    if(not os.path.exists(dir)):
        print(f"Directory {dir} is invalid.")
        return False
    
    if(not os.path.isdir(dir)):
        print(f"Path {dir} is not a directory.")
        return False
    return True



def keyword_checker(dir):
    doc= fitz.open(dir)
    if len(doc) == 0:
        return False
    page=doc[0]
    

    text=page.get_text('blocks')
    for block in text:
        abstract= block[4].lower()
        if('abstract' in abstract):
            return True
    return False

def documents_endoder(dir):
    documents=[]
    for file in os.listdir(dir):
        file_path= os.path.join(dir,file)
        if(os.path.isfile(file_path)):
            _,ext=os.path.splitext(file)
            if(ext in valid_extensions and keyword_checker(file_path)):
                documents.append(file_path)
    return documents


def main():
    if(directory_validation(DIR)):
        print("Directory is valid.")

    valid_research_papers= documents_endoder(DIR)
    embeddings_data = []
    if valid_research_papers:
        i=1
        for paper in valid_research_papers:
            doc= fitz.open(paper)
            page=doc[0]
            

            text=page.get_text('blocks')
            for block in text:
                abstract= block[4].lower()
                if("abstract" in abstract):
                    # print(block[4],'\n\n')
                    abstract=abstract.strip()
                    cleaned = abstract.lower().replace("abstract", "", 1).strip()
                    embedding = model.encode(cleaned)

                    embeddings_data.append([
                        os.path.basename(paper),
                        paper,
                        embedding
                    ])
                    # print(f"Paper {i}", cleaned)
                    # i += 1
        embeddings_array = np.array(embeddings_data, dtype=object)
        np.save(OUTPUT_EMBEDDING_FILE, embeddings_array)
        
        print(embeddings_data)
        print(f"\n[SUCCESS] Saved embeddings to {OUTPUT_EMBEDDING_FILE}")
    else:
        print("No valid research papers found.")

if __name__ == "__main__":
    main()
    Cluster_Maker.main()
    Folder_Organizer.main()





