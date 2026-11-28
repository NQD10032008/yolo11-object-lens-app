from huggingface_hub import hf_hub_download
import shutil

model_path = hf_hub_download(
    repo_id="Armaggheddon/yolo11-document-layout",
    filename="yolo11n_doc_layout.pt"
)
shutil.copy(model_path, "./yolo11n_doc_layout.pt")
print("Tai xong model: ./yolo11n_doc_layout.pt")
