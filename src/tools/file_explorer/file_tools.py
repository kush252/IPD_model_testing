import os
import re
import json
import shutil
import subprocess
from typing import List


def open_folder(directory: str) -> str:
    """Opens a folder in Windows File Explorer so the user can see it.

    Ported from system A: without it the agent has no way to SHOW a folder to the
    person, only to read or change it.
    """
    try:
        clean_dir = directory.strip().strip('"\'')
        if not os.path.exists(clean_dir):
            return f"ERROR: directory '{clean_dir}' does not exist."
        if not os.path.isdir(clean_dir):
            return f"ERROR: '{clean_dir}' is not a directory."
        if hasattr(os, "startfile"):
            os.startfile(clean_dir)
        else:
            subprocess.Popen(f'explorer.exe "{clean_dir}"', shell=True)
        return f"OK: opened '{clean_dir}' in File Explorer."
    except Exception as e:
        return f"ERROR opening folder '{directory}': {e}"


def _sanitize_folder_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]', '_', name).strip().strip('.')
    return cleaned or "Uncategorized"


def _group_files_by_name(files: List[str]) -> dict:
    """Groups filenames into logical topic categories via keyword scoring."""
    TOPIC_KEYWORDS = {
        "AI_and_Code": [
            "llm", "large language model", "code", "coding", "vulnerability",
            "repair", "patch", "software", "generation", "prompt", "neural",
            "transformer", "token", "gpt", "bert", "language model"
        ],
        "Medical": [
            "medical", "health", "clinical", "imaging", "doctor", "disease",
            "patient", "biomedical", "multimodal medical", "radiology"
        ],
        "Finance": [
            "finance", "financial", "bank", "tokenbank", "market", "trading",
            "investment", "money", "economy", "crypto", "decision making", "barcodes"
        ],
        "Computer_Vision": [
            "vision", "image", "detection", "segmentation", "video", "visual", "multimodal"
        ],
        "Security_and_Privacy": [
            "security", "privacy", "attack", "defense", "cipher", "vulnerability"
        ],
    }

    category_map: dict = {}
    assigned: set = set()

    for f in files:
        name_lower = f.lower()
        matched_cat = None
        max_score = 0
        for cat, keywords in TOPIC_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in name_lower)
            if score > max_score:
                max_score = score
                matched_cat = cat
        if matched_cat and max_score > 0:
            category_map.setdefault(matched_cat, []).append(f)
            assigned.add(f)

    # Fallback by file extension for anything not matched
    for f in files:
        if f not in assigned:
            ext = os.path.splitext(f)[1].replace(".", "").upper()
            cat = f"{ext}_Files" if ext else "Other_Files"
            category_map.setdefault(cat, []).append(f)

    return category_map


def organize_files(directory: str) -> str:
    """Organizes all loose files in a directory into categorized subfolders by
    reading their names and grouping them by topic. Returns a summary string."""
    try:
        clean_dir = directory.strip().strip('"\'')
        if not os.path.isdir(clean_dir):
            return f"ERROR: '{clean_dir}' is not a valid directory."

        files = [
            f for f in os.listdir(clean_dir)
            if os.path.isfile(os.path.join(clean_dir, f))
            and not f.startswith(".")
            and f not in ("desktop.ini", "Thumbs.db")
        ]
        if not files:
            return f"OK: no loose files to organise in '{clean_dir}'."

        category_map = _group_files_by_name(files)
        moved = 0
        for cat, cat_files in category_map.items():
            folder_path = os.path.join(clean_dir, cat)
            os.makedirs(folder_path, exist_ok=True)
            for filename in cat_files:
                src = os.path.join(clean_dir, filename)
                dst = os.path.join(folder_path, filename)
                if os.path.exists(src):
                    shutil.move(src, dst)
                    moved += 1

        summary_lines = [f"OK: organised {moved} file(s) into {len(category_map)} folder(s):"]
        for cat, cat_files in category_map.items():
            summary_lines.append(f"  [{cat}] {len(cat_files)} file(s)")
        return "\n".join(summary_lines)
    except Exception as e:
        return f"ERROR organizing files in '{directory}': {e}"

def search_files(directory: str, name: str, max_results: int = 100) -> List[str]:
    """
    Searches for files or folders by name recursively within a directory.
    Stops after `max_results` matches so a broad search (e.g. a whole drive) returns
    quickly and the result stays small enough to hand back to the model.
    """
    try:
        results = []
        needle = name.lower()
        for root, dirs, files in os.walk(directory):
            for d in dirs:
                if needle in d.lower():
                    results.append(os.path.join(root, d))
            for file in files:
                if needle in file.lower():
                    results.append(os.path.join(root, file))
            if len(results) >= max_results:
                return results[:max_results]
        return results
    except Exception as e:
        print(f"Error searching for '{name}' in '{directory}': {e}")
        return []

def move_file(source: str, destination: str) -> bool:
    """Moves a file or directory from source to destination (acts as cut and move)."""
    try:
        shutil.move(source, destination)
        return True
    except Exception as e:
        print(f"Error moving '{source}' to '{destination}': {e}")
        return False

def copy_file(source: str, destination: str) -> bool:
    """Copies a file or directory from source to destination."""
    try:
        if os.path.isdir(source):
            shutil.copytree(source, destination)
        else:
            shutil.copy2(source, destination)
        return True
    except Exception as e:
        print(f"Error copying '{source}' to '{destination}': {e}")
        return False

def rename_file(old_path: str, new_path: str) -> bool:
    """Renames a file or directory."""
    try:
        os.rename(old_path, new_path)
        return True
    except Exception as e:
        print(f"Error renaming '{old_path}' to '{new_path}': {e}")
        return False

def list_directory(directory: str) -> List[str]:
    """Lists all files and folders in a directory."""
    try:
        return os.listdir(directory)
    except Exception as e:
        print(f"Error listing directory '{directory}': {e}")
        return []

def get_all_file_names(directory: str) -> List[str]:
    """Returns a list of all files (excluding directories) in the specified folder."""
    try:
        return [f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))]
    except Exception as e:
        print(f"Error getting files in '{directory}': {e}")
        return []

def create_folder(directory: str, folder_name: str) -> bool:
    """Creates a new folder inside the specified directory."""
    try:
        path = os.path.join(directory, folder_name)
        os.makedirs(path, exist_ok=True)
        return True
    except Exception as e:
        print(f"Error creating folder '{folder_name}' in '{directory}': {e}")
        return False

def get_file_metadata(path: str) -> dict:
    """Gets metadata for a file, including size (bytes) and modification time."""
    try:
        if os.path.exists(path):
            stat = os.stat(path)
            return {
                "size_bytes": stat.st_size,
                "last_modified": stat.st_mtime,
                "is_dir": os.path.isdir(path)
            }
        return {}
    except Exception as e:
        print(f"Error getting metadata for '{path}': {e}")
        return {}

def delete_item(path: str) -> bool:
    """Deletes a file or an empty directory."""
    try:
        if os.path.isdir(path):
            os.rmdir(path)
        else:
            os.remove(path)
        return True
    except Exception as e:
        print(f"Error deleting '{path}': {e}")
        return False
