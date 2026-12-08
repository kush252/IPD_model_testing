"""
Tools Registry
This file maintains a hierarchical structure (tree) of all available tools.
It is designed to be fed to an SLM (Small Language Model) in stages to save context window space.
"""
from typing import Dict

TOOLS_REGISTRY = {
    "browser": {
        "description": "Tools to interact with the internet. Use this to open specific URLs, visit websites, or search for information using search engines.",
        "tools": {
            "open_url": "Opens an exact URL string (e.g., 'https://github.com') in the default web browser.",
            "search_browser": "Searches for a text query in a browser using engines like google, bing, or duckduckgo.",
            "get_unread_emails": "Fetches the latest unread emails from the user's Gmail inbox.",
            "send_email": "Sends an email using the user's Gmail account.",
            "wait_for_new_email": "Continuously polls the Gmail API until a new email arrives in the inbox.",
            "get_upcoming_events": "Fetches upcoming events from the user's Google Calendar.",
            "create_event": "Creates an event in the user's primary Google Calendar."
        }
    },
    "application": {
        "description": "Tools to launch and open local desktop applications installed on the laptop (e.g., WhatsApp, VS Code, Notepad).",
        "tools": {
            "open_app": "The primary tool to open any application. It finds the app by name and launches it.",
            "open_application_gui": "Simulates pressing the Windows key, typing the app name, and pressing Enter to open an app.",
            "open_application_cmd": "Fast-tracks opening system apps directly via command line (only for apps already in system PATH)."
        }
    },
    "interaction": {
        "description": "Tools to simulate physical human input (keyboard and mouse). Use this to click on screen coordinates, type text, or press key combinations.",
        "tools": {
            "type_text": "Types out a given string of text character by character.",
            "press_key": "Presses a single keyboard key (e.g., 'enter', 'tab', 'esc', 'space').",
            "press_hotkey": "Presses multiple keys simultaneously (e.g., 'ctrl', 'c' or 'alt', 'tab').",
            "move_mouse": "Moves the mouse cursor to absolute (x, y) screen pixel coordinates.",
            "click": "Clicks the mouse. Can specify (x,y) coordinates and button type (left, right, middle).",
            "double_click": "Double-clicks the left mouse button.",
            "right_click": "Right-clicks the mouse.",
            "get_mouse_position": "Gets current (x, y) coordinates of the mouse cursor. Useful for recording where to click.",
            "take_screenshot": "Takes a screenshot of the entire screen by pressing printscreen and clicking and dragging the mouse."
        }
    },
    "research": {
        "description": "Tools to look information up on the internet and READ THE CONTENT BACK into the agent. Unlike the browser tools, which only display a page on screen, these fetch the page text, save it to disk, and return a short digest plus a research_id so the saved text can be re-read later instead of being remembered.",
        "tools": {
            "research_topic": "Searches the web for a topic, reads the top pages, SAVES their full text to disk, and returns a short digest plus the research_id it was stored under.",
            "read_research": "Reads back text previously saved by research_topic, one window at a time, using its research_id. Does not touch the internet.",
            "list_research": "Lists research already saved on disk by this or an earlier run, so a topic can be re-read instead of fetched again."
        }
    },
    "file_explorer": {
        "description": "Tools to manage the local file system. Use this to search, move, copy, rename, and list files and directories.",
        "tools": {
            "search_files": "Searches for files or folders by name recursively within a directory.",
            "move_file": "Moves a file or directory from source to destination (acts as cut and move).",
            "copy_file": "Copies a file or directory from source to destination.",
            "rename_file": "Renames a file or directory.",
            "list_directory": "Lists all files and folders in a directory.",
            "get_all_file_names": "Returns a list of all files (excluding directories) in the specified folder.",
            "organize_files": "Organizes all loose files in a directory into categorized subfolders in ONE step, by reading their names and grouping them by topic. Much faster than creating folders and moving files one by one. Use this whenever the goal is to organise, sort or tidy files in a folder.",
            "open_folder": "Opens a folder in Windows File Explorer so the user can SEE it. Use when asked to open or show a folder, not when asked what is inside it.",
            "create_folder": "Creates a new folder inside the specified directory.",
            "get_file_metadata": "Gets metadata for a file, including size (bytes) and modification time.",
            "delete_item": "Deletes a file or an empty directory."
        }
    }
}

def get_top_level_categories() -> Dict[str, str]:
    """
    Returns only the top-level categories and their descriptions.
    Pass this to the SLM FIRST. It allows the model to choose the general domain 
    (browser vs app vs interaction) without being overwhelmed by every single tool.
    """
    return {
        category: data["description"] 
        for category, data in TOOLS_REGISTRY.items()
    }

def get_category_tools(category: str) -> Dict[str, str]:
    """
    Returns the detailed dictionary of specific tools inside a category.
    Pass this to the SLM SECOND, after it has chosen a category, so it can pick the exact tool.
    """
    if category in TOOLS_REGISTRY:
        return TOOLS_REGISTRY[category]["tools"]
    return {"error": f"Category '{category}' not found."}

def get_tool_schemas_by_names(names) -> list:
    """Return OpenAI-compatible schemas for exactly the named tools (lean 'core' set)."""
    names = set(names)
    return [s for s in get_slm_tool_schemas() if s["function"]["name"] in names]


def get_tool_schemas_for_categories(categories, always_include=("goal_complete",)) -> list:
    """
    Return OpenAI-compatible schemas for ONLY the tools in the given categories,
    plus any always-included tools (goal_complete by default).

    Used by the hierarchical (two-layer) tool selection: Laya picks the category,
    and we send the SLM just that category's tools instead of all 28 — which
    drastically shrinks the prompt and the per-step CPU prefill time.
    """
    wanted = set(always_include)
    for cat in categories:
        wanted |= set(TOOLS_REGISTRY.get(cat, {}).get("tools", {}).keys())
    return [s for s in get_slm_tool_schemas() if s["function"]["name"] in wanted]


def get_slm_tool_schemas() -> list:
    """
    Returns the complete OpenAI-compatible JSON schemas for all tools in the registry.
    This is used by SLMs like Hammer to understand exact function signatures.
    """
    return [
        # BROWSER TOOLS
        {"type": "function", "function": {"name": "open_url", "description": "Opens an exact URL string.", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
        {"type": "function", "function": {"name": "search_browser", "description": "Searches for a text query in a browser.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
        {"type": "function", "function": {"name": "get_unread_emails", "description": "Fetches the latest unread emails from Gmail.", "parameters": {"type": "object", "properties": {"max_results": {"type": "integer"}}, "required": []}}},
        {"type": "function", "function": {"name": "send_email", "description": "Sends an email via Gmail.", "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["to", "subject", "body"]}}},
        {"type": "function", "function": {"name": "wait_for_new_email", "description": "Polls Gmail until a new email arrives.", "parameters": {"type": "object", "properties": {"poll_interval_seconds": {"type": "integer"}}, "required": []}}},
        {"type": "function", "function": {"name": "get_upcoming_events", "description": "Fetches upcoming Google Calendar events.", "parameters": {"type": "object", "properties": {"max_results": {"type": "integer"}}, "required": []}}},
        {"type": "function", "function": {"name": "create_event", "description": "Creates an event in Google Calendar.", "parameters": {"type": "object", "properties": {"summary": {"type": "string"}, "description": {"type": "string"}, "start_time_iso": {"type": "string"}, "end_time_iso": {"type": "string"}}, "required": ["summary", "description", "start_time_iso", "end_time_iso"]}}},
        
        # APPLICATION TOOLS
        {"type": "function", "function": {"name": "open_app", "description": "The primary tool to open any application.", "parameters": {"type": "object", "properties": {"app_name": {"type": "string"}}, "required": ["app_name"]}}},
        {"type": "function", "function": {"name": "open_application_gui", "description": "Simulates pressing Windows key and typing to open an app.", "parameters": {"type": "object", "properties": {"app_name": {"type": "string"}}, "required": ["app_name"]}}},
        {"type": "function", "function": {"name": "open_application_cmd", "description": "Fast-tracks opening system apps directly via command line.", "parameters": {"type": "object", "properties": {"app_name": {"type": "string"}}, "required": ["app_name"]}}},
        
        # INTERACTION TOOLS
        {"type": "function", "function": {"name": "type_text", "description": "Types out a given string of text character by character.", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
        {"type": "function", "function": {"name": "press_key", "description": "Presses a single keyboard key (e.g., 'enter', 'esc').", "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}}},
        {"type": "function", "function": {"name": "press_hotkey", "description": "Presses multiple keys simultaneously.", "parameters": {"type": "object", "properties": {"hotkey": {"type": "string"}}, "required": ["hotkey"]}}},
        {"type": "function", "function": {"name": "move_mouse", "description": "Moves the mouse cursor to absolute (x, y) coordinates.", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}}, "required": ["x", "y"]}}},
        {"type": "function", "function": {"name": "click", "description": "Clicks the mouse.", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "double_click", "description": "Double-clicks the left mouse button.", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "right_click", "description": "Right-clicks the mouse.", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "get_mouse_position", "description": "Gets current (x, y) coordinates of the mouse cursor.", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "take_screenshot", "description": "Takes a screenshot of the screen.", "parameters": {"type": "object", "properties": {}}}},
        
        # SYSTEM TOOLS
        {"type": "function", "function": {"name": "goal_complete", "description": "Call this when all steps to satisfy the original goal have been completed.", "parameters": {"type": "object", "properties": {}}}},
        
        # RESEARCH TOOLS (web content -> disk, so it need not be remembered)
        {"type": "function", "function": {"name": "research_topic", "description": "Search the web for a topic, read the top pages and SAVE their text to disk. Returns a short digest plus a research_id; the full text stays on disk and is re-read with read_research, so it does not have to be remembered. Use this whenever the goal says to research, look up, find out about, or gather information on something.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "The topic to research."}, "max_sources": {"type": "integer", "description": "How many pages to read (1-5, default 3)."}}, "required": ["query"]}}},
        {"type": "function", "function": {"name": "read_research", "description": "Read back text that research_topic saved earlier, using its research_id. Returns one window of the stored text and states how to request the next part. Does not use the internet.", "parameters": {"type": "object", "properties": {"research_id": {"type": "string", "description": "The id returned by research_topic, e.g. 'res_001'."}, "start": {"type": "integer", "description": "Character offset to read from (default 0)."}, "max_chars": {"type": "integer", "description": "Window size in characters (default 1500)."}}, "required": ["research_id"]}}},
        {"type": "function", "function": {"name": "list_research", "description": "List research already saved on disk, optionally filtered by topic. Use it to check whether something was already researched before fetching it again.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Optional topic filter."}}, "required": []}}},

        # FILE EXPLORER TOOLS
        {"type": "function", "function": {"name": "search_files", "description": "Searches for files or folders by name recursively within a directory.", "parameters": {"type": "object", "properties": {"directory": {"type": "string"}, "name": {"type": "string"}}, "required": ["directory", "name"]}}},
        {"type": "function", "function": {"name": "move_file", "description": "Moves a file or directory from source to destination.", "parameters": {"type": "object", "properties": {"source": {"type": "string"}, "destination": {"type": "string"}}, "required": ["source", "destination"]}}},
        {"type": "function", "function": {"name": "copy_file", "description": "Copies a file or directory from source to destination.", "parameters": {"type": "object", "properties": {"source": {"type": "string"}, "destination": {"type": "string"}}, "required": ["source", "destination"]}}},
        {"type": "function", "function": {"name": "rename_file", "description": "Renames a file or directory.", "parameters": {"type": "object", "properties": {"old_path": {"type": "string"}, "new_path": {"type": "string"}}, "required": ["old_path", "new_path"]}}},
        {"type": "function", "function": {"name": "list_directory", "description": "Lists all files and folders in a directory.", "parameters": {"type": "object", "properties": {"directory": {"type": "string"}}, "required": ["directory"]}}},
        {"type": "function", "function": {"name": "get_all_file_names", "description": "Returns a list of all files (excluding directories) in the specified folder.", "parameters": {"type": "object", "properties": {"directory": {"type": "string"}}, "required": ["directory"]}}},
        {"type": "function", "function": {"name": "create_folder", "description": "Creates a new folder inside the specified directory.", "parameters": {"type": "object", "properties": {"directory": {"type": "string"}, "folder_name": {"type": "string"}}, "required": ["directory", "folder_name"]}}},
        {"type": "function", "function": {"name": "organize_files", "description": "Organizes all loose files in a directory into categorized subfolders in ONE step — groups by topic from filenames, creates the folders, and moves the files. Use instead of create_folder+move_file loops whenever the goal is to organise, sort or tidy a folder.", "parameters": {"type": "object", "properties": {"directory": {"type": "string", "description": "The folder whose files should be organised."}}, "required": ["directory"]}}},
        {"type": "function", "function": {"name": "open_folder", "description": "Opens a folder in Windows File Explorer so the user can SEE it. Use when asked to open or show a folder on screen, NOT when asked what is inside it (that is list_directory).", "parameters": {"type": "object", "properties": {"directory": {"type": "string", "description": "The folder to open in File Explorer."}}, "required": ["directory"]}}},
        {"type": "function", "function": {"name": "get_file_metadata", "description": "Gets metadata for a file, including size (bytes) and modification time.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
        {"type": "function", "function": {"name": "delete_item", "description": "Deletes a file or an empty directory.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
    ]


# ── Reverse index: tool -> category ──────────────────────────────────────────
# Built once at import. Used by the router cross-check to turn the planner's tool
# choice into the category the router can be compared against.
_TOOL_CATEGORY = {
    tool: category
    for category, data in TOOLS_REGISTRY.items()
    for tool in data["tools"]
}


def get_tool_category(tool_name: str):
    """Category owning `tool_name`, or None if it is not a registry tool.

    Returns None for `goal_complete`, which is the planner's terminal sentinel
    rather than a tool, and for anything a model invented.
    """
    return _TOOL_CATEGORY.get(tool_name)
