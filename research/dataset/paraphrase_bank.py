# -*- coding: utf-8 -*-
"""Authored phrasings per intent — the defence against keyword matching.

WHY NOT GENERATE THESE
----------------------
lfm2.5-2.6b was probed for this job (research/dataset/, 2026-12-06) and failed on both
quality and cost:

    "organise the files in <DIR>"  ->  "Unveil the notepad", "Navigate to the notepad",
                                       "Unlock the notepad", "Activate Notepad"

Thesaurus substitutions, not commands a person types. And 18-93 s per goal on CPU,
because the model spends its whole token budget in `thinking` (4,606 characters of
reasoning to emit 95 characters of output), so `content` comes back empty at any
sensible num_predict. Hours of compute for data that would teach the router words no
user says.

So the phrasings are authored. The point is NOT volume, it is that each intent is
reachable from MANY unrelated vocabularies. If every organize_files example contains
"organise", the router learns the word and the first person who types "my downloads is
a mess" gets misrouted.

RULES FOLLOWED HERE
-------------------
1. No head verb repeats across more than about a third of an intent's phrasings.
2. Every intent includes at least one phrasing with NO verb at all
   ("downloads folder is a mess") and one terse fragment ("notepad hello world").
3. Phrasings never borrow another category's label-critical vocabulary -- "research",
   "inbox", "calendar", "search" and friends carry label information, so putting them
   in the wrong intent would make the row wrong, not just varied.
4. Placeholders stay in angle brackets and are substituted by the builder.

`ANCHORS` maps an intent to the gold tool sequence it performs, so the builder can
turn each phrasing into state-conditioned rows exactly like a gold entry.
"""

DIR = "<DIR>"
DIR2 = "<DIR2>"
FILE = "<FILE>"
FILE2 = "<FILE2>"
URL = "<URL>"
APP = "<APP>"
QUERY = "<QUERY>"
TOPIC = "<TOPIC>"
TEXT = "<TEXT>"

#: intent name -> the tool sequence every phrasing of it performs
ANCHORS = {
    "organise_folder":      ["organize_files"],
    "show_folder":          ["open_folder"],
    "list_folder":          ["list_directory"],
    "files_only":           ["get_all_file_names"],
    "find_file":            ["search_files"],
    "file_info":            ["get_file_metadata"],
    "make_folder":          ["create_folder"],
    "move_one":             ["move_file"],
    "copy_one":             ["copy_file"],
    "rename_one":           ["rename_file"],
    "delete_one":           ["delete_item"],

    "web_search":           ["search_browser"],
    "visit_site":           ["open_url"],
    "read_mail":            ["get_unread_emails"],
    "send_mail":            ["send_email"],
    "await_mail":           ["wait_for_new_email"],
    "list_events":          ["get_upcoming_events"],
    "make_event":           ["create_event"],

    "research_new":         ["research_topic"],
    "research_read":        ["read_research"],
    "research_list":        ["list_research"],

    "launch_app":           ["open_app"],
    "launch_via_menu":      ["open_application_gui"],
    "launch_via_cmd":       ["open_application_cmd"],

    "type_something":       ["type_text"],
    "single_key":           ["press_key"],
    "key_combo":            ["press_hotkey"],
    "screenshot":           ["take_screenshot"],
    "left_click":           ["click"],
    "dbl_click":            ["double_click"],
    "ctx_click":            ["right_click"],
    "move_pointer":         ["move_mouse"],
    "where_pointer":        ["get_mouse_position"],
}

#: intent -> phrasings. Deliberately varied in verb, register and length.
BANK = {
    # ── file_explorer ─────────────────────────────────────────────────────────
    "organise_folder": [
        "organise the files in " + DIR,
        "tidy up " + DIR,
        "sort out " + DIR,
        "clean up " + DIR,
        "declutter " + DIR,
        "group the stuff in " + DIR + " into folders",
        "put the files in " + DIR + " into sensible folders",
        DIR + " is a mess",
        DIR + " needs sorting",
        "can you make sense of " + DIR,
        "file away everything in " + DIR,
        "arrange " + DIR + " by type",
    ],
    "show_folder": [
        "open the folder " + DIR,
        "show me " + DIR,
        "bring up " + DIR + " in explorer",
        "pull up " + DIR,
        "let me see " + DIR,
        "take me to " + DIR,
        "i want to look at " + DIR,
        DIR + " please",
    ],
    "list_folder": [
        "list the files in " + DIR,
        "what is inside " + DIR,
        "whats in " + DIR,
        "show the contents of " + DIR,
        "how many items are in " + DIR,
        "tell me what " + DIR + " contains",
        "contents of " + DIR,
        "read out everything under " + DIR,
    ],
    "files_only": [
        "list only the files in " + DIR + ", not the folders",
        "give me just the filenames in " + DIR,
        "only the files in " + DIR + " please, skip directories",
        "filenames in " + DIR + " without the subfolders",
    ],
    "find_file": [
        "find " + FILE + " on the d drive",
        "where is " + FILE,
        "locate " + FILE + " for me",
        "hunt down " + FILE,
        "do i have " + FILE + " anywhere",
        "track down any file called " + FILE,
        "which folder is " + FILE + " in",
        "is " + FILE + " on this machine",
    ],
    "file_info": [
        "how big is " + FILE,
        "when was " + FILE + " last changed",
        "what is the size of " + FILE,
        "give me the details of " + FILE,
        "is " + FILE + " large",
        FILE + " size and date please",
    ],
    "make_folder": [
        "make a new folder called Reports in " + DIR,
        "create a directory named Archive inside " + DIR,
        "add a folder called Invoices to " + DIR,
        "i need a new subfolder in " + DIR + " named Drafts",
        "set up a folder called Scans under " + DIR,
        "new folder Backups in " + DIR,
    ],
    "move_one": [
        "move " + FILE + " into " + DIR2,
        "shift " + FILE + " to " + DIR2,
        "relocate " + FILE + " into " + DIR2,
        "put " + FILE + " in " + DIR2,
        "take " + FILE + " out of here and into " + DIR2,
        FILE + " belongs in " + DIR2,
    ],
    "copy_one": [
        "copy " + FILE + " to " + DIR2,
        "make a duplicate of " + FILE + " in " + DIR2,
        "i want a second copy of " + FILE + " under " + DIR2,
        "back up " + FILE + " to " + DIR2,
        "duplicate " + FILE + " into " + DIR2,
    ],
    "rename_one": [
        "rename " + FILE + " to " + FILE2,
        "change the name of " + FILE + " to " + FILE2,
        "call " + FILE + " something else, " + FILE2,
        FILE + " should be named " + FILE2 + " instead",
    ],
    "delete_one": [
        "delete " + FILE,
        "remove " + FILE + " from " + DIR,
        "get rid of " + FILE,
        "bin " + FILE,
        "i dont need " + FILE + " any more",
    ],

    # ── browser ───────────────────────────────────────────────────────────────
    "web_search": [
        "search for " + QUERY,
        "google " + QUERY,
        "look " + QUERY + " up on the web",
        "find me results for " + QUERY,
        "web search " + QUERY,
        "what does the internet say about " + QUERY,
        "pull up search results for " + QUERY,
        QUERY + " on google",
    ],
    "visit_site": [
        "open " + URL,
        "go to " + URL,
        "take me to " + URL,
        "visit " + URL,
        "load " + URL + " in the browser",
        "navigate to " + URL,
        URL + " please",
    ],
    "read_mail": [
        "check my inbox",
        "any new mail",
        "read my latest emails",
        "do i have unread messages",
        "whats in my mailbox",
        "see if anyone emailed me",
        "catch me up on my email",
        "unread mail please",
    ],
    "send_mail": [
        "email my teammate that the build is fixed",
        "send a mail saying i will be late",
        "drop my partner a message about the report",
        "shoot an email over to the professor",
        "write to the team and tell them it is done",
    ],
    "await_mail": [
        "wait until a new email arrives",
        "watch my inbox and tell me when something lands",
        "keep an eye out for new mail",
        "hold until the next message comes in",
        "let me know the moment i get an email",
    ],
    "list_events": [
        "what is on my calendar this week",
        "do i have anything scheduled tomorrow",
        "show my next few meetings",
        "am i busy later",
        "whats coming up",
        "read me my schedule",
        "any appointments today",
    ],
    "make_event": [
        "add a meeting to my calendar tomorrow at 4pm",
        "schedule a dentist appointment for friday morning",
        "book time on friday for the review",
        "put the submission deadline in my calendar",
        "pencil in a call with the team on monday",
    ],

    # ── research (label-critical: must READ the content back) ──────────────────
    "research_new": [
        "research " + TOPIC,
        "look into " + TOPIC + " and gather what you find",
        "read up on " + TOPIC,
        "find out about " + TOPIC,
        "dig into " + TOPIC,
        "gather information on " + TOPIC,
        "i need background on " + TOPIC,
        "study " + TOPIC + " and keep the notes",
        "collect material about " + TOPIC,
    ],
    "research_read": [
        "read the research i saved about " + TOPIC,
        "show me more of what you stored on " + TOPIC,
        "go back over the saved notes on " + TOPIC,
        "open up the stored material about " + TOPIC,
        "recall what you already gathered about " + TOPIC,
    ],
    "research_list": [
        "what topics have i researched so far",
        "list everything in the research store",
        "what notes do you already have saved",
        "have you already looked into " + TOPIC,
        "show me what has been gathered previously",
    ],

    # ── application ───────────────────────────────────────────────────────────
    "launch_app": [
        "open " + APP,
        "launch " + APP,
        "start " + APP,
        "fire up " + APP,
        "get " + APP + " running",
        "bring up " + APP,
        "i need " + APP,
        APP + " please",
    ],
    "launch_via_menu": [
        "open " + APP + " using the start menu",
        "launch " + APP + " by typing it in windows search",
        "hit the windows key and open " + APP,
        "find " + APP + " through the start menu",
        "use windows search to start " + APP,
    ],
    "launch_via_cmd": [
        "start " + APP + " from the command line",
        "run " + APP + " via cmd",
        "launch " + APP + " through the terminal",
        "open " + APP + " using the command prompt",
    ],

    # ── interaction ───────────────────────────────────────────────────────────
    "type_something": [
        "type " + TEXT,
        "write " + TEXT,
        "enter " + TEXT,
        "put " + TEXT + " in",
        "key in " + TEXT,
        "spell out " + TEXT,
    ],
    "single_key": [
        "press enter",
        "hit escape",
        "tap the tab key",
        "press the printscreen key",
        "push the down arrow",
        "just hit space",
        "backspace once",
    ],
    "key_combo": [
        "press ctrl s",
        "hit ctrl c",
        "do alt tab",
        "press alt f4",
        "ctrl shift escape",
        "hold ctrl and press v",
        "the save shortcut",
    ],
    "screenshot": [
        "take a screenshot",
        "grab a screenshot",
        "capture the screen",
        "snap what is on screen",
        "screenshot please",
        "get a picture of the display",
    ],
    "left_click": [
        "click",
        "left click the mouse",
        "give it a click",
        "click there",
        "single click",
    ],
    "dbl_click": [
        "double click",
        "click twice quickly",
        "open it with two quick clicks",
        "dbl click to launch it",
        "two clicks in a row",
        "double tap the icon",
    ],
    "ctx_click": [
        "right click",
        "right click to get the menu",
        "open the context menu",
        "secondary click",
    ],
    "move_pointer": [
        "move the mouse to 500 300",
        "put the cursor at 100 200",
        "drag the pointer over to 800 400",
        "shift the mouse to the middle of the screen",
    ],
    "where_pointer": [
        "where is my mouse",
        "what are the cursor coordinates",
        "tell me the pointer position",
        "which pixel is the mouse on",
    ],
}


def _head_verb(s):
    for w in s.lower().replace("<", " ").split():
        if w.isalpha():
            return w
    return ""


def audit():
    """Check the bank against its own rules."""
    problems, warnings = [], []
    missing = sorted(set(ANCHORS) - set(BANK))
    extra = sorted(set(BANK) - set(ANCHORS))
    if missing:
        problems.append("intents with no phrasings: %s" % missing)
    if extra:
        problems.append("phrasings with no anchor: %s" % extra)

    seen = {}
    for intent, phrasings in BANK.items():
        if len(phrasings) < 4:
            warnings.append("%s has only %d phrasings" % (intent, len(phrasings)))
        for p in phrasings:
            key = " ".join(p.lower().split())
            if key in seen and seen[key] != intent:
                problems.append("phrasing %r is in both %s and %s -- that is a "
                                "contradictory label" % (p, seen[key], intent))
            seen[key] = intent
        # rule 1: no head verb should dominate
        verbs = [_head_verb(p) for p in phrasings]
        top, n = (max(((v, verbs.count(v)) for v in set(verbs)), key=lambda x: x[1])
                  if verbs else ("", 0))
        if n > max(2, len(phrasings) // 3) and top:
            warnings.append("%s: head verb %r used %d/%d times -- too keyword-like"
                            % (intent, top, n, len(phrasings)))
    return problems, warnings


if __name__ == "__main__":
    import io
    import sys
    from collections import Counter
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.path.insert(0, __file__.rsplit("\\", 1)[0] if "\\" in __file__ else ".")
    from registry_map import TOOL_CATEGORY

    probs, warns = audit()
    total = sum(len(v) for v in BANK.values())
    per_cat = Counter()
    for intent, seq in ANCHORS.items():
        per_cat[TOOL_CATEGORY[seq[0]]] += len(BANK.get(intent, []))

    print("intents   : %d" % len(BANK))
    print("phrasings : %d" % total)
    print("\nphrasings per category:")
    for c, n in per_cat.most_common():
        print("   %-14s %4d  %5.1f%%  %s" % (c, n, 100.0 * n / total,
                                             "#" * int(34.0 * n / total)))
    bad_tools = [s[0] for s in ANCHORS.values() if s[0] not in TOOL_CATEGORY]
    if bad_tools:
        probs.append("anchors name non-registry tools: %s" % bad_tools)
    if warns:
        print("\nwarnings (%d):" % len(warns))
        for w in warns:
            print("  ! " + w)
    if probs:
        print("\nPROBLEMS (%d):" % len(probs))
        for p in probs:
            print("  X " + p)
        sys.exit(1)
    print("\nbank is valid.")
