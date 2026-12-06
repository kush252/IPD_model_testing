# -*- coding: utf-8 -*-
"""Hand-written seed goals — coverage the 207 real runs could not provide.

The gold table (gold_sequences.py) is limited to goals the agent has actually been
given, so it inherits the runs' bias: interaction 42%, file_explorer 9%, research 6.5%,
and twelve tools with no coverage at all. These seeds fix that.

Three jobs:

1. COVER THE MISSING TOOLS. Zero gold coverage for: copy_file, rename_file,
   get_all_file_names, get_file_metadata, delete_item, move_mouse, double_click,
   right_click, get_mouse_position, open_application_gui, send_email,
   wait_for_new_email.

2. REBALANCE. Push file_explorer and research up toward the other categories so the
   router is not biased by class frequency.

3. ENCODE THE KNOWN FAILURE MODES AS LABELS. Every bug we fixed with prompt text is
   written here as a training example instead, so it is fixed in the weights:
     - "inbox"/"mail" means Gmail, never the filesystem  (the agent ran
       search_files(directory='Inbox'))
     - "organise a folder" is one organize_files call, not a create_folder+move_file loop
     - "search for X" is search_browser; research tools are only for content the agent
       must READ
     - a calendar/email question never routes to research or files

Same schema as GOLD so build_dataset.py consumes both uniformly. `status` is "seed".
Phrasing is deliberately varied — terse, polite, verbose, abbreviated, with typos —
because real input is.
"""

DIR = "<DIR>"
DIR2 = "<DIR2>"
URL = "<URL>"
FILE = "<FILE>"
FILE2 = "<FILE2>"

SEEDS = [

    # ══════════════════════ file_explorer (most under-covered) ══════════════════
    {"goal": "copy " + FILE + " from " + DIR + " to " + DIR2, "gold": ["copy_file"]},
    {"goal": "make a copy of " + FILE + " in " + DIR2, "gold": ["copy_file"]},
    {"goal": "duplicate " + FILE + " into the backup folder " + DIR2,
     "gold": ["copy_file"]},
    {"goal": "copy all the notes from " + DIR + " into " + DIR2,
     "gold": ["list_directory", "copy_file"], "repeats": True,
     "note": "Must see what is there before copying. `repeats`: one copy_file per "
             "file, so termination is not decidable from the rendered state."},

    {"goal": "rename " + FILE + " to " + FILE2 + " in " + DIR, "gold": ["rename_file"]},
    {"goal": "change the name of " + FILE + " to " + FILE2, "gold": ["rename_file"]},
    {"goal": "rename the folder " + DIR + " to archive", "gold": ["rename_file"]},

    {"goal": "list only the files in " + DIR + ", not the folders",
     "gold": ["get_all_file_names"],
     "note": "Contrast with list_directory, which returns folders too."},
    {"goal": "give me just the filenames in " + DIR, "gold": ["get_all_file_names"]},

    {"goal": "how big is " + FILE, "gold": ["get_file_metadata"]},
    {"goal": "when was " + FILE + " last modified", "gold": ["get_file_metadata"]},
    {"goal": "what is the size of " + FILE + " in " + DIR, "gold": ["get_file_metadata"]},
    {"goal": "check the file size of " + FILE, "gold": ["get_file_metadata"]},

    {"goal": "delete the empty folder " + DIR, "gold": ["delete_item"],
     "note": "Routing target even though execution is gated by ALLOW_FILE_DELETE."},
    {"goal": "remove " + FILE + " from " + DIR, "gold": ["delete_item"]},

    {"goal": "move " + FILE + " into " + DIR2, "gold": ["move_file"]},
    {"goal": "shift " + FILE + " to the " + DIR2 + " folder", "gold": ["move_file"]},
    {"goal": "move all the pdfs in " + DIR + " into " + DIR2,
     "gold": ["search_files", "move_file"], "repeats": True,
     "note": "One move_file per file -> no termination row."},

    {"goal": "make a new folder called Reports in " + DIR, "gold": ["create_folder"]},
    {"goal": "create a directory named Archive inside " + DIR, "gold": ["create_folder"]},
    {"goal": "add a folder called Invoices to " + DIR, "gold": ["create_folder"]},

    {"goal": "open the folder " + DIR, "gold": ["open_folder"]},
    {"goal": "show me " + DIR + " in file explorer", "gold": ["open_folder"]},
    {"goal": "open " + DIR + " in explorer", "gold": ["open_folder"]},

    {"goal": "what is inside " + DIR, "gold": ["list_directory"]},
    {"goal": "show the contents of " + DIR, "gold": ["list_directory"]},
    {"goal": "how many items are in " + DIR, "gold": ["list_directory"]},

    {"goal": "find any file called " + FILE + " on the d drive", "gold": ["search_files"]},
    {"goal": "where is " + FILE, "gold": ["search_files"]},
    {"goal": "look for a folder named projects anywhere in c drive",
     "gold": ["search_files"]},
    {"goal": "do i have any pdf files in " + DIR, "gold": ["search_files"]},

    # ── the organise failure mode: ONE call, not a create_folder+move_file loop ──
    {"goal": "tidy up " + DIR, "gold": ["organize_files"],
     "note": "FAILURE MODE. The agent once did list_directory -> read_research -> "
             "create_folder -> move_file -> move_mouse -> list_directory for this shape "
             "of goal, all steps verified, and the result was wrong. One call does it."},
    {"goal": "sort the files in " + DIR + " into folders", "gold": ["organize_files"]},
    {"goal": "clean up my downloads folder " + DIR, "gold": ["organize_files"]},
    {"goal": "group the documents in " + DIR + " by topic", "gold": ["organize_files"]},
    {"goal": "organise " + DIR + " for me please", "gold": ["organize_files"]},

    # ══════════════════════ research ════════════════════════════════════════════
    {"goal": "research large language models", "gold": ["research_topic"]},
    {"goal": "look up how diffusion models work", "gold": ["research_topic"]},
    {"goal": "find out about the raspberry pi 5", "gold": ["research_topic"]},
    {"goal": "read up on reinforcement learning", "gold": ["research_topic"]},
    {"goal": "gather information on electric vehicles", "gold": ["research_topic"]},
    {"goal": "i need background on quantum error correction", "gold": ["research_topic"]},

    {"goal": "research vector databases and summarise the main points",
     "gold": ["research_topic", "read_research"],
     "note": "'summarise' means the agent must read the stored text."},
    {"goal": "look up kubernetes and tell me what it is for",
     "gold": ["research_topic", "read_research"]},
    {"goal": "read the research i saved about agentic ai", "gold": ["read_research"]},
    {"goal": "show me more of the stored research on transformers",
     "gold": ["read_research"]},

    {"goal": "what topics have i researched so far", "gold": ["list_research"]},
    {"goal": "show me everything saved in the research store", "gold": ["list_research"]},
    {"goal": "have i already researched rust", "gold": ["list_research"],
     "note": "Check the store before fetching again."},

    {"goal": "research graph neural networks then write a summary in notepad",
     "gold": ["research_topic", "read_research", "open_app", "type_text"],
     "note": "read_research is required: without it the summary is invented."},

    # ── the search-vs-research boundary (a real misroute) ───────────────────────
    {"goal": "search for cheap flights to goa", "gold": ["search_browser"],
     "note": "FAILURE MODE. 'search for X' only opens a results page for the human. "
             "The agent once chose research_topic for a goal of this shape."},
    {"goal": "google the ipl schedule", "gold": ["search_browser"]},
    {"goal": "search youtube for python tutorials", "gold": ["search_browser"],
     "note": "A named site plus a QUERY is a search, not a bare site visit."},
    {"goal": "look up the time in tokyo on the web", "gold": ["search_browser"]},
    {"goal": "find me a video about the solar system on youtube",
     "gold": ["search_browser"],
     "note": "Title/query given -> search, per the owner's 'if a title is given' rule."},
    {"goal": "play lofi beats on youtube", "gold": ["search_browser"],
     "note": "Same: a thing to find, so search rather than just opening the site."},

    # ── installed-app convention: bare site vs bare app ────────────────────────
    {"goal": "open youtube", "gold": ["open_url"],
     "note": "No YouTube desktop app on this machine -> the site. Contrast with the "
             "chatgpt pair below, which is the whole point of having both."},
    {"goal": "just open youtube for me", "gold": ["open_url"]},
    {"goal": "open chatgpt", "gold": ["open_app"],
     "note": "ChatGPT HAS a desktop app here, so the same phrasing routes to a "
             "different CATEGORY than youtube. Machine-dependent by design."},
    {"goal": "open the chatgpt app", "gold": ["open_app"]},

    # ══════════════════════ browser: email & calendar ═══════════════════════════
    {"goal": "send an email to my teammate saying the build is fixed",
     "gold": ["send_email"]},
    {"goal": "email the report link to my project partner", "gold": ["send_email"]},
    {"goal": "reply to the last email in my inbox",
     "gold": ["get_unread_emails", "send_email"],
     "note": "Must read the mail before a reply can be written."},

    {"goal": "wait until a new email arrives", "gold": ["wait_for_new_email"]},
    {"goal": "watch my inbox and tell me when something new comes in",
     "gold": ["wait_for_new_email"]},
    {"goal": "keep checking for new mail", "gold": ["wait_for_new_email"]},

    {"goal": "add a meeting to my calendar tomorrow at 4pm", "gold": ["create_event"]},
    {"goal": "schedule a dentist appointment for friday morning",
     "gold": ["create_event"]},
    {"goal": "put a reminder in my calendar for the submission deadline",
     "gold": ["create_event"]},

    {"goal": "what is on my calendar this week", "gold": ["get_upcoming_events"]},
    {"goal": "do i have anything scheduled tomorrow", "gold": ["get_upcoming_events"]},
    {"goal": "show my next few meetings", "gold": ["get_upcoming_events"]},

    # ── the Inbox-as-a-folder failure mode ─────────────────────────────────────
    {"goal": "check my inbox", "gold": ["get_unread_emails"],
     "note": "FAILURE MODE. The agent ran search_files(directory='Inbox') on a goal of "
             "this shape, then listed C:\\ looking for a folder named Inbox. 'inbox' is "
             "always Gmail, never the filesystem."},
    {"goal": "any new mail", "gold": ["get_unread_emails"]},
    {"goal": "read my latest emails", "gold": ["get_unread_emails"]},
    {"goal": "do i have unread messages in gmail", "gold": ["get_unread_emails"]},
    {"goal": "show me whats in my mailbox", "gold": ["get_unread_emails"],
     "note": "'mailbox' must not route to file_explorer either."},

    # ══════════════════════ application ═════════════════════════════════════════
    {"goal": "open spotify using the start menu", "gold": ["open_application_gui"],
     "note": "'start menu' / 'windows key' names the GUI mechanism."},
    {"goal": "launch vs code by typing it in windows search",
     "gold": ["open_application_gui"]},
    {"goal": "open settings through the start menu", "gold": ["open_application_gui"]},

    {"goal": "start notepad from the command line", "gold": ["open_application_cmd"]},
    {"goal": "run calc via cmd", "gold": ["open_application_cmd"]},

    {"goal": "open spotify", "gold": ["open_app"]},
    {"goal": "launch vs code", "gold": ["open_app"]},
    {"goal": "start the calculator", "gold": ["open_app"]},
    {"goal": "open file explorer", "gold": ["open_app"]},

    # ══════════════════════ interaction ═════════════════════════════════════════
    {"goal": "move the mouse to 500 300", "gold": ["move_mouse"]},
    {"goal": "put the cursor at coordinates 100 200", "gold": ["move_mouse"]},

    {"goal": "double click at 400 250", "gold": ["double_click"]},
    {"goal": "double click to open the selected icon", "gold": ["double_click"]},

    {"goal": "right click to open the context menu", "gold": ["right_click"]},
    {"goal": "right click at 600 400", "gold": ["right_click"]},

    {"goal": "where is my mouse right now", "gold": ["get_mouse_position"]},
    {"goal": "tell me the cursor coordinates", "gold": ["get_mouse_position"]},

    # RULE (owner, 2026-12-06): press_key presses ONE key; press_hotkey presses
    # several AT THE SAME TIME. The agent currently confuses these in BOTH directions
    # (it used press_key for 'ctrl s' and press_hotkey for 'enter'), so it has not
    # learned the distinction at all. These pairs exist to teach it.
    {"goal": "press escape", "gold": ["press_key"]},
    {"goal": "hit tab", "gold": ["press_key"]},
    {"goal": "press enter", "gold": ["press_key"],
     "note": "Single key. The agent chose press_hotkey for this on a real run."},
    {"goal": "press the printscreen key", "gold": ["press_key"]},
    {"goal": "press the down arrow", "gold": ["press_key"]},
    {"goal": "press alt f4", "gold": ["press_hotkey"],
     "note": "Combination -> press_hotkey, unlike the single keys above."},
    {"goal": "copy with ctrl c", "gold": ["press_hotkey"]},
    {"goal": "switch windows with alt tab", "gold": ["press_hotkey"]},
    {"goal": "save with ctrl s", "gold": ["press_hotkey"],
     "note": "The mirror case: the agent chose press_key for 'ctrl s' on a real run."},
    {"goal": "press ctrl shift escape", "gold": ["press_hotkey"]},
    {"goal": "type my email address", "gold": ["type_text"]},
    {"goal": "write hello there", "gold": ["type_text"]},

    # ══════════════════════ cross-domain, multi-step ════════════════════════════
    {"goal": "check my calendar then write my schedule into notepad",
     "gold": ["get_upcoming_events", "open_app", "type_text"],
     "note": "Real data first, then the app. Never invent the schedule."},
    {"goal": "research rust then open word and type what you found",
     "gold": ["research_topic", "read_research", "open_app", "type_text"]},
    {"goal": "find the pdfs in " + DIR + " then open that folder",
     "gold": ["search_files", "open_folder"]},
    {"goal": "open " + URL + " then take a screenshot",
     "gold": ["open_url", "take_screenshot"]},
    {"goal": "take a screenshot then paste it into paint",
     "gold": ["take_screenshot", "open_app", "press_hotkey"]},
]

# Every seed carries status "seed" and no observed sequence (none was ever run).
for _s in SEEDS:
    _s.setdefault("status", "seed")
    _s.setdefault("observed", None)


if __name__ == "__main__":
    import io
    import json
    import os
    import sys
    from collections import Counter

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    # isolated mode (-I) drops the script's directory from sys.path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gold_sequences import GOLD, TOOL_CATEGORY, validate  # noqa: E402

    errs, warns = validate(SEEDS)
    if errs:
        print("ERRORS (%d):" % len(errs))
        for e in errs:
            print("  X " + e)
        sys.exit(1)

    combined = list(GOLD) + list(SEEDS)
    errs2, _ = validate(combined)
    dup = [e for e in errs2 if "duplicate goal" in e]
    if dup:
        print("DUPLICATE GOALS between gold and seeds (%d):" % len(dup))
        for d in dup:
            print("  X " + d)
        sys.exit(1)

    def balance(entries, label):
        cats = Counter(TOOL_CATEGORY[t] for e in entries for t in e["gold"])
        tools = Counter(t for e in entries for t in e["gold"])
        tot = sum(cats.values()) or 1
        print("\n%s — %d goals, %d steps" % (label, len(entries), tot))
        for k, v in cats.most_common():
            print("   %-14s %4d  %5.1f%%  %s"
                  % (k, v, 100.0 * v / tot, "#" * int(34.0 * v / tot)))
        return tools

    print("=" * 70)
    print("SEEDS VALID: %d seed goals, no errors, no clashes with gold." % len(SEEDS))
    print("=" * 70)
    balance(GOLD, "GOLD alone (inherits the runs' bias)")
    tools = balance(combined, "GOLD + SEEDS (what we will train on)")

    missing = [t for t in sorted(TOOL_CATEGORY) if tools[t] == 0]
    print("\ntools still with ZERO coverage: %s" % (missing or "none — all 33 covered"))
    thin = {t: n for t, n in sorted(tools.items(), key=lambda kv: kv[1]) if n <= 2}
    print("tools with <=2 steps: %s" % (json.dumps(thin) if thin else "none"))
