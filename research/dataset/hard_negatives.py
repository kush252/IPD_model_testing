# -*- coding: utf-8 -*-
"""Minimal pairs: near-identical wording, DIFFERENT correct tool.

WHY THIS FILE IS THE IMPORTANT HALF
-----------------------------------
paraphrase_bank.py teaches "many different words -> one label". On its own that is
not enough, and can even make things worse: a router can satisfy every paraphrase row
by memorising a bigger keyword list. Nothing in that data ever punishes it for
keying on a single word.

These pairs do. Each pair shares most of its surface form -- often the exact head verb
-- and resolves to a different tool. The only way to get both right is to use the part
of the sentence that carries the meaning:

    "search for cheap flights to goa"        -> search_browser   (the web)
    "search for budget.xlsx on the d drive"  -> search_files     (this disk)

Same verb. Different category entirely. A keyword model gets exactly one of them.

Every `axis` below is a confusion that either (a) the agent actually made in the 207
logged runs, or (b) follows from a convention the owner set on 2026-12-06 and which
no amount of generic paraphrasing would teach.
"""

DIR = "<DIR>"
DIR2 = "<DIR2>"
FILE = "<FILE>"

#: (axis, why) -> list of (goal_a, tool_a, goal_b, tool_b)
PAIRS = [
    # ── OBSERVED FAILURE: search drifted into the research tools ───────────────
    ("search_vs_research",
     "The agent called research_topic for plain web searches. 'search' means one "
     "browser query; 'research' means fetch-and-store a body of material.",
     [("search for cheap flights to goa", "search_browser",
       "research cheap flights to goa", "research_topic"),
      ("look up the weather in pune", "search_browser",
       "look into monsoon patterns in pune and save what you find", "research_topic"),
      ("google quantum computing", "search_browser",
       "gather information on quantum computing", "research_topic"),
      ("search the web for rtx 4090 prices", "search_browser",
       "research rtx 4090 prices", "research_topic"),
      ("find out the capital of peru", "search_browser",
       "find out everything about peru and store it", "research_topic")]),

    # ── OBSERVED FAILURE: 'search' sent to the web when a file was meant ───────
    ("web_vs_disk",
     "Identical head verb, opposite namespace. The object of the sentence -- a "
     "filename and a drive, versus a topic -- is the only signal.",
     [("search for cheap flights to goa", "search_browser",
       "search for " + FILE + " on the d drive", "search_files"),
      ("find ipad reviews on the web", "search_browser",
       "find ipad_notes.txt on the d drive", "search_files"),
      ("look up python tutorials online", "search_browser",
       "look up python_notes.txt on this machine", "search_files")]),

    # ── OBSERVED FAILURE: search_files(directory='Inbox'), listed C:\ ──────────
    ("mailbox_vs_filesystem",
     "The real bug on 2026-12-05: 'inbox' was treated as a folder name and the "
     "agent walked the filesystem. 'inbox', 'mail', 'email' are always Gmail.",
     [("check my inbox", "get_unread_emails",
       "check whats inside " + DIR, "list_directory"),
      ("read the latest from my inbox", "get_unread_emails",
       "read the file names in " + DIR, "get_all_file_names"),
      ("anything new in my mail", "get_unread_emails",
       "anything new in " + DIR, "list_directory"),
      ("open my inbox", "get_unread_emails",
       "open the folder " + DIR, "open_folder")]),

    # ── 'what is in X' splits three ways on the object alone ───────────────────
    ("whats_in_what",
     "Same frame, three namespaces: disk, calendar, research store. Nothing but "
     "the noun disambiguates.",
     [("what is in " + DIR, "list_directory",
       "what is on my calendar", "get_upcoming_events"),
      ("what have i got in " + DIR, "list_directory",
       "what have i got coming up", "get_upcoming_events"),
      ("whats stored in " + DIR, "list_directory",
       "whats stored in the research folder", "list_research"),
      ("show me the contents of " + DIR, "list_directory",
       "show me my schedule", "get_upcoming_events")]),

    # ── OWNER CONVENTION (2026-12-06): no youtube app installed ───────────────
    ("url_vs_app",
     "'open X' is ambiguous and resolves on whether X is installed locally. "
     "youtube/gmail/github are websites on this machine; chatgpt/notepad/word are "
     "apps. The router cannot infer this -- it has to be taught the specific nouns.",
     [("open youtube", "open_url",
       "open chatgpt", "open_app"),
      ("open gmail", "open_url",
       "open notepad", "open_app"),
      ("open github", "open_url",
       "open word", "open_app"),
      ("launch youtube", "open_url",
       "launch calculator", "open_app"),
      ("bring up twitter", "open_url",
       "bring up file explorer", "open_app")]),

    # ── OWNER CONVENTION: a given title means search, not a bare visit ────────
    ("site_vs_site_search",
     "'open youtube' goes to the site; naming a title means query it.",
     [("open youtube", "open_url",
       "play lofi beats on youtube", "search_browser"),
      ("go to amazon", "open_url",
       "look for wireless earbuds on amazon", "search_browser")]),

    # ── OBSERVED FAILURE: confused in BOTH directions ─────────────────────────
    ("one_key_vs_combo",
     "press_key presses ONE key. press_hotkey presses several AT THE SAME TIME. "
     "The agent got this wrong both ways in the logged runs. The cue is purely how "
     "many key names appear.",
     [("press enter", "press_key",
       "press ctrl s", "press_hotkey"),
      ("hit escape", "press_key",
       "hit ctrl shift escape", "press_hotkey"),
      ("press the tab key", "press_key",
       "press alt and tab together", "press_hotkey"),
      ("tap delete", "press_key",
       "tap ctrl alt delete", "press_hotkey"),
      ("push f5", "press_key",
       "push ctrl f5", "press_hotkey")]),

    # ── printscreen is a key; a screenshot is a tool ──────────────────────────
    ("key_vs_capture",
     "'printscreen' names a physical key but the intent is a capture. The dedicated "
     "tool is correct; pressing the key alone accomplishes nothing retrievable.",
     [("take a screenshot", "take_screenshot",
       "press the printscreen key", "press_key"),
      ("capture the screen", "take_screenshot",
       "press windows shift s", "press_hotkey")]),

    # ── OBSERVED FAILURE on test #21 ──────────────────────────────────────────
    ("show_vs_read",
     "'open the folder' puts a window on screen for the human. 'list the folder' "
     "returns names to the agent. Different tools, near-identical phrasing.",
     [("open " + DIR, "open_folder",
       "list " + DIR, "list_directory"),
      ("show me " + DIR, "open_folder",
       "tell me whats in " + DIR, "list_directory"),
      ("pull up " + DIR + " in explorer", "open_folder",
       "read out the files in " + DIR, "get_all_file_names")]),

    # ── everything vs files only ──────────────────────────────────────────────
    ("all_vs_files_only",
     "One word -- 'only', 'just' -- flips the tool.",
     [("list everything in " + DIR, "list_directory",
       "list only the files in " + DIR, "get_all_file_names"),
      ("whats in " + DIR, "list_directory",
       "just the filenames in " + DIR + " please", "get_all_file_names")]),

    # ── OBSERVED FAILURE: create_folder + move_file loops ─────────────────────
    ("bulk_vs_single",
     "A whole-folder tidy is one organize_files call. A named destination for named "
     "files is create_folder/move_file. The agent looped on the former.",
     [("organise the files in " + DIR, "organize_files",
       "make a folder called Reports in " + DIR, "create_folder"),
      ("tidy up " + DIR, "organize_files",
       "move " + FILE + " into " + DIR2, "move_file"),
      ("sort out " + DIR, "organize_files",
       "sort " + FILE + " into " + DIR2, "move_file")]),

    # ── move vs copy vs rename: same shape, three tools ───────────────────────
    ("move_copy_rename",
     "All three are '<verb> FILE to X'. Only the verb carries it, so each verb must "
     "appear with the others' sentence shapes.",
     [("move " + FILE + " to " + DIR2, "move_file",
       "copy " + FILE + " to " + DIR2, "copy_file"),
      ("put " + FILE + " in " + DIR2, "move_file",
       "duplicate " + FILE + " in " + DIR2, "copy_file"),
      ("relocate " + FILE + " to " + DIR2, "move_file",
       "rename " + FILE + " to report_final.pdf", "rename_file"),
      ("move " + FILE + " out of " + DIR, "move_file",
       "remove " + FILE + " from " + DIR, "delete_item")]),

    # ── new research vs re-reading stored research ─────────────────────────────
    ("research_new_vs_stored",
     "Past-tense and possessive markers -- 'saved', 'you gathered', 'already' -- "
     "mean read from disk, not fetch again.",
     [("research electric vehicles", "research_topic",
       "read the research you saved on electric vehicles", "read_research"),
      ("look into solar panels", "research_topic",
       "go back over the notes on solar panels", "read_research"),
      ("show me everything about rust", "research_topic",
       "show me everything you have researched", "list_research")]),

    # ── how to launch ─────────────────────────────────────────────────────────
    ("launch_method",
     "Naming the mechanism -- start menu, command line -- overrides the default "
     "launcher.",
     [("open notepad", "open_app",
       "open notepad using the start menu", "open_application_gui"),
      ("start calculator", "open_app",
       "start calculator from the command line", "open_application_cmd"),
      ("launch word", "open_app",
       "launch word by typing it into windows search", "open_application_gui")]),

    # ── read vs write on both connectors ──────────────────────────────────────
    ("read_vs_write",
     "Read-only and side-effecting tools on the same connector. Getting this wrong "
     "sends mail or writes to a calendar unasked, so it is the costliest confusion "
     "in the set.",
     [("check my inbox", "get_unread_emails",
       "email the team that the build is fixed", "send_email"),
      ("what meetings do i have tomorrow", "get_upcoming_events",
       "add a meeting tomorrow at 4pm", "create_event"),
      ("any new mail", "get_unread_emails",
       "wait until a new email arrives", "wait_for_new_email"),
      ("show my schedule", "get_upcoming_events",
       "book friday morning for the review", "create_event")]),

    # ── typing vs clicking ────────────────────────────────────────────────────
    ("type_vs_click",
     "Both are 'do this at the cursor'; one needs text, one needs a button.",
     [("type hello world", "type_text",
       "click", "click"),
      ("enter my name in the box", "type_text",
       "right click to get the menu", "right_click"),
      ("write the heading", "type_text",
       "double click to open it", "double_click")]),

    # ── mouse state vs mouse action ───────────────────────────────────────────
    ("pointer_read_vs_move",
     "A question about the pointer reads it; an instruction moves it.",
     [("get the mouse position", "get_mouse_position",
       "set the mouse position to 500 300", "move_mouse"),
      ("tell me the cursor coordinates", "get_mouse_position",
       "change the cursor coordinates to 100 200", "move_mouse")]),

    # ── metadata vs contents ──────────────────────────────────────────────────
    ("about_vs_inside",
     "'how big is X' asks about the file; 'whats in X' asks about a folder.",
     [("how big is " + FILE, "get_file_metadata",
       "whats inside " + DIR, "list_directory"),
      ("when was " + FILE + " last changed", "get_file_metadata",
       "where is " + FILE, "search_files")]),
]


#: axes where SHARED WORDING is the whole point -- overlap is enforced below.
#: the rest are "contrast" axes: adjacent namespaces or a read/write distinction,
#: where the two sentences legitimately look different and the job of the pair is
#: to keep two easily-collapsed tools apart, not to be surface-confusable.
TIGHT = {
    "search_vs_research", "web_vs_disk", "mailbox_vs_filesystem", "whats_in_what",
    "url_vs_app", "site_vs_site_search", "one_key_vs_combo", "show_vs_read",
    "all_vs_files_only", "move_copy_rename", "research_new_vs_stored",
    "launch_method", "pointer_read_vs_move",
}


#: function words -- sharing only these makes two sentences look related when
#: nothing about their meaning is.
STOP = {
    "a", "an", "the", "my", "me", "i", "is", "are", "was", "in", "on", "to", "of",
    "for", "and", "it", "its", "this", "that", "please", "whats", "what", "have",
    "has", "got", "do", "does", "any", "all", "out", "up", "from", "with", "at",
    "so", "if", "be", "you", "your", "them", "their", "there", "here", "just",
}


def _head_verb(s):
    for w in s.lower().split():
        w = w.strip(".,?!'\"")
        if w.isalpha() and w not in ("please", "can", "could", "would", "you",
                                     "the", "my", "i", "just", "hey", "ok"):
            return w
    return ""


def _anchored(ga, gb):
    """A real minimal pair shares its VERB (same action word, different target) or
    its OBJECT (same target, different action). Sharing only function words is not
    an anchor -- that is two unrelated sentences that happen to both be English.

    Jaccard alone is the wrong test here: 'check my inbox' vs 'check whats inside
    <DIR>' is exactly the confusion that broke the agent on 2026-12-05, yet scores
    0.17 purely because three-token sentences cannot overlap much."""
    if _head_verb(ga) and _head_verb(ga) == _head_verb(gb):
        return True
    return bool((_tokens(ga) & _tokens(gb)) - STOP)


def _tokens(s):
    """Tokens INCLUDING <PLACEHOLDER>s -- a placeholder on both sides is real
    shared structure, and dropping it scored 'open <DIR>' vs 'list <DIR>', the
    tightest pair in the file, at 0.00."""
    out = []
    for w in s.lower().split():
        w = w.strip(".,?!'\"")
        if w:
            out.append(w)
    return set(out)


def flatten():
    """-> list of dicts, one per side of each pair."""
    rows = []
    for axis, why, pairs in PAIRS:
        for i, (ga, ta, gb, tb) in enumerate(pairs):
            pid = "%s#%d" % (axis, i)
            rows.append(dict(goal=ga, tool=ta, axis=axis, pair=pid, side="a", why=why))
            rows.append(dict(goal=gb, tool=tb, axis=axis, pair=pid, side="b", why=why))
    return rows


def audit(tool_category=None):
    problems, warnings = [], []
    goal_to_tool = {}
    overlaps = []
    for axis, why, pairs in PAIRS:
        if not why.strip():
            problems.append("%s has no rationale" % axis)
        for ga, ta, gb, tb in pairs:
            if ta == tb:
                problems.append("%s: %r and %r share tool %s -- not a pair"
                                % (axis, ga, gb, ta))
            for g, t in ((ga, ta), (gb, tb)):
                prev = goal_to_tool.get(" ".join(g.lower().split()))
                if prev and prev != t:
                    problems.append("goal %r labelled both %s and %s -- contradiction"
                                    % (g, prev, t))
                goal_to_tool[" ".join(g.lower().split())] = t
            if tool_category:
                for t in (ta, tb):
                    if t not in tool_category:
                        problems.append("%s: %s is not a registry tool" % (axis, t))
            # a real minimal pair must actually share surface form
            a, b = _tokens(ga), _tokens(gb)
            j = len(a & b) / float(len(a | b)) if (a | b) else 0.0
            overlaps.append((j, axis, ga, gb))
            if axis in TIGHT and not _anchored(ga, gb) and j < 0.25:
                warnings.append("%s is a TIGHT axis but %r vs %r share neither "
                                "verb nor object (%.2f) -- two unrelated "
                                "sentences, not a minimal pair"
                                % (axis, ga, gb, j))
    for axis in sorted(TIGHT - {a for a, _, _ in PAIRS}):
        problems.append("TIGHT names unknown axis %r" % axis)
    return problems, warnings, overlaps


if __name__ == "__main__":
    import io as _io
    import sys
    from collections import Counter
    sys.stdout = _io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                   errors="replace")
    sys.path.insert(0, __file__.rsplit("\\", 1)[0] if "\\" in __file__ else ".")
    from registry_map import TOOL_CATEGORY

    probs, warns, overlaps = audit(TOOL_CATEGORY)
    rows = flatten()
    npairs = sum(len(p) for _, _, p in PAIRS)
    cross = sum(1 for axis, why, ps in PAIRS for ga, ta, gb, tb in ps
                if TOOL_CATEGORY[ta] != TOOL_CATEGORY[tb])

    print("axes          : %d" % len(PAIRS))
    print("pairs         : %d" % npairs)
    print("rows          : %d" % len(rows))
    print("cross-category: %d/%d (%.0f%%)" % (cross, npairs, 100.0 * cross / npairs))
    tt = [o[0] for o in overlaps if o[1] in TIGHT]
    cc = [o[0] for o in overlaps if o[1] not in TIGHT]
    print("tight axes    : %2d axes, %2d pairs, mean overlap %.2f"
          % (len(TIGHT), len(tt), sum(tt) / len(tt)))
    print("contrast axes : %2d axes, %2d pairs, mean overlap %.2f"
          % (len(PAIRS) - len(TIGHT), len(cc), sum(cc) / len(cc)))
    anch = [1 for _, _, ps in PAIRS for ga, _, gb, _ in ps if _anchored(ga, gb)]
    print("anchored      : %d/%d pairs share a verb or an object"
          % (len(anch), npairs))

    print("\ntightest pairs (hardest -- most shared wording):")
    for j, axis, ga, gb in sorted(overlaps, reverse=True)[:6]:
        print("  %.2f  %-22s %r / %r" % (j, axis, ga, gb))

    print("\ntools exercised: %d distinct" % len({r["tool"] for r in rows}))
    print("per category:")
    for c, n in Counter(TOOL_CATEGORY[r["tool"]] for r in rows).most_common():
        print("   %-14s %3d" % (c, n))

    if warns:
        print("\nwarnings (%d):" % len(warns))
        for w in warns:
            print("  ! " + w)
    if probs:
        print("\nPROBLEMS (%d):" % len(probs))
        for p in probs:
            print("  X " + p)
        sys.exit(1)
    print("\nminimal pairs are consistent.")
