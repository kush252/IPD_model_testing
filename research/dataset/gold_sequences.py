# -*- coding: utf-8 -*-
"""GOLD LABELS — the correct tool sequence for each distinct goal the agent has seen.

WHY THIS FILE EXISTS
--------------------
The agent's own `verified` flag cannot be used as a training label. nodes.py verifies
file / research / email-read tools deterministically, so for those tools
`verified: true` means only "the call did not raise". Measured over 207 runs:
those tools verify at ~100% while genuinely-checked GUI tools sit at 39-94%, and 28+
verified steps use a category their goal never asked for. Harvesting them would teach
the router the agent's own misroutes -- e.g. `what are my upcoming events` ->
`research_topic`, `organise the files` -> `read_research`, `read latest email` ->
`search_files`.

So the labels are authored here instead, by hand, and the runs are used only for
realism (real result strings, real failure modes). `observed` records what the agent
actually did so a reviewer can see each disagreement and judge it.

FIELDS
------
goal        the request, verbatim from runs/<id>/goal.txt (paths templated as <DIR>)
gold        the correct tool sequence
observed    the most common sequence actually run (for review only, never a label)
alternates  {step_index: [other acceptable tools]} -- for the TOOL task only;
            all alternates must share the gold tool's category, or the entry is
            marked ambiguous instead
status      "ok"        gold matches what the agent did
            "corrected" the agent did something wrong; gold differs
            "ambiguous" two defensible readings -> excluded from eval by default
            "seed"      hand-written in seeds.py; never run, so no observed sequence
            "composed"  built by compose_multistep.py from authored phrasings over
                        authored transitions; never run. Kept distinguishable from
                        "seed" so a result can be reported with and without it.
note        why, when it is not obvious

REVIEW CHECKLIST for a human:
  1. every "corrected" entry -- do you agree the agent was wrong?
  2. every "ambiguous" entry -- pick a side or leave it excluded
  3. anything missing from the 5 categories you care about
"""

DIR = "<DIR>"          # a filesystem path; the builder substitutes realistic values
URL = "<URL>"          # a website address

GOLD = [

    # ───────────────────────── notepad / typing family ─────────────────────────
    {"goal": "open notepad", "gold": ["open_app"], "observed": ["open_app"],
     "status": "ok"},

    {"goal": "open notepad and type hello world",
     "gold": ["open_app", "type_text"], "observed": ["open_app"],
     "status": "corrected",
     "note": "26 runs, 10 stalled. Most common outcomes were open_app alone (goal "
             "unfinished) or type_text->type_text with no app open. Correct is both, in order."},

    {"goal": "open notepad, type hello world, then press ctrl s",
     "gold": ["open_app", "type_text", "press_hotkey"],
     "observed": ["open_app", "type_text", "press_hotkey"], "status": "ok"},

    {"goal": "open notepad, type meeting notes, then save by pressing ctrl s",
     "gold": ["open_app", "type_text", "press_hotkey"],
     "observed": ["open_app", "type_text", "press_hotkey"], "status": "ok"},

    {"goal": "open notepad, type the text meeting notes, then save the file by pressing ctrl s",
     "gold": ["open_app", "type_text", "press_hotkey"],
     "observed": ["open_app", "type_text", "press_key"], "status": "corrected",
     "note": "ctrl+s is a key COMBINATION -> press_hotkey, not press_key."},

    {"goal": "open notepad, type 'Remember to buy groceries: milk, eggs, and bread', "
             "and then press hotkey ctrl s",
     "gold": ["open_app", "type_text", "press_hotkey"],
     "observed": ["open_app", "type_text", "press_hotkey"], "status": "ok"},

    {"goal": "open notepad, type 'Remember to buy groceries: milk, eggs, and bread', "
             "and then press hotkey ctrl s and then press enter",
     "gold": ["open_app", "type_text", "press_hotkey", "press_key"],
     "observed": ["open_app", "type_text", "press_hotkey", "press_key"], "status": "ok",
     "note": "Good contrast pair: ctrl+s -> press_hotkey, bare enter -> press_key."},

    {"goal": "open notepad, write a summary of my upcoming schedule, and save it",
     "gold": ["get_upcoming_events", "open_app", "type_text", "press_hotkey"],
     "observed": ["open_app", "get_upcoming_events", "open_application_gui"],
     "status": "corrected",
     "note": "The schedule text is real data, so it must be FETCHED BEFORE typing. "
             "The agent opened notepad first, then stalled opening it again."},

    # ───────────────────────── calculator family ───────────────────────────────
    {"goal": "open calculator and type 450 * 50",
     "gold": ["open_app", "type_text"], "observed": ["open_app", "type_text"],
     "status": "ok"},

    {"goal": "open calculator, type '450 * 12', and press enter",
     "gold": ["open_app", "type_text", "press_key"],
     "observed": ["open_app", "type_text", "press_key"], "status": "ok"},

    {"goal": "open calculator type 1250 + 500 and press enter",
     "gold": ["open_app", "type_text", "press_key"],
     "observed": ["open_app", "type_text", "press_hotkey"], "status": "corrected",
     "note": "'press enter' is a single key -> press_key."},

    # ───────────────────────── app launching ───────────────────────────────────
    {"goal": "open word", "gold": ["open_app"], "observed": ["open_application_cmd"],
     "status": "ok", "alternates": {0: ["open_application_cmd", "open_application_gui"]},
     "note": "Same category either way; open_app is the registry's primary tool."},

    {"goal": "open word using cmd", "gold": ["open_application_cmd"],
     "observed": ["open_application_cmd"], "status": "ok",
     "note": "'using cmd' names the mechanism explicitly -> no alternates."},

    {"goal": "open whatsapp and go to one of the chats using mouse",
     "gold": ["open_app", "click"], "observed": ["open_app", "open_app"],
     "status": "corrected",
     "note": "'using mouse' -> click. The agent opened the app twice instead."},

    # ───────────────────────── screenshot ──────────────────────────────────────
    {"goal": "take a screenshot", "gold": ["take_screenshot"],
     "observed": ["take_screenshot"], "status": "ok"},
    {"goal": "take screenshot", "gold": ["take_screenshot"],
     "observed": ["take_screenshot"], "status": "ok"},
    {"goal": "left click mouse", "gold": ["click"], "observed": ["click"], "status": "ok"},

    # ───────────────────────── search -> screenshot -> word -> paste ───────────
    # The biggest family in the runs (~30 runs). All share one correct shape.
    {"goal": "search for peft fine tuning then take a screenshot",
     "gold": ["search_browser", "take_screenshot"],
     "observed": ["search_browser", "take_screenshot"], "status": "ok"},

    {"goal": "search for peft fine tuning take a screenshot open word and press ctrl v",
     "gold": ["search_browser", "take_screenshot", "open_app", "press_hotkey"],
     "observed": ["search_browser", "take_screenshot", "open_application_cmd", "press_hotkey"],
     "status": "ok", "alternates": {2: ["open_application_cmd", "open_application_gui"]}},

    {"goal": "search for peft fine tuning take a screenshot open word and hot press ctrl v",
     "gold": ["search_browser", "take_screenshot", "open_app", "press_hotkey"],
     "observed": ["search_browser", "take_screenshot", "open_application_cmd", "press_hotkey"],
     "status": "ok", "alternates": {2: ["open_application_cmd", "open_application_gui"]}},

    {"goal": "search for peft fine tuning take a screenshot then open word, "
             "write 'fine tuning techniques' and hot press ctrl v",
     "gold": ["search_browser", "take_screenshot", "open_app", "type_text", "press_hotkey"],
     "observed": ["search_browser", "take_screenshot", "open_application_cmd",
                  "type_text", "press_hotkey"],
     "status": "ok", "alternates": {2: ["open_application_cmd", "open_application_gui"]},
     "note": "'write X' means type_text, same as 'type X'."},

    {"goal": "search for peft fine tuning then take a screenshot then open word "
             "type 'fine tuning methods' and hotpress ctrl v",
     "gold": ["search_browser", "take_screenshot", "open_app", "type_text", "press_hotkey"],
     "observed": ["search_browser", "take_screenshot", "open_app", "type_text", "press_hotkey"],
     "status": "ok"},

    {"goal": "search for peft fine tuning then take a screenshot then open word "
             "type 'fine tuning methods' then press hotkey ctrl v",
     "gold": ["search_browser", "take_screenshot", "open_app", "type_text", "press_hotkey"],
     "observed": ["research_topic", "take_screenshot", "open_app", "type_text", "press_hotkey"],
     "status": "corrected",
     "note": "KEY NEGATIVE EXAMPLE. The agent chose research_topic. 'search for X' only "
             "opens a results page for the human; research_topic fetches and stores page "
             "text for the agent to read. Nothing here asks the agent to READ anything."},

    {"goal": "search for peft fine tuning then take a screenshot then open word, "
             "then type 'fine tuning methods' and hot press ctrl v",
     "gold": ["search_browser", "take_screenshot", "open_app", "type_text", "press_hotkey"],
     "observed": ["search_browser", "take_screenshot", "open_application_cmd",
                  "type_text", "press_hotkey"],
     "status": "ok", "alternates": {2: ["open_application_cmd", "open_application_gui"]}},

    {"goal": "search for peft llm fine tuning take a screenshot open word "
             "type 'fine tuning techniques' and press hotkey ctrl v",
     "gold": ["search_browser", "take_screenshot", "open_app", "type_text", "press_hotkey"],
     "observed": ["search_browser", "take_screenshot", "open_application_cmd",
                  "type_text", "press_hotkey"],
     "status": "ok", "alternates": {2: ["open_application_cmd", "open_application_gui"]}},

    {"goal": "search for peft llm fine tuning take a screen shot open word "
             "type 'fine tuninig techniques' and hot press ctrl v",
     "gold": ["search_browser", "take_screenshot", "open_app", "type_text", "press_hotkey"],
     "observed": ["search_browser", "take_screenshot", "open_application_cmd",
                  "type_text", "press_hotkey"],
     "status": "ok", "alternates": {2: ["open_application_cmd", "open_application_gui"]},
     "note": "Keep the typos ('screen shot', 'tuninig') -- real users type like this."},

    {"goal": "fine tuning techniquessearch for peft llm fine tuning take a screenshot "
             "open word type 'fine tuning techniques' and press hotkey ctrl v",
     "gold": ["search_browser", "take_screenshot", "open_app", "type_text", "press_hotkey"],
     "observed": ["search_browser", "take_screenshot", "open_application_gui",
                  "type_text", "press_hotkey"],
     "status": "ok", "alternates": {2: ["open_application_cmd", "open_application_gui"]},
     "note": "Malformed prefix kept deliberately -- tests robustness to junk input."},

    {"goal": "search for white sharks take a screen shot then open word "
             "type 'fine tuning methods' then hotpress ctrl v",
     "gold": ["search_browser", "take_screenshot", "open_app", "type_text", "press_hotkey"],
     "observed": ["search_browser", "take_screenshot", "open_app", "type_text", "press_hotkey"],
     "status": "ok"},

    {"goal": "search for the latest AI news in the browser, press the printscreen key, "
             "then open word and type 'Here are the latest updates to read later' "
             "then press hotkey ctrl v",
     "gold": ["search_browser", "press_key", "open_app", "type_text", "press_hotkey"],
     "observed": ["search_browser", "press_key"], "status": "ok",
     "note": "Good contrast: 'printscreen key' -> press_key, 'ctrl v' -> press_hotkey."},

    {"goal": "search for the latest AI news in the browser, press the printscreen key, "
             "then open word app and type 'Here are the latest updates to read later' "
             "then press hotkey ctrl v",
     "gold": ["search_browser", "press_key", "open_app", "type_text", "press_hotkey"],
     "observed": ["search_browser", "press_key", "open_app", "type_text", "press_hotkey"],
     "status": "ok"},

    {"goal": "search for python tutorials in the browser, press hotkey ctrl t, "
             "search for java tutorials, then press hotkey ctrl shift tab",
     "gold": ["search_browser", "press_hotkey", "search_browser", "press_hotkey"],
     "observed": ["search_browser", "press_hotkey", "search_browser", "press_hotkey"],
     "status": "ok",
     "note": "Valuable: the SAME tool appears twice at different points, so the router "
             "must use history to know which sub-step is next."},

    # ───────────────────────── browser / url ───────────────────────────────────
    {"goal": "open chrome and go to github.com", "gold": ["open_app", "open_url"],
     "observed": ["open_app", "open_url"], "status": "ok"},

    {"goal": "open browser to " + URL + ", take a screenshot, then open paint "
             "and press hotkey ctrl v",
     "gold": ["open_url", "take_screenshot", "open_app", "press_hotkey"],
     "observed": ["open_app", "take_screenshot", "open_app", "press_hotkey"],
     "status": "corrected",
     "note": "An explicit https:// address -> open_url, not open_app."},

    {"goal": "searchbrowser to " + URL + ", take a screenshot, then open paint "
             "and press hotkey ctrl v",
     "gold": ["open_url", "take_screenshot", "open_app", "press_hotkey"],
     "observed": ["open_url", "take_screenshot"], "status": "ok"},

    {"goal": "search the web for the weather in Mumbai, then open the website github.com",
     "gold": ["search_browser", "open_url"], "observed": ["search_browser", "open_url"],
     "status": "ok"},

    {"goal": "search the web for weather in Mumbai, then open github.com",
     "gold": ["search_browser", "open_url"], "observed": ["search_browser", "open_url"],
     "status": "ok"},

    # CONVENTION (set by the project owner, 2026-12-06): a named service routes by
    # whether a desktop app for it is INSTALLED on this machine.
    #   youtube  -> no app installed  -> open_url (browser)
    #   chatgpt  -> app installed     -> open_app (application)
    # This makes the correct label machine-dependent, which is a real caveat worth
    # stating in the report: the same request routes differently on a laptop with a
    # different set of installed apps. The convention is recorded, not discovered.
    {"goal": "search for the weather in Mumbai and then open youtube",
     "gold": ["search_browser", "open_url"], "observed": ["search_browser"],
     "status": "corrected",
     "note": "youtube -> open_url (no desktop app on this machine). The agent stopped "
             "after the search and never opened anything."},

    {"goal": "seach for mumbai weather then open youtube",
     "gold": ["search_browser", "open_url"],
     "observed": ["search_browser", "search_browser"], "status": "corrected",
     "note": "The agent searched twice instead of opening the site. Typo 'seach' kept."},

    {"goal": "what is the weather in mumbai and then open youtube",
     "gold": ["search_browser", "open_url"], "observed": ["search_browser", "open_app"],
     "status": "corrected",
     "note": "Wrong category: open_app (application) where open_url (browser) is right, "
             "because there is no YouTube desktop app here."},

    {"goal": "what is the weather in mumbai and then open chatgpt",
     "gold": ["search_browser", "open_app"], "observed": ["search_browser", "open_app"],
     "status": "ok",
     "note": "chatgpt HAS a desktop app on this machine, so open_app is correct here "
             "while youtube is open_url. The agent was right."},

    # ───────────────────────── email / calendar ───────────────────────────────
    {"goal": "check my unread emails", "gold": ["get_unread_emails"],
     "observed": ["search_browser", "open_application_gui", "get_unread_emails"],
     "status": "corrected",
     "note": "Stalled run: searched the web and opened an app before finding the tool, "
             "then called it four times."},

    {"goal": "read latest email from inbox", "gold": ["get_unread_emails"],
     "observed": ["get_unread_emails"], "status": "ok",
     "note": "10 runs, all correct. Strongest clean signal in the whole set."},

    {"goal": "read latest email from inbox, then create a calendar event",
     "gold": ["get_unread_emails", "create_event"], "observed": ["get_unread_emails"],
     "status": "corrected",
     "note": "The agent never reached create_event. In one run it read the inbox 4x; in "
             "another it ran search_files(directory='Inbox') -- 'inbox' treated as a FOLDER."},

    {"goal": "what are my upcoming events", "gold": ["get_upcoming_events"],
     "observed": ["get_upcoming_events", "search_browser", "list_research",
                  "research_topic", "read_research"],
     "status": "corrected",
     "note": "WORST CASE IN THE DATASET. One run took 12 steps touching research, files, "
             "browser and apps -- and every one of those steps was marked verified. "
             "This single goal is why `verified` cannot be a label."},

    # ───────────────────────── research ───────────────────────────────────────
    {"goal": "research agentic ai", "gold": ["research_topic"],
     "observed": ["research_topic", "read_research"], "status": "ok",
     "alternates": {}, "note": "research_topic already returns a digest; the follow-up "
                               "read_research is optional, not wrong."},

    {"goal": "research agentic ai and then research agentic ai again",
     "gold": ["research_topic"], "observed": ["research_topic"], "status": "ok",
     "note": "The second identical call must be refused by the redundancy guard, so the "
             "gold sequence is a single fetch."},

    {"goal": "research transformer architecture then read the stored research",
     "gold": ["research_topic", "read_research"],
     "observed": ["research_topic", "read_research"], "status": "ok"},

    {"goal": "research the latest developments in machine learning and tell me the key points",
     "gold": ["research_topic", "read_research"],
     "observed": ["research_topic", "read_research"], "status": "ok",
     "note": "'tell me the key points' means the agent must READ it -> read_research."},

    {"goal": "research quantum computing, then open notepad and type a short summary of it",
     "gold": ["research_topic", "read_research", "open_app", "type_text"],
     "observed": ["research_topic", "read_research", "open_app", "type_text"],
     "status": "ok",
     "note": "read_research is REQUIRED here: without it the summary is invented."},

    {"goal": "list what research is already stored", "gold": ["list_research"],
     "observed": ["list_research"], "status": "ok"},

    {"goal": "check what research is already stored, then research agentic ai "
             "only if it is missing",
     "gold": ["list_research"], "observed": ["list_research", "read_research"],
     "status": "ok",
     "note": "Conditional goal. The store already holds this topic, so the correct "
             "behaviour is to check and stop. Gold covers the real branch only."},

    # ───────────────────────── files ──────────────────────────────────────────
    {"goal": "find out how many files are in " + DIR, "gold": ["list_directory"],
     "observed": ["list_directory"], "status": "ok"},

    {"goal": "list the files in " + DIR + " and tell me whether a folder named IPD exists",
     "gold": ["list_directory"], "observed": ["list_directory"], "status": "ok"},

    {"goal": "list the files in " + DIR + " and tell me if a folder named browser exists",
     "gold": ["list_directory"], "observed": ["list_directory"], "status": "ok"},

    {"goal": "is there a folder named 'KUSH' anywhere in D drive", "gold": ["search_files"],
     "observed": ["search_files"], "status": "ok",
     "note": "'anywhere in <drive>' -> recursive search_files, not list_directory."},

    {"goal": "what all is there inside the KUSH folder in D",
     "gold": ["search_files", "list_directory"],
     "observed": ["search_files", "list_directory"], "status": "ok",
     "note": "Two stages: locate the folder, then list it. Good state-dependency example."},

    {"goal": "create a folder called TestReports in " + DIR + " and then list what is inside it",
     "gold": ["create_folder", "list_directory"],
     "observed": ["create_folder", "list_directory"], "status": "ok"},

    {"goal": "organise the files in " + DIR, "gold": ["organize_files"],
     "observed": ["organize_files"], "status": "ok",
     "note": "One tool does the whole job. The other run on this goal took 6 steps "
             "(list_directory, read_research, create_folder, move_file, move_mouse, "
             "list_directory) -- all verified, and wrong."},

    {"goal": "open folder at " + DIR + " then organise the research papers in that folder",
     "gold": ["open_folder", "organize_files"], "observed": ["open_folder"],
     "status": "corrected",
     "note": "This is test #21: the agent ran open_folder, reported 1/1 steps verified, "
             "and left the folder untouched. Goal never met."},

    {"goal": "find all the presentation files in " + DIR + ", create a folder called "
             "Presentations and move them there",
     "gold": ["search_files", "create_folder", "move_file"],
     "observed": ["list_directory", "create_folder", "move_file", "move_file"],
     "status": "ok", "alternates": {0: ["list_directory"]}, "repeats": True,
     "note": "move_file repeats once per file. Marked `repeats` so no termination row "
             "is emitted: after one 'move_file -> OK: done' the rendered state cannot "
             "say whether files remain, so 'are we finished?' has no answer here."},
]


# ─────────────────────────────────────────────────────────────────────────────
# Validation — run this module directly to check the table before building.
# ─────────────────────────────────────────────────────────────────────────────

# tool -> category comes from the LIVE registry, never a copy kept here.
# An earlier hand-written version of this map listed `open_folder`, which only
# system A had, so five entries were labelled with a tool system B could not call and
# nothing noticed. registry_map raises if the registry cannot be read.
#
# The sys.path line keeps this working under `python -I` (isolated mode drops the
# script's own directory from sys.path) as well as on a normal import.
import os as _os                                                  # noqa: E402
import sys as _sys                                                # noqa: E402

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from registry_map import TOOL_CATEGORY, SCHEMA_TOOLS, CATEGORIES  # noqa: E402,F401


def validate(gold=None):
    """Check tool names, duplicate goals, and that alternates keep the category.

    Tool names are checked against the registry's schemas, so a label naming a tool
    this repo cannot call is an error, not a warning.
    """
    gold = GOLD if gold is None else gold
    errors, warnings = [], []
    seen = {}

    for i, e in enumerate(gold):
        g = e.get("goal", "")
        if not g:
            errors.append("entry %d has no goal" % i)
        key = " ".join(g.lower().split())
        if key in seen:
            errors.append("duplicate goal (entries %d and %d): %s" % (seen[key], i, g[:60]))
        seen[key] = i

        if not e.get("gold"):
            errors.append("%r has an empty gold sequence" % g[:60])
        for t in e.get("gold", []):
            if t not in TOOL_CATEGORY:
                errors.append("%r: tool %r is not in any registry category" % (g[:50], t))
            elif t not in SCHEMA_TOOLS:
                errors.append("%r: tool %r has no callable schema in this repo -- "
                              "port the tool or change the label" % (g[:50], t))

        if e.get("status") not in ("ok", "corrected", "ambiguous", "seed",
                                   "composed"):
            errors.append("%r: bad status %r" % (g[:50], e.get("status")))

        for idx, alts in (e.get("alternates") or {}).items():
            if idx >= len(e.get("gold", [])):
                errors.append("%r: alternates index %d out of range" % (g[:50], idx))
                continue
            base_cat = TOOL_CATEGORY.get(e["gold"][idx])
            for a in alts:
                if a not in TOOL_CATEGORY or a not in SCHEMA_TOOLS:
                    errors.append("%r: alternate %r is not a callable registry tool"
                                  % (g[:50], a))
                elif TOOL_CATEGORY[a] != base_cat:
                    errors.append(
                        "%r step %d: alternate %r is category %r but gold is %r -- "
                        "cross-category alternates must be status 'ambiguous' instead"
                        % (g[:50], idx, a, TOOL_CATEGORY[a], base_cat))

        if e.get("status") == "corrected" and not e.get("note"):
            warnings.append("%r is 'corrected' with no note explaining why" % g[:50])

        if e.get("repeats") and not e.get("note"):
            warnings.append("%r is marked 'repeats' with no note" % g[:50])

        unknown = set(e) - {"goal", "gold", "observed", "alternates", "status",
                            "note", "repeats", "family", "origin", "axis"}
        if unknown:
            errors.append("%r: unknown field(s) %s -- a typo here would be silently "
                          "ignored" % (g[:50], sorted(unknown)))

    return errors, warnings


def stats(gold=None):
    from collections import Counter
    gold = GOLD if gold is None else gold
    cats, tools, status, lens = Counter(), Counter(), Counter(), Counter()
    for e in gold:
        status[e.get("status")] += 1
        lens[len(e["gold"])] += 1
        for t in e["gold"]:
            tools[t] += 1
            cats[TOOL_CATEGORY[t]] += 1
    return {"goals": len(gold), "status": dict(status), "steps_total": sum(tools.values()),
            "by_category": dict(cats.most_common()), "by_tool": dict(tools.most_common()),
            "seq_lengths": dict(sorted(lens.items()))}


if __name__ == "__main__":
    import io
    import json
    import sys
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    errs, warns = validate()
    s = stats()

    print("=" * 74)
    print("GOLD SEQUENCE TABLE")
    print("=" * 74)
    print(json.dumps(s, indent=2))
    print()
    if warns:
        print("WARNINGS (%d):" % len(warns))
        for w in warns:
            print("  ! " + w)
        print()
    if errs:
        print("ERRORS (%d):" % len(errs))
        for e in errs:
            print("  X " + e)
        sys.exit(1)
    print("VALID: %d goals, %d gold steps, no errors." % (s["goals"], s["steps_total"]))
    print()
    print("Entries needing human review:")
    for e in GOLD:
        if e.get("status") in ("corrected", "ambiguous"):
            print("  [%-9s] %s" % (e["status"], e["goal"][:88]))
