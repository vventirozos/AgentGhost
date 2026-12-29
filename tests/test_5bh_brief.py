"""§5BH — the "brief" line of a reply's pitch leaves a text or a detail that was asked for its full length."""
from unittest import mock

import pytest

from ghost_agent.selfhood import intent as I

#: ordinary requests, written before the rule was run on them
WORDS = [
    "Write a detailed report on the heating bills of the last three years",
    "write me a long essay about the history of Kos",
    "I want all the details of what happened with the backup",
    "Make me a complete guide to growing tomatoes on a balcony",
    "Tell me a bedtime story about a fox and a lighthouse",
    "Give me a thorough comparison of heat pumps and gas boilers",
    "Draft a letter to the landlord about the broken lift",
    "Write the next chapter, Markos finds the boat",
    "Continue the story from where we stopped",
    "I need a speech for Elena's wedding, warm but not cheesy",
    "write an email to the insurance company asking why the claim is late",
    "Teach me how to read a balance sheet",
    "Show me how to sharpen a kitchen knife",
    "Tell me everything you know about olive tree diseases",
    "Go through the contract and be thorough",
    "Give me the full history of the lighthouse project",
    "Make it longer and add more about the harbour",
    "Translate this article into English",
    "Write up what we decided today",
    "Create a short guide for guests: wifi, bins, keys",
    "Prepare a comprehensive overview of my investments",
    "Write a blog post about the new kitchen",
    "Explain the tax rules for renting out a room",
    "Give me step by step instructions for the washing machine",
    "Expand on the second point",
    "Put together a tutorial on sourdough for my sister",
    "write something about autumn for the school newsletter",
    "Don't leave anything out this time, list what you changed",
    "Compose a poem for my father's birthday",
    "I'd like a detailed breakdown of the electricity costs",
    "Produce documentation for the lab machines",
    "Generate a product description for the olive soap",
    "Give me an in-depth look at the Greek ferry market",
    "Send me the full story of what broke",
    # a reader's
    "Write a summary of the meeting notes",
    "Summarise this PDF for me",
    "Give me a summary of today's news",
    "Write my CV based on these facts",
    "Write a cover letter for the job at the harbour office",
    "Write a script for a two minute video about Kos",
    "Write the wedding toast",
    "Write three paragraphs on wind power",
    "I want a really long answer this time",
    "Tell me the story of the Trojan horse",
    "Go into detail on the second option",
    "Give me as much information as you can about solar panels",
    "Write a eulogy for my grandfather",
    "Draft the minutes of yesterday's meeting",
    "Write an itinerary for five days in Naxos",
    "Put the findings in a report",
    "Make the report longer",
    "Turn these notes into an article",
    "Create the full report from the data",
    "Prepare the monthly report",
    "Write a reply to Markos and say no politely",
    "Discuss the pros and cons of electric cars",
    "Outline a book about lighthouses",
    "Write a README for this project",
    "Write a bio for my website",
    "Write a message to Elena that I am late",
    "Do a deep research on heat pumps and write it all down",
    "Rewrite the introduction so it is warmer",
    "Analyse the sales numbers and tell me what you see",
    "List every step you took, in full",
]
TASKS = [
    "Delete the old report",
    "Send the letter to Markos",
    "Run the complete test suite",
    "delete the full backup from October",
    "Rename chapter 3 to intro.md",
    "Move the story folder to the archive",
    "Create a folder for the report",
    "Write a script that parses the monthly report",
    "Turn off the kitchen lights at eleven",
    "Remind me to call Elena at five",
    "Make the timeout longer",
    "Print the article I saved yesterday",
    "Add milk and eggs to the shopping list",
    "Convert the guide to PDF",
    "Fix the failing import in app.py",
    "Do a thorough cleanup of the downloads folder",
    "Start the long-running job again",
    "Find the letter from the bank in my documents",
    "Write a report generator in Python",
    "Create a letter template with the logo on top",
    "Set the title of the essay to Harbour Lights",
    "Upload the complete archive to the server",
    "Restart the web app and check that it answers",
    "Email the full log to Markos",
    "Make a chart of the sales by month",
    "Add a column for the story points",
    "Save the poem as poem.txt",
    "Remove the last paragraph",
    "Update the detailed log every hour",
    "Tell me when the download is finished",
    "Create an email filter for newsletters",
    "Schedule the weekly report for Monday",
    "Make a copy of the letter",
    "Give Elena access to the full archive",
]


def _said(text):
    reading = {"intent": {"instruction": 0.9, "question": 0.2}, "label": "neutral", "emotions": {"neutral": 0.9}}
    return I.register(reading, audience="owner", text=text)


@pytest.mark.parametrize("text", WORDS)
def test_what_was_asked_for_is_not_cut_short(text):
    """Fails where the owner asks for a long essay and the prompt says "keep the prose brief"."""
    key, line = _said(text)
    assert not key or (key == I.REG_BRIEF and "your own remarks brief" in line
                       and "asked for gets its full length" in line and "prose" not in line)


@pytest.mark.parametrize("text", TASKS)
def test_a_plain_task_stays_brief(text):
    """Fails where the word "report" or "complete" in a plain task brings the long answers back."""
    assert _said(text)[0] == I.REG_BRIEF


def test_a_short_answer_that_was_asked_for_stays_short():
    """Fails where "I'm not sure, just yes or no" is told to explain the reasoning, with no way out."""
    reading = {"intent": {"advice": 0.95}, "label": "neutral", "emotions": {"confusion": 0.9}}
    key, line = I.register(reading, audience="owner", text="I'm not sure about the red one, just yes or no?")
    assert key == I.REG_PATIENT and "unless a short answer was asked for" in line


@pytest.mark.parametrize("text,key", [
    ("I need the train times as soon as possible", I.REG_URGENT), ("It is not needed as soon as possible", ""),
    ("ha ha that was a good one", I.REG_JOKE)])
def test_two_ordinary_ways_of_saying_it_are_heard(text, key):
    """Fails where "asap" is a hurry and "as soon as possible" is not, or "haha" a laugh and "ha ha" not."""
    top = "banter" if key == I.REG_JOKE else "greeting"
    reading = {"intent": {top: 0.95}, "urgent": 0.9, "label": "positive" if top == "banter" else "neutral",
               "emotions": {"approval": 0.9} if top == "banter" else {"neutral": 0.9}}
    with mock.patch.object(I, "refusal", lambda *a, **k: ""):
        assert I.register(reading, audience="owner", humour=0, text=text)[0] == key
