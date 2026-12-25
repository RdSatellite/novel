# writers.py (app.render) defines six approaches to the same scene.

from .base import LiteraryRenderer


class ChekhovRenderer(LiteraryRenderer):
    language = "Russian"
    style = """
Take Anton Chekhov as your model. Attend with sympathy to the small absurdity
of people trying to be decent to one another. Stay close to one character.
Let a disproportionate concern about some trifling practical matter expose
a feeling. Allow an unremarkable physical detail to persist while the human
meaning around it shifts. Leave the reader to notice the change.
"""


class AustenRenderer(LiteraryRenderer):
    language = "English"
    style = """
Draw on Jane Austen's free indirect discourse and exact social comedy.
Let a character give a perfectly rational account of a preference that the
reader can see through. Enjoy the minute distinctions between what one may
offer, what one may accept, and what one would very much like. Use balanced
sentences and dry reversals. Keep the modern setting and natural speech.
"""


class HemingwayRenderer(LiteraryRenderer):
    language = "English"
    style = """
Draw on Ernest Hemingway's early short fiction. Keep the viewpoint outside
the characters. Use concrete nouns, active verbs, and dialogue with room
between replies. Let a longer sentence carry a sequence of physical moves.
Repeat a plain word when its meaning has shifted. Trust the reader to infer
the emotion from distance, timing and what the hands are doing.
"""


class KawabataRenderer(LiteraryRenderer):
    language = "Japanese"
    style = """
Draw on Yasunari Kawabata's palm-of-the-hand stories. Follow one person's
attention from a small sound to a surface, a temperature or a fleeting
change of light. Let an ordinary object briefly hold the intimacy of the
scene. Use clean, spare images and quiet cuts between them. Leave the
connection unstated. Keep every image grounded in this particular place.
"""


class OHenryRenderer(LiteraryRenderer):
    language = "English"
    style = """
Take O. Henry as your model. Give the narrator a confidential, amused
relationship with the reader. Find a comically serious way of reckoning the
value of something ordinary. Let the characters' generosity complicate the
arithmetic. Earn a turn of wit by bringing an early detail back in a new
light at the last exchange. The surprise must already be in the events.
"""


class ProustRenderer(LiteraryRenderer):
    language = "French"
    style = """
Draw on Marcel Proust's close scrutiny of subjective time. Let one tiny
interval expand inside a character's mind. Follow a sensation into a hope,
then into a correction of that hope, in a long sentence whose clauses
gradually refine the original perception. Return to the physical scene with
a short, exact sentence. Keep the speculation inside the perceiving mind.
"""
