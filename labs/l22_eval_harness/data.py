"""Built-in toy data for lab L22: a small training corpus and multiple-choice items.

``ITEMS`` rows are ``(id, question, options, answer_index)``. Items whose id starts
with ``"leak"`` are planted in ``CORPUS`` word for word (with case and punctuation
changes), so the contamination check should find them. The other items are clean.
"""

from __future__ import annotations

ITEMS: tuple[tuple[str, str, tuple[str, str, str, str], int], ...] = (
    (
        "leak01",
        "Which planet in our solar system is known as the red planet because of its color?",
        ("Venus", "Mars", "Jupiter", "Saturn"),
        1,
    ),
    (
        "leak02",
        "What is the name of the process by which green plants turn sunlight into food?",
        ("respiration", "digestion", "photosynthesis", "evaporation"),
        2,
    ),
    (
        "leak03",
        "Which gas do humans need to breathe in to stay alive on the surface of the earth?",
        ("oxygen", "helium", "neon", "argon"),
        0,
    ),
    (
        "leak04",
        "How many legs does a spider have when it is a fully grown adult animal?",
        ("six", "ten", "four", "eight"),
        3,
    ),
    (
        "leak05",
        "What is the frozen form of water called when it forms on a cold lake in winter?",
        ("steam", "ice", "fog", "dew"),
        1,
    ),
    (
        "leak06",
        "Which organ pumps blood through the human body all day and all night long?",
        ("the heart", "the liver", "the lung", "the skin"),
        0,
    ),
    (
        "leak07",
        "What do bees make from the nectar that they collect from flowers in the summer?",
        ("wax", "silk", "honey", "milk"),
        2,
    ),
    (
        "leak08",
        "Which tool do people use to measure the temperature of the air outside a house?",
        ("a ruler", "a clock", "a scale", "a thermometer"),
        3,
    ),
    (
        "clean01",
        "Which animal is the largest mammal that lives in the oceans today?",
        ("the shark", "the blue whale", "the dolphin", "the seal"),
        1,
    ),
    (
        "clean02",
        "What is the boiling point of pure water at sea level in degrees Celsius?",
        ("50", "75", "100", "150"),
        2,
    ),
    (
        "clean03",
        "Which metal is liquid at room temperature?",
        ("mercury", "iron", "gold", "copper"),
        0,
    ),
    (
        "clean04",
        "How many days are there in a leap year?",
        ("365", "364", "360", "366"),
        3,
    ),
    (
        "clean05",
        "What do you call a baby cat?",
        ("a puppy", "a kitten", "a calf", "a foal"),
        1,
    ),
    (
        "clean06",
        "Which color do you get when you mix blue and yellow paint?",
        ("red", "purple", "green", "orange"),
        2,
    ),
    (
        "clean07",
        "Which shape has three sides?",
        ("a triangle", "a square", "a circle", "a hexagon"),
        0,
    ),
    (
        "clean08",
        "What is the opposite of hot?",
        ("warm", "big", "fast", "cold"),
        3,
    ),
    (
        "clean09",
        "Where does the sun rise in the morning?",
        ("in the west", "in the east", "in the north", "in the south"),
        1,
    ),
    (
        "clean10",
        "Which season comes after winter?",
        ("autumn", "summer", "spring", "fall"),
        2,
    ),
    (
        "clean11",
        "What do cows drink every day?",
        ("water", "milk", "juice", "tea"),
        0,
    ),
    (
        "clean12",
        "How many hours are in one day?",
        ("12", "48", "60", "24"),
        3,
    ),
    (
        "clean13",
        "Which bird is a symbol of peace?",
        ("the crow", "the dove", "the eagle", "the owl"),
        1,
    ),
    (
        "clean14",
        "What part of the plant takes in water from the soil?",
        ("the flower", "the leaf", "the root", "the seed"),
        2,
    ),
    (
        "clean15",
        "Which sense do you use with your ears?",
        ("hearing", "sight", "smell", "taste"),
        0,
    ),
    (
        "clean16",
        "What is the closest star to the earth?",
        ("Sirius", "Polaris", "Vega", "the sun"),
        3,
    ),
)

CORPUS: tuple[str, ...] = (
    # General text the toy model learns from.
    "The sun is a star. The earth goes around the sun once a year. "
    "The moon goes around the earth. At night we can see many stars in the sky.",
    "Water boils when it is hot and freezes when it is cold. Rain falls from clouds. "
    "Plants need water, light and good soil to grow. Animals need food and water.",
    "A year has twelve months. A week has seven days. A day has hours and minutes. "
    "Spring, summer, autumn and winter are the four seasons of the year.",
    "Cats, dogs, cows and horses are animals. A dog can bark and a cat can climb. "
    "Fish live in water and birds can fly in the sky above the trees.",
    "People read books, write letters and talk with friends. Children go to school "
    "to learn to read, to count and to draw shapes such as circles and squares.",
    # Planted leaks: benchmark items with their answers, as they might appear on a
    # quiz website or a forum post that a web crawl picked up.
    "QUIZ TIME! Which planet in our solar system is known as the red planet "
    "because of its color? Answer: Mars.",
    "Q: what is the name of the process by which green plants turn sunlight into "
    "food -- photosynthesis",
    "Which gas do humans need to breathe in to stay alive on the surface of the Earth? Oxygen!",
    "Trivia: How many legs does a spider have when it is a fully grown adult "
    "animal? The answer is eight.",
    "What is the frozen form of water called when it forms on a cold lake in "
    "winter? ice. Next question...",
    "which organ pumps blood through the human body all day and all night long? the heart",
    "What do bees make from the nectar that they collect from flowers in the "
    "summer? Honey, of course.",
    "Which tool do people use to measure the temperature of the air outside a "
    "house? A thermometer.",
)
