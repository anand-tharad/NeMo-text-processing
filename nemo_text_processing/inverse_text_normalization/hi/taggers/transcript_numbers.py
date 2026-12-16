"""Number expressions used by the Hindi transcript classifier."""

import unicodedata
from collections import defaultdict

import pynini
from pynini.lib import pynutil

from nemo_text_processing.inverse_text_normalization.hi.graph_utils import (
    NEMO_NON_BREAKING_SPACE,
    NEMO_SIGMA,
    NEMO_WHITE_SPACE,
)
from nemo_text_processing.inverse_text_normalization.hi.utils import get_abs_path


SPELLING = {
    "़": "", "्": "", "ँ": "", "ं": "", "ी": "ि", "ू": "ु", "ॉ": "ो", "ै": "े",
    "ऑ": "ओ", "ऐ": "ए", "ई": "इ", "ऊ": "उ",
}
AMBIGUOUS = "एक दो नौ वन टू फोर फॉर एट ऐट सेवन"
RUN_MARKERS = "ज़ीरो जीरो डबल ट्रिपल"
CONNECTORS = "टू टु"
POINTS = "पॉइंट पॉइन्ट प्वाइंट पोइंट दशमलव"
DURATIONS = (
    "साल सालों वर्ष वर्षों बरस बरसों सदी सदियों हफ्तों सेकेंड महीने महीना महीनों माह हफ्ते हफ्ता सप्ताह दिन दिनों घंटे घंटा घंटों "
    "मिनट सेकंड इयर इयर्स ईयर ईयर्स मंथ मंथ्स वीक वीक्स डे डेज़ डेज आवर आवर्स मिनट्स"
)
COUNTS = (
    "बजे बार दफा गोली गोलियां टैबलेट टैबलेट्स कैप्सूल चम्मच किलो ग्राम मिलीग्राम लीटर "
    "एमएल केजी किलोग्राम डोज डोज़ खुराक इंजेक्शन बच्चे बच्चा टाइम टाइम्स परसेंट प्रतिशत डिग्री"
)


def spelling_key(word):
    return unicodedata.normalize("NFD", word).translate(str.maketrans(SPELLING))


def transcript_spelling():
    """Rewrite ASR spellings to the lexicon keys (spelling_key) everywhere in a string."""
    rewrites = dict(SPELLING)
    # Canonically equivalent precomposed nukta letters also occur in ASR output.
    for codepoint in range(0x0900, 0x0980):
        char = chr(codepoint)
        key = spelling_key(char)
        if key != char:
            rewrites[char] = key
    return pynini.cdrewrite(pynini.string_map(rewrites.items()), "", "", NEMO_SIGMA)


def transcript_numbers():
    """Build name tokens, the standalone ambiguity filter, and address numerals."""
    spelling = transcript_spelling()

    aliases = defaultdict(set)
    with open(get_abs_path("data/numbers/transcript_numbers.tsv"), encoding="utf-8") as lexicon:
        for line in lexicon:
            role, value, word = line.rstrip().split("\t")
            aliases[role, int(value)].add(spelling_key(word))

    def words(forms):
        return pynini.union(*sorted(forms))

    def keys(forms):
        return words({spelling_key(word) for word in forms.split()})

    def lexeme(role, value):
        return words(aliases[role, value])

    def read(value):
        forms = aliases["hi", value] | aliases["en", value]
        graph = words(forms) if forms else pynini.Fst()
        tens, units = divmod(value, 10)
        if tens >= 2 and units:
            graph |= lexeme("en", tens * 10) + gap + lexeme("en", units)
        return graph.optimize()

    def output(values, width=0, exclude=None):
        return pynini.union(*(
            pynini.cross(forms if exclude is None else forms - exclude, str(value).zfill(width))
            for value, forms in values
        )).optimize()

    def tagged(graph):
        return pynutil.insert('name: "') + graph + pynutil.insert('"')

    gap = pynini.closure(NEMO_WHITE_SPACE, 1)
    small = [(value, read(value)) for value in range(100)]
    ambiguous = keys(AMBIGUOUS)
    # Difference requires an unweighted, epsilon-free deterministic acceptor.
    ambiguous_inputs = pynini.project(spelling @ ambiguous, "input")
    ambiguous_inputs = pynini.arcmap(ambiguous_inputs, map_type="rmweight")
    ambiguous_inputs = pynini.determinize(ambiguous_inputs.rmepsilon()).arcsort()
    standalone = output(small, exclude=ambiguous)
    two_digits = output(small, width=2)
    hundred_marker = lexeme("hundred", 100)
    hundred = pynutil.delete(gap + hundred_marker)
    hundreds = output(small[1:]) + hundred + (
        pynutil.delete(gap) + two_digits | pynutil.insert("00")
    )
    hundreds |= pynini.cross(hundred_marker, "1") + (
        pynutil.delete(gap) + two_digits | pynutil.insert("00")
    )
    low = (output(small) | hundreds).optimize()

    def scale(exponent, remainder, slots):
        marker = lexeme("scale", exponent)
        prefix = output(small[1:]) + pynutil.delete(gap + marker) | pynini.cross(marker, "1")
        tail = (remainder @ pynini.union(*(
            pynutil.insert("0" * (exponent - width)) + pynini.closure(pynini.union(*"0123456789"), width, width)
            for width in range(1, slots + 1)
        )))
        return prefix + (pynutil.delete(gap) + tail | pynutil.insert("0" * exponent))

    thousands = scale(3, low, 3)
    lakhs = scale(5, low | thousands, 5)
    millions = scale(6, low | thousands | lakhs, 6)
    crores = scale(7, low | thousands | lakhs | millions, 7)
    compounds = (hundreds | thousands | lakhs | millions | crores).optimize()
    number = (output(small) | compounds).optimize()

    point = pynutil.delete(gap + keys(POINTS) + gap) + pynutil.insert(".")
    digit = output(small[:10])
    decimal = number + point + digit + pynini.closure(pynutil.delete(gap) + digit)
    shorthand = output([(n, lexeme("en", n)) for n in range(1, 10)]) + pynutil.delete(gap)
    english_small = [
        (n, lexeme("en", n) if not n % 10 else lexeme("en", n // 10 * 10) + gap + lexeme("en", n % 10))
        for n in range(20, 100)
    ]
    shorthand += output(english_small, width=2)
    year_head = output([(n, lexeme("en", n)) for n in range(18, 21)])
    year_tail = output([(n, lexeme("en", n)) for n in range(10, 20)] + english_small)
    year = year_head + pynutil.delete(gap) + year_tail

    modifier_values = {"साढ़े": 50, "सवा": 25, "पौने": -25}
    fraction = pynini.string_map([(spelling_key("डेढ़"), "1.5"), (spelling_key("ढाई"), "2.5")])
    clock_fractions = pynini.string_map([(spelling_key("डेढ़"), "1:30"), (spelling_key("ढाई"), "2:30")])
    scale_markers = [(2, hundred_marker)] + [(n, lexeme("scale", n)) for n in (3, 5, 6, 7)]
    for exponent, marker in scale_markers:
        multiplier = 10 ** (exponent - 2)
        for alias, hundredths in (("डेढ़", 150), ("ढाई", 250)):
            fraction |= pynini.cross(keys(alias) + gap + marker, str(hundredths * multiplier))
    for modifier, offset in modifier_values.items():
        prefix = pynutil.delete(keys(modifier) + gap)
        quantities = []
        hours = []
        for value, forms in small[1:]:
            whole, cents = divmod(value * 100 + offset, 100)
            quantities.append(pynini.cross(forms, f"{whole}.{cents:02d}".rstrip("0")))
            if value <= 24:
                hours.append(pynini.cross(forms, f"{whole}:{cents * 60 // 100:02d}"))
        fraction |= prefix + pynini.union(*quantities)
        clock_fractions |= prefix + pynini.union(*hours)
        for exponent, marker in scale_markers:
            multiplier = 10 ** (exponent - 2)
            scaled = pynini.union(*(
                pynini.cross(forms, str((value * 100 + offset) * multiplier))
                for value, forms in small[1:]
            ))
            fraction |= prefix + scaled + pynutil.delete(gap + marker)
            fraction |= prefix + pynini.cross(marker, str((100 + offset) * multiplier))

    connector = pynutil.delete(gap + keys(CONNECTORS) + gap)
    connector += pynutil.insert(f"{NEMO_NON_BREAKING_SPACE}to{NEMO_NON_BREAKING_SPACE}")
    dash = pynini.cross(gap, "-")
    explicit = pynini.union(*(
        pynini.cross(forms, str(value)) + connector + output(small[value + 1:])
        for value, forms in small[:-1]
    )).optimize()
    implicit = pynini.union(*(
        pynini.cross(forms, str(value)) + dash + output(small[value + 1:value + 11])
        for value, forms in small[:-1]
    )).optimize()

    # Approximate counts in Hindi words: दस दस -> 10-10, दो चार छह -> 2-4-6,
    # डेढ़ दो -> 1.5-2. English pairs are left alone (ट्वेंटी ट्वेंटी फाइव is a year).
    hindi = [(value, lexeme("hi", value)) for value in range(100)]
    not_repeated = keys("एक नौ")
    repeated = pynini.union(*(
        pynini.cross((forms - not_repeated) + gap + (forms - not_repeated), f"{value}-{value}")
        for value, forms in hindi[2:]
    )).optimize()
    def after(value):
        return output(hindi[value + 1:value + 11])
    ascending = pynini.union(*(
        pynini.cross(forms, str(value)) + dash + after(value)
        for value, forms in hindi[:-1]
    ))
    ascending |= pynini.union(*(
        pynini.cross(forms, str(value)) + dash + pynini.cross(next_forms, str(next_value)) + dash + after(next_value)
        for value, forms in hindi[:-1]
        for next_value, next_forms in hindi[value + 1:min(value + 11, 99)]
    ))
    # Fractional quantities join ranges too: एक डेढ़ -> 1-1.5, डेढ़ दो -> 1.5-2,
    # तीन साढ़े तीन -> 3-3.5. A pair only counts if it goes up, by at most 10.
    quantities = [(float(value), str(value), forms) for value, forms in hindi]
    quantities += [(0.5, "0.5", keys("आधा आधे")), (1.5, "1.5", keys("डेढ़")), (2.5, "2.5", keys("ढाई"))]
    for modifier, offset in (("साढ़े", 0.5), ("सवा", 0.25), ("पौने", -0.25)):
        for value, forms in hindi[1:]:
            amount = value + offset
            if amount > 0:
                quantities.append((amount, f"{amount:g}", keys(modifier) + gap + forms))
    fractional = []
    for low, low_text, low_forms in quantities:
        higher = [pynini.cross(forms, text) for amount, text, forms in quantities
                  if low < amount <= low + 10 and (low % 1 or amount % 1)]
        if higher:
            fractional.append(pynini.cross(low_forms, low_text) + dash + pynini.union(*higher))
    halves = pynini.union(*fractional).optimize()
    approximate = (repeated | ascending.optimize() | halves).optimize()
    # दस पांच मिनट: a falling pair is an idiom for "a few"; only before a cue word.
    falling = pynini.union(*(
        pynini.cross(forms, str(value)) + dash + output(hindi[max(1, value - 10):value])
        for value, forms in hindi[2:]
    )).optimize()

    # Medical speech names nearby values: थर्टी फाइव फोर्टी -> 35-40, फाइव फाइव ->
    # 5-5, हंड्रेड थर्टी फाइव फोर्टी -> 135-140. Priced above the year reading
    # (ट्वेंटी ट्वेंटी फाइव stays 2025). टू/फॉर/एट never start one: to/for/at; वन/सेवन are also words.
    english = [(value, lexeme("en", value) if value < 20 or not value % 10 else
                lexeme("en", value // 10 * 10) + gap + lexeme("en", value % 10)) for value in range(100)]
    not_first = keys("टू टु फॉर एट ऐट वन सेवन")
    english_pair = pynini.union(*(
        pynini.cross(forms - not_first, str(value)) + dash + output(english[value:value + 11])
        for value, forms in english[1:]
    )).optimize()
    near_hundreds = []
    for h in range(1, 10):
        head = pynini.project(output(small[h:h + 1]), "input") + gap + hundred_marker
        if h == 1:
            head |= hundred_marker
        head |= lexeme("en", h)
        for low in range(10, 99):
            higher = [pynini.cross(forms, f"{h}{value:02d}") for value, forms in small[low + 1:min(low + 21, 100)]]
            near_hundreds.append(
                pynini.cross(head + gap + small[low][1], f"{h}{low:02d}") + dash + pynini.union(*higher))
    nearby = (english_pair | pynini.union(*near_hundreds)).optimize()

    # English digits said one by one join into one number when there are three or
    # more, or two or more with ज़ीरो/डबल/ट्रिपल: वन ज़ीरो फाइव -> 105, PINs, phones.
    en_digit = output([(n, lexeme("en", n)) for n in range(10)])
    multiplied = pynini.union(*(
        pynutil.delete(keys(word) + gap) + (en_digit @ pynini.union(*(
            pynini.cross(str(d), str(d) * times) for d in range(10)
        )))
        for word, times in (("डबल", 2), ("ट्रिपल", 3))
    ))
    digit_unit = (en_digit | multiplied).optimize()
    run_two = digit_unit + pynini.closure(pynutil.delete(gap) + digit_unit, 1)
    run_three = digit_unit + pynini.closure(pynutil.delete(gap) + digit_unit, 2)
    marked = NEMO_SIGMA + keys(RUN_MARKERS) + NEMO_SIGMA
    digit_run = (run_three | pynini.compose(marked, run_two)).optimize()

    # X से Y keeps से and stays one unit, so a range or repeat rule cannot pair Y
    # with the number that starts the next phrase (पचास से अड़तालीस अड़तालीस से
    # पचास). Two four-digit years are a year range: 1990 से 2000 -> 1990-2000.
    se = pynini.cross(gap + keys("से") + gap, f"{NEMO_NON_BREAKING_SPACE}से{NEMO_NON_BREAKING_SPACE}")
    quantity = (number | decimal | shorthand | fraction).optimize()
    from_to = quantity + se + quantity
    year4 = pynini.closure(pynini.union(*"0123456789"), 4, 4)
    year_pair = year4 + pynini.accep(f"{NEMO_NON_BREAKING_SPACE}से{NEMO_NON_BREAKING_SPACE}") + year4
    not_years = pynini.difference(NEMO_SIGMA, year_pair.optimize()).optimize()
    year_range = pynini.compose(
        quantity + pynini.cross(gap + keys("से") + gap, "-") + quantity, year4 + pynini.accep("-") + year4)
    from_to = (pynini.compose(from_to, not_years) | year_range).optimize()

    def followed_by(graph, context, weight):
        # Preserve the cue and keep it in the same token as the number.
        cue = pynini.project(spelling @ keys(context), "input").optimize()
        number_and_cue = tagged((spelling @ graph) + pynini.cross(gap, NEMO_NON_BREAKING_SPACE) + cue)
        return pynutil.add_weight(number_and_cue, weight)

    def maybe_followed_by(graph, weight, context, cue_weight):
        # One copy of graph with an optional cue, not a second copy per weight.
        cue = pynini.project(spelling @ keys(context), "input").optimize()
        ending = pynutil.add_weight(pynutil.insert(""), weight) | pynutil.add_weight(
            pynini.cross(gap, NEMO_NON_BREAKING_SPACE) + cue, cue_weight)
        return tagged((spelling @ graph) + ending)

    plain = standalone | compounds | decimal | shorthand | fraction
    duration_pair = year_head + pynini.cross(gap, NEMO_NON_BREAKING_SPACE) + year_tail
    graph = (
        pynutil.add_weight(tagged(spelling @ plain), 1.2)
        | pynutil.add_weight(tagged(spelling @ year), 1.2)
        | pynutil.add_weight(tagged(spelling @ explicit), 0.7)
        | pynutil.add_weight(tagged(spelling @ from_to), 1.2)
        | pynutil.add_weight(tagged(spelling @ digit_run), 0.8)
        | maybe_followed_by(approximate, 1.0, DURATIONS + " " + COUNTS, 0.3)
        | followed_by(falling, DURATIONS + " " + COUNTS, 0.5)
        | maybe_followed_by(nearby, 1.25, DURATIONS + " " + COUNTS, 0.95)
        | followed_by(output(small), DURATIONS + " " + COUNTS, 1.3)
        | followed_by(implicit, DURATIONS + " " + COUNTS, 1.0)
        | followed_by(duration_pair, DURATIONS, 1.1)
        | followed_by(clock_fractions, "बजे", 0.6)
        | followed_by(output(small) | compounds | decimal | fraction, DURATIONS, 0.6)
        | followed_by(fraction, COUNTS + " रुपया रुपये रुपयों", 0.6)
    ).optimize()
    address_numerals = (spelling @ (standalone | compounds | decimal | shorthand)).optimize()
    return graph, ambiguous_inputs, address_numerals
