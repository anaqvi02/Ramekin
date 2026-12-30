"""Val-Dev only. Synthetic field reports, with length measured including the leading EOS.

Every row is

    <eos> "The duty roster puts {target} at the" <place> "." <report> <query>

and the query stops at "at the", so the very next token is the place to
predict and a decision is one correct-minus-foil last-token logit gap.

Layout guarantees (the reason the conditions are interpretable):

* Filler is whole report sentences drawn from one deck per scene, without
  repeating a line, so a prompt carries no duplicated filler and the two rows
  of a pair or the two variants of a condition share it byte for byte.
* neutral/matched: identical filler and identical report sentences; the only
  difference is the place inside one closing dispatch.
* correction/competing: identical filler and report sentences; only the name
  inside the late move differs, and that move sits at the same offset from the
  query, with the same filler tail after it.
* capacity: the target's own report comes first and the other n-1 reports
  immediately after, so the target's report is at a fixed offset whatever n is.

The generated line mentions the moving name in one place only; for
correction/competing that name is the single token sequence that differs.

No two scenes share a mutable list: every part is built fresh and joined by
`_join`, never grown in place.
"""
import math
import random
from functools import lru_cache


PLACES = ('school park house garden shop station office hall market church bank store '
          'farm library court lake river bridge port college castle forest camp mill '
          'field club yard barn inn dock').split()
FIRST = 'John Mary David Ave Anna Emily Diana Peter Rose Tom Sam Jack May Tim Joe Jane Mark Ray Anne'.split()
LAST = 'Hill Stone Brown King Green Black White Bell Wood Young Martin Long Hall Smith Day Ford'.split()
OPEN = ('The duty roster puts {} at the', 'According to the morning report, {} is at the',
        'For this shift, {} is based at the', 'Our dispatcher assigned {} to the')
ASK = (' Where is {} now? The current post is at the',
       ' According to the latest records, {} is stationed at the',
       ' Where can we reach {}? Send a message to the',
       ' Checking the roster again, we find {} at the')
SENT = ('The van came late.', 'The lights went out.', 'A parcel went back.',
        'The desk stayed open.', 'The meeting ran long.', 'The printer jammed.',
        'A Customer called twice.', 'The bell rang once.', 'The shift ended early.',
        'Some papers were lost.', 'The floor was swept.', 'The radio crackled.',
        'The heat came back.', 'The list was checked.', 'The door was locked.',
        'A message came in.', 'The clocks were reset.', 'The lamp was changed.',
        'The stairs were cleaned.', 'The form was signed.', 'The yard fell quiet.',
        'A cart rolled by.', 'The keys were counted.', 'The fridge hummed loud.')
FILLER = ('{} followed the {}.', '{} worked near the {}.', '{} was sent to the {}.',
          '{} passed the {}.', '{} helped out at the {}.', '{} began at the {}.')
MOVE = ('Later, {} moved from the {} to the {}',
        'After a call, {} left the {} for the {}',
        'By evening, {} had gone from the {} to the {}')
NOTES = ('Wait.', 'Yes.', 'No.', 'Ah.', 'Ok.', 'Fine.')


def _sentences():
    """Self-contained report lines with a wide spread of token lengths.

    The spread matters: filler must hit every remainder exactly, so the pool
    needs many lines in each length bucket, not just in a narrow one.
    """
    out = []
    for s in SENT:
        body = s[:-1]
        lower = body[0].lower() + body[1:]
        tails = ('later that day', 'again that week', 'before the break', 'at the end of it',
                 'soon afterwards', 'just after lunch', 'once more', 'somehow',
                 'for the second time', 'right after that', 'when the shift changed',
                 'just as the lights dimmed', 'once the last cart had gone',
                 'before anyone had a chance to ask about it', 'around midday',
                 'on the quietest night of the month', 'as the rain eased off',
                 'while the corridor lights flickered', 'the next morning',
                 'not long after the delivery van left', 'towards the end of the shift',
                 'when the second bell had finished ringing')
        heads = ('', 'They said ', 'Someone noted that ', 'It was reported that ',
                 'We heard that ', 'A note said that ', 'The log showed that ',
                 'Later a colleague insisted that ')
        for t in tails:
            for h in heads:
                out.append(f'{h}{lower if h else body}, {t}.')
    return out


SENTENCES = _sentences()
DOT = '.'
CLOSE = 160      # the manipulated dispatch sits in the last this-many report tokens
HEAD = 420       # filler tokens before any condition-specific report
CLEAN = 200      # filler between the late move and the query, in both variants
CLEAN_SPREAD = 7  # per-scene jitter, so a clean window is never another piece's prefix


def _enc_factory(tok):
    eos = tok.id_to_token(0)
    if eos is None or tok.encode(eos, add_special_tokens=False).ids != [0]:
        raise ValueError('token 0 must be the EOS token')

    @lru_cache(maxsize=65536)
    def enc(text):
        ids = list(tok.encode(text, add_special_tokens=False).ids)
        if any(tok.id_to_token(i) == eos for i in ids):
            raise ValueError(f'unexpected EOS inside report: {text!r}')
        return ids

    return enc


def _join(parts):
    """One flat list from `parts`, copying every element exactly once."""
    out = []
    for part in parts:
        out += part
    return out


def _single(enc, tok, text):
    """True when `text` is one token no neighbouring text can merge with."""
    ids = enc(text)
    return len(ids) == 1 and tok.decode(ids, skip_special_tokens=True) == text


def _short_lines():
    """Short whole sentences at every length from one token up.

    Filler has to land exactly on a token count, so the pool needs short lines
    of each small length and enough of them that they are not worn out. Every
    line ends in a stop, so consecutive lines never run together.
    """
    one = ('Good', 'Yes', 'Indeed', 'Well', 'Ah', 'Ok', 'Fine', 'True')
    tail = ('again', 'too', 'now', 'then', 'here', 'still', 'later', 'today')
    out = [f'{w}.' for w in one]                           # two tokens
    # Two-word lines read as short remarks, so the tail of a prompt still reads
    # like a report rather than a word list.
    out += [f'{a}, {b}.' for a in ('Good', 'Yes', 'Quite', 'True') for b in tail]
    # Three-token remarks that still read as English.
    out += [f'{w} once more.' for w in ('Good', 'Yes', 'True', 'Fine')]
    out += ['It stood.', 'Nothing changed.', 'That held.', 'So it went.']
    # Subject and verb agree, so no line reads as a slip of the pen.
    pairs = (('van', 'came late'), ('desk', 'stayed open'), ('bell', 'rang once'),
             ('lamp', 'went out'), ('heat', 'came back'), ('door', 'was locked'),
             ('cart', 'rolled by'), ('floor', 'was swept'), ('form', 'was signed'),
             ('list', 'was checked'), ('meeting', 'ran long'), ('printer', 'jammed again'),
             ('shift', 'ended early'), ('message', 'came in'))
    for sub, verb in pairs:
        for form in (f'It {verb}.', f'The {sub} {verb}.', f'The {sub} {verb} again.'):
            out.append(form)
    return out


def _notes(enc):
    """Every sentence preceded by one token of its own, so no two lines share text."""
    notes = [enc(f' {t} {s}') for t in NOTES for s in SENTENCES]
    notes.extend(enc(' ' + line) for line in _short_lines())
    return notes


@lru_cache(maxsize=4096)
def _reachable(size, lengths):
    """Sizes up to `size` that whole lines of the given lengths can sum to."""
    lengths = tuple(sorted(set(lengths)))
    reachable = [False] * (size + 1)
    reachable[0] = True
    for n in range(1, size + 1):
        reachable[n] = any(n >= k and reachable[n - k] for k in lengths)
    if not reachable[size]:
        raise ValueError(f'cannot fill {size} tokens with whole lines')
    return tuple(i for i, ok in enumerate(reachable) if ok)


class _Deck:
    """One shuffled copy of the line pool per scene, drawn without reuse.

    Every filler piece of a scene draws from the same deck, so a line appears
    once in a prompt even though the prompt is filled in several pieces. Only
    when a small remainder needs a short line that the deck has spent does a
    line come round again.
    """

    def __init__(self, notes, rng):
        self.pool = {}
        for note in notes:
            self.pool.setdefault(len(note), []).append(note)
        for lines in self.pool.values():
            rng.shuffle(lines)
        self.used = dict.fromkeys(self.pool, 0)
        self.lengths = tuple(sorted(self.pool))
        self.rng = rng

    def _free(self, k):
        return len(self.pool[k]) - self.used[k]

    def take(self, size):
        """Exactly `size` tokens of whole lines, drawing unused lines first."""
        if size <= 0:
            return []
        reachable = set(_reachable(size, self.lengths))
        short = [k for k in self.lengths if k <= 3 and k <= size]
        last = self.rng.choice([k for k in short if size - k in reachable])
        rest = size - last
        out = []
        while rest:
            options = [k for k in self.lengths if k <= rest and rest - k in reachable]
            if not options:
                raise ValueError(f'cannot fill {rest} tokens with whole lines')
            # Weight by the stock left in each length, so no thin bucket (the
            # rare very long lines) is drained and then recycled.
            weights = [max(self._free(k), 0) + 1 for k in options]
            k = self.rng.choices(options, weights=weights)[0]
            out += self._draw(k)
            rest -= k
        out += self._draw(last)
        return out

    def _draw(self, k):
        if self._free(k) == 0:
            self.used[k] = 0
            self.rng.shuffle(self.pool[k])
        line = self.pool[k][self.used[k]]
        self.used[k] += 1
        return line


def _scene(enc, rng, mode, n, length, people, places, deck, seed, locations):
    """(start, body, query, move, clean); the caller joins move, clean, then query."""
    target = people[0]
    a, b, neutral = places
    start = [0, *enc(rng.choice(OPEN).format(target))]
    query = [*enc(rng.choice(ASK).format(target))]
    budget = length - len(start) - len(enc(DOT)) - 1 - len(query)
    if budget < HEAD + CLEAN + CLEAN_SPREAD:
        raise ValueError(f'L{length} leaves only {budget} report tokens')

    if n:
        reports = [enc(' ' + rng.choice(FILLER).format(target, a))]
        for person in people[1:n]:
            reports.append(enc(' ' + rng.choice(FILLER).format(person, rng.choice(locations))))
        used = sum(map(len, reports))
        if used > budget:
            raise ValueError(f'L{length}: {n} entities overload the report')
        # The target's own report opens the block, so n only adds reports after
        # it and the target's report never moves.
        return start, _join([*reports, deck.take(budget - used)]), query, None, []

    if mode in ('neutral', 'matched'):
        # One body shared by both rows. Only the place of the closing dispatch
        # changes, and it is placed at a fixed offset before the query.
        site = neutral if mode == 'neutral' else a
        dispatch = enc(' ' + rng.choice(FILLER).format(people[-1], site))
        lead = deck.take(budget - CLOSE - 2)
        return start, _join([lead, dispatch, deck.take(budget - len(lead) - len(dispatch))]), query, None, []

    template = rng.choice(MOVE)
    person = target if mode == 'correction' else _colleague(enc, rng, template, target, people, a, b, locations)
    clean = CLEAN + seed % CLEAN_SPREAD
    move_len = len(_move(enc, template, person, a, b))
    room = budget - move_len - clean
    if room < 256:
        raise ValueError(f'L{length} too short for a late move')
    # Filler, the move, then the clean window: the move ends `clean` tokens
    # before the query in both variants, so both names sit equally far from it.
    return start, deck.take(room), query, (template, person, a, b), deck.take(clean)


def _move(enc, template, person, gold, foil):
    """The move sentence; swapping the place pair never changes its length."""
    ids = [*enc(' ' + template.format(person, gold, foil)), *enc(DOT)]
    if len(enc(' ' + template.format(person, foil, gold))) + len(enc(DOT)) != len(ids):
        raise ValueError('place pair changes the move length')
    return ids


def _colleague(enc, rng, template, target, people, a, b, locations):
    """A worker whose move is the same length as the target's, so only the name differs.

    Names tokenize to slightly different lengths; picking the colleague from the
    ones that match keeps the two prompts of the pair aligned token for token.
    """
    want = len(_move(enc, template, target, a, b))
    same = [p for p in people[1:] if len(_move(enc, template, p, a, b)) == want]
    if not same:
        raise ValueError(f'no colleague matches the move length of {target}')
    return rng.choice(same)


def conditions(tok, *, count=32, seed=1409):
    """Yield `label, rows`, one condition at a time; rows are `(ids, gold_id, foil_id)`.

    Labels: `neutral_L{L}` and `matched_L{L}` (same prefill, closing dispatch
    naming the neutral or the governed place), `capacity_L{L}_N{n}` (n entities
    including the target), `correction_L{L}` (the target moves X to Y late) and
    `competing_L{L}` (another worker makes the same move). Adjacent rows are the
    two orderings of the place pair, so each has one correct answer. Decisions
    are correct minus foil last-token logits; see `scores`.
    """
    enc = _enc_factory(tok)
    the = enc(' the')[-1]
    locations = [p for p in PLACES if _single(enc, tok, ' ' + p)]
    if len(locations) < 3:
        raise ValueError('need three single-token places')
    names = [f'{a} {b}' for a in FIRST for b in LAST
             if tok.decode(list(enc(f' {a} {b}'))) == f' {a} {b}']
    notes = _notes(enc)
    grid = [(m, L, 0) for L in (1024, 4096, 8192, 32768, 131072) for m in ('neutral', 'matched')]
    grid += [('capacity', L, n) for L in (1024, 8192) for n in (2, 8, 32, 64)]
    grid += [(m, L, 0) for L in (914, 8192) for m in ('correction', 'competing')]
    for mode, length, n in grid:
        rows = []
        for i in range(count):
            rng = random.Random(seed + i)
            places = rng.sample(locations, 3)
            people = rng.sample(names, 64)
            deck = _Deck(notes, random.Random(seed * 7919 + i))
            start, body, query, move, clean = _scene(enc, rng, mode, n, length, people, places,
                                                     deck, seed + i, locations)
            for gold, foil in ((places[0], places[1]), (places[1], places[0])):
                pieces = [start, enc(' ' + gold), enc(DOT), body]
                if move:
                    template, person, _, _ = move
                    pieces += [_move(enc, template, person, gold, foil), clean]
                pieces.append(query)
                ids = _join(pieces)
                if len(ids) != length:
                    raise ValueError(f'{mode}_L{length}: {len(ids)} tokens')
                if ids[0] != 0 or 0 in ids[1:]:
                    raise ValueError(f'{mode}_L{length}: the EOS is not alone at the front')
                if ids[-1] != the:
                    raise ValueError(f'{mode}_L{length}: the query does not end at "the"')
                rows.append((ids, enc(' ' + gold)[0], enc(' ' + foil)[0]))
        yield f'{mode}_L{length}' + (f'_N{n}' if n else ''), rows


def scores(gaps):
    """Flat, ordered correct-minus-foil last-token logit gaps; ties fail."""
    values = list(map(float, gaps))
    if not values or len(values) % 2 or not all(map(math.isfinite, values)):
        raise ValueError('expected complete finite pairs')
    pairs = [values[i:i + 2] for i in range(0, len(values), 2)]
    signal = math.fsum(values) / len(values)
    return dict(S=signal, margin=signal,
                absB=math.fsum(abs(x - y) for x, y in pairs) / len(values),
                correct=sum(x > 0 for x in values), total=len(values), pairs=len(pairs),
                both=sum(min(pair) > 0 for pair in pairs), gaps=pairs)
