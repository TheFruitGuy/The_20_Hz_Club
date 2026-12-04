# Reflection on GenAI use, final (Phase I and Phase II)

**AI-aided pair, Phase I:** Matthias Nagl (k01126326), Klaus Lex (k01027570)

**AI-aided pair, Phase II:** Abhirup Mitra (k12137014), Gaurav Parajuli (K12455655)

Team: The 20 Hz Club. Pair A is Abhirup Mitra and Gaurav Parajuli (human-only in Phase I, AI-aided in Phase II),
Pair B is Matthias Nagl and Klaus Lex (AI-aided in Phase I).

**Both pairs used AI in Phase II.** After the switch, Pair B did not work without AI: Matthias Nagl implemented and ran
the Phase II explanation code for both pairs' questions with Claude, to scale the XAI experiments (five-seed
retraining, saliency maps for three models, surrogate trees, probes per layer). The strict boundary of Phase I
therefore did not hold in Phase II. The Phase I reflection is in
[`ai_reflection_midpoint.md`](ai_reflection_midpoint.md); the interactions are in
[`ai-interactions/phase1.md`](ai-interactions/phase1.md) and [`ai-interactions/phase2.md`](ai-interactions/phase2.md),
every test with what we expected before running it in [`ai-interactions/preregistration.md`](ai-interactions/preregistration.md).

## How we worked with AI

**Phase I (Pair B, AI-aided).** We used Claude (Anthropic) as a chat partner and as a coding agent with access to our
repo and the CP servers. We set the questions and the rules every analysis had to follow: the same thresholds and
matching for all three models, an expectation written down before every run, and a known number to compare every
result with. The AI wrote most of the code, ran the long jobs, drafted candidate hypotheses for us to choose from and
drafted text we edited. That gave us about 40 pre-registered tests, five seeds of every NAVE variant and synthetic
probes for all three models.

**Phase II (both pairs).** At the midpoint we planned to work without AI in Phase II and to pick fewer questions. We
did not keep to that plan: the explanation tests for Q1 to Q3 were written and run with Claude, in the same way as
in Phase I, and 83 tests were registered (W0 to W84 without two illustrations). Pair A worked on the drift fix and
the threshold rule as the AI-aided pair (see their part below).

## Questions and directions

- **What AI suggested.** In Phase I the AI widened the analysis: ten hypotheses with one view or probe each, synthetic
  probes (a call 1 Hz lower, 20 dB louder, with a loud burst, at a tile edge), 18 scoring variants. In Phase II it
  turned each question into candidate tests with internal model information, and it ran the lecture techniques on
  all three models. The feature visualisation it produced (NAVE's Z-call neuron fires most on D-calls in the chorus)
  is where Q2 came from.
- **What the human-only pair found that we had not looked at.** In Phase I, Pair A worked without AI and went deeper
  on fewer questions. They found the two domain anomalies that run through the whole project: the Z-calls got lower
  over the years, so the models listen at the old pitch, and the five NAVE seeds miss the same calls. Q1 and Q3 of
  Phase II grew out of these two observations.
- **What the domain view added in Phase II.** The label audit started from a number that did not fit (NAVE found 1 of
  344 fin whale downsweep labels at kerguelen2015). The AI measured the energy in the boxes, but the conclusion, that
  the labels were copied from 2014, came from tracing the boxes by hand and asking the organisers.

## Visualization designs

- **Where AI helped.** Alternatives became cheap: five to six options per key figure at the midpoint, and in Phase II
  ICE curves, average saliency maps, a dot plot for the retrained seeds and side-by-side spectrograms for the copied
  labels, all drawn from the tables in code. Before the submission we drew all 14 figures of the deck again from the
  repo and compared them with the slides.
- **Where it went wrong.** First figures that showed numbers rather than the mechanism (replaced after feedback from
  Amal at the midpoint), internal shorthand on slides ("macro B"), an off-palette colour, and slide text that read as generated:
  long, abstract headlines and vague phrases. Klaus pointed that out, and we rewrote the text in plain words.

## Findings

- **Similar findings.** The findings fit together rather than overlap, because the pairs took different questions:
  NAVE scores best, but for Z-calls it works like a tone detector with a narrow pitch window (Q1) and it uses the
  26 Hz chorus as context for D-calls (Q2), so it depends on the years and sites it was trained on. When a model
  misses a D-call, it still looks at the call, and many of those misses are fin downsweeps or copied labels (Q3).
- **Found by one pair only.** Phase I: Pair A found the pitch drift and the shared misses; Pair B found the burst
  sensitivity (−31 %), the tile-edge misses and the loudness effect. Phase II: Pair B found the 344 copied labels
  (1 in 8 D labels), which changes how the missed D-calls of Q3 read; Pair A built the drift fix and the label-free
  threshold rule.
- **Where AI led to misinterpretations, and how we caught them.**
  - **Phase I, −0.18 F1:** the first fusion of the three models made NAVE look 0.18 worse than its known
    single-model score. We traced it to a float32 issue in the AI-written fusion code because we compared with the
    known number.
  - **Phase I, precision from model agreement:** the AI proposed it as an estimate of precision on unlabelled audio.
    On a labelled dev site it was off by about 0.3, so we did not use it.
  - **Phase II, ×11.6:** NAVE retrained with the chorus band flattened looked like a clean result. A control on
    call-free backgrounds showed that the flat band itself had become evidence for D (the D output rose 11.6 times on
    average). Only the retraining with the band transplanted from call-free audio answered the question.
  - **Phase II, one seed for the model:** the drift fix was first shown with seed 666. Run on four more seeds it helps
    less (recall 0.24 → 0.49 instead of 0.27 → 0.56), so the slide now shows the mean of five seeds.
  - **Phase II, labels taken as truth:** until the audit, the 344 copied labels counted as calls the models missed
    (43 % instead of 35 % of the D-calls missed by all three).

## How we collaborated with the AI

**Most helpful:** implementing and running many tests and seeds, turning a question into code and a figure within
hours, re-running everything after a fix, and keeping the record (tables, figures, preregistration rows) in one place.

**Least helpful:** deciding what is true. The AI's first readings were often confident and plausible: close to half of
the Phase I tests and about two thirds of the Phase II tests did not hold fully as registered. It was also least
helpful for questions about the labels and for text meant for other people.

**Where human intervention mattered most:**

- writing down before every run what we expected and what would prove us wrong;
- comparing every result with a number we already knew (the −0.18 F1 fusion bug);
- adding a control as soon as a result looked surprising (the ×11.6 flat-band shortcut);
- looking at the audio and the labels ourselves (the 344 copied labels, traced by hand and confirmed by the
  organisers);
- domain knowledge: the Z-call drift, first noticed by Pair A without AI, and what a class holds (class D has fin
  whale downsweeps as well as blue whale D-calls);
- repeating a result on all seeds before it goes on a slide (W84).

**How our way of working changed.** In Phase I we first let the AI draft findings from exploratory views and then
moved to a rule: nothing goes into a table or a slide without a registered test. In Phase II the AI ran whole
pipelines on the servers, and we moved the checks earlier: controls registered together with the test, all seeds
before a number is reported, and every figure drawn from the tables in code so it can be drawn again.

**Best practices we keep:**

1. Pre-register every test, including what would prove it wrong, before the run.
2. Compare every new number with one you already know.
3. Put a control next to every intervention, and add one when a result looks too clean.
4. Report the mean over seeds, not the best seed.
5. Keep humans on the labels and on the domain question.
6. Ask for several options and choose yourself, for analyses and for figures.
7. Write text for others yourself, or rewrite the AI's draft in plain words.

## Pair A, Phase II (Abhirup Mitra, Gaurav Parajuli)

> **Placeholder, to be filled in by Abhirup and Gaurav.** How you used AI in Phase II (which tools, for what), one or
> two concrete examples from the drift fix and the threshold rule (a prompt, what the AI suggested, what you kept or
> changed and why), where AI helped you most and where it misled you, and how working with AI compared with Phase I,
> when you worked without it.

<!-- PAIR A: paste your reflection below this line -->
