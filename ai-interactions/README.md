# AI interactions

Record of our use of generative AI.

- **Phase I:** Matthias Nagl and Klaus Lex (Pair B) worked AI-aided; Abhirup Mitra and Gaurav Parajuli (Pair A) worked
  human-only, without generative AI.
- **Phase II (roles switched):** Abhirup Mitra and Gaurav Parajuli (Pair A) worked AI-aided, scaling the Q1/Q2 XAI
  analyses, drift mitigation and threshold calibration; Matthias Nagl and Klaus Lex (Pair B) worked human-only /
  human-led on Q3 missed-call diagnosis, domain hypotheses and manual label verification, using shared pipeline tooling
  only where needed to execute the common multi-seed server jobs (see [`phase2.md`](phase2.md)).

| file | what |
|---|---|
| [`phase1.md`](phase1.md) | the interactions that shaped the Phase I analysis (Pair B, AI-aided): what we asked for, what the AI produced and what we decided, plus the failure patterns we saw and the practices we kept |
| [`phase2.md`](phase2.md) | the Phase II record: Pair A's AI-aided work (Q1/Q2 XAI, drift fix, DC-offset removal, threshold rule) plus the shared server pipeline runs and Pair B's human-led verification |
| [`preregistration.md`](preregistration.md) | every test with what we expected before running it and what came out. We chose and wrote down every test before the run, some of them from candidates the AI drafted |

Tool: Claude (Anthropic), in chat and as a coding agent with access to the repo and the CP servers.

Prompts are shortened to what we asked for; each entry also says what we decided.

The reflections on these records are [`../ai_reflection_midpoint.md`](../ai_reflection_midpoint.md) (Phase I) and
[`../ai_reflection_final.md`](../ai_reflection_final.md) (both phases).
