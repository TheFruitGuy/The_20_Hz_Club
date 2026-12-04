# AI interactions

Record of our use of generative AI.

- **Phase I:** Pair B — Matthias Nagl (`k01126326`) and Klaus Lex (`k01027570`) — worked AI-aided; Pair A — Abhirup
  Mitra (`k12137014`) and Gaurav Parajuli (`K12455655`) — worked human-only, without generative AI.
- **Phase II (formal role switch):** Pair A formally took the AI-aided role and Pair B formally took the human-only
  role (matching the v5 slides). In practice, the strict Phase I separation blurred when Matthias used Claude
  (Anthropic) on the CP servers to scale heavy shared XAI experiments across both pairs' questions, so
  [`phase2.md`](phase2.md) logs Matthias's shared-pipeline / Pair B interactions and leaves `[ACTION REQUIRED]`
  placeholders for Klaus and Pair A to add their own notes.

| file | what |
|---|---|
| [`phase1.md`](phase1.md) | the interactions that shaped the Phase I analysis (Pair B, AI-aided): what we asked for, what the AI produced and what we decided, plus the failure patterns we saw and the practices we kept |
| [`phase2.md`](phase2.md) | the Phase II record: Matthias's shared XAI / Pair B interactions plus `[ACTION REQUIRED]` slots for Klaus and Pair A |
| [`preregistration.md`](preregistration.md) | every test with what we expected before running it and what came out. We chose and wrote down every test before the run, some of them from candidates the AI drafted |

Tool: Claude (Anthropic), in chat and as a coding agent with access to the repo and the CP servers (for the entries
logged by Matthias).

Prompts are shortened to what we asked for; each entry also says what we decided.

The reflections on these records are [`../ai_reflection_midpoint.md`](../ai_reflection_midpoint.md) (Phase I) and
[`../ai_reflection_final.md`](../ai_reflection_final.md) (both phases).
