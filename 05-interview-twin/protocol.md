# Interview protocol — v0 skeleton (45–60 min, 10 blocks)

Adapted in spirit from the American Voices Project semi-structured protocol
(the 1,000-people paper's source). Each block: one anchor question, a time
budget, and license for ONE adaptive follow-up per answer before moving on.
Fill in exact wording during Phase 0 piloting; keep anchors open-ended
("tell me about...") not survey-shaped.

RULE (leakage guard): no block may contain a battery item or a close
paraphrase of one. After finalising, run the embedding-similarity sweep
against the item bank (analysis.py::leakage_check).

| # | Block | Budget | Anchor (draft) |
|---|-------|--------|----------------|
| 1 | Life story | 8 min | "Tell me the story of your life — childhood, education, family, major turns." |
| 2 | Place & roots | 4 min | "Tell me about where you grew up and where you live now — how do they compare?" |
| 3 | Work | 6 min | "Walk me through your working life — how you got here, what a good day looks like." |
| 4 | Relationships | 6 min | "Who are the important people in your life? How do those relationships work?" |
| 5 | Money | 4 min | "How do you think about money — spending, saving, what it's for?" |
| 6 | Health & habits | 4 min | "Tell me about your health and the habits you keep — or break." |
| 7 | Beliefs & values | 6 min | "What do you believe in — principles, faith, things you'd never compromise on?" |
| 8 | Society & politics | 6 min | "How do you see the direction the country is going? What worries or encourages you?" |
| 9 | Culture & leisure | 4 min | "What do you do with your free time? What are you into that others might not guess?" |
| 10 | Self-portrait | 4 min | "How would the people closest to you describe you? Where would they be wrong?" |

Interviewer behaviour spec (goes into the system prompt, interviewer.py):
- one adaptive follow-up per answer, chosen for idiographic detail
  (specifics, stories, contradictions) — not survey-style probing
- move on when the block budget is spent, even mid-thread; never circle back
- warm, neutral, curious; never state own views; never evaluate answers
- track elapsed time per block; close with "anything important we missed?"
