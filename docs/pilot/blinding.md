# How well the blinding held

*Supplement to [where-we-are.md](../where-we-are.md), section 9.1.*

## Short answer

Partly. Labellers were never told which unit was which, and for two of the
three kinds of fake unit they could not tell. But in most of both labelling
passes they had been shown, without anyone intending it, the user's own
messages discussing what kinds of fake unit existed.

## What labellers were meant to see

A labeller is a subagent started by a coordinating session. It was meant to
have only its instructions, the labelling guide, the dossiers for its own
units, and its own label files. The key saying what each unit was, the
scores, and every design document were kept from it, and it was told not to
open them.

## What they were actually given

Found on 21 December by asking a labeller to quote everything in its
starting context. Besides its instructions it had:

- **The user's recent messages to the coordinating session, word for word.**
  Each came under a heading saying it was background copied in when the agent
  was started. Eight messages in that case, including ones that mention fake
  units, untrained channels, random blends and the type-shuffled control.
- **The five most recent commit subjects.** For the first six batches of the
  second pass, one of them named the type-shuffled control.
- **The memory index**, which says nothing about the design.

This is behaviour of the app, not of the prompt, and the documentation says
the opposite: that a subagent of this kind "doesn't see your conversation
history". It was already reported upstream
([anthropics/claude-code#118256](https://github.com/anthropics/claude-code/issues/118256),
[#118552](https://github.com/anthropics/claude-code/issues/118552),
[#119180](https://github.com/anthropics/claude-code/issues/119180)).

## When it happens

It depends on the permission mode of the coordinating session. Tested here
with three probe subagents per condition, each asked whether a marker phrase
from the user's latest message was in its context:

| Probe | User's messages, auto mode on | User's messages, auto mode off | Commit subjects (off) | Memory index (off) |
|---|---|---|---|---|
| General-purpose, default model | yes | no | yes | yes |
| General-purpose, Haiku | yes | no | yes | yes |
| Explore | yes | no | no | no |

How many messages are forwarded varies: one in these probes, eight for a
labeller started deep in a long session. One upstream report says messages
typed while an agent is running also reach it. That was not tested here.

## Which labels were made under which conditions

| Labelling | Units | Labeller model | User's messages forwarded |
|---|---|---|---|
| Pilot | 98 | Opus 5.5 | yes |
| Second pass, batches 1 to 21 | 168 | Opus 5.5 | yes |
| Second pass, batches 22 to 24 | 24 | Opus 5.6 | no; each labeller confirmed it |

The record for each unit is in `data/labels/run2-key/labellers.json` and
`data/labels/pilot-key/labellers.json`.

## How much it mattered

What labellers could have learned is *what kinds* of control existed. They
could not have learned which unit was which. The guide already told them
some units were controls.

Guesses in the second pass, all 192 units:

| Kind of unit | Labelled | Got no rule | Guessed a control | Guessed the right model |
|---|---|---|---|---|
| Real channel | 48 | 0 | 1 | 23 |
| Random blend | 48 | 0 | 2 | 26 |
| Untrained channel | 48 | 0 | 2 | 24 |
| Type-shuffled | 48 | 48 | 47 | 24 |

- **Random blends and untrained channels were not spotted**, even by
  labellers who knew such things existed: 4 of 96 guessed controls. Model
  guesses are at chance (97 of 192).
- **Type-shuffled units were spotted almost every time**, but each labeller
  gave a measured reason: within a node type nothing correlated with the unit
  above about 0.03, and no candidate rule added anything. The six labelled
  blind were handled the same way: no rule, all guessed controls. So knowing
  the control existed is not what produced the result.
- **The scores are less exposed than the guesses.** Fit and precision are
  computed from the rule on nodes the labeller never saw.

In the pilot, guesses were at chance for the model (49 of 98) and no unit
was guessed a control.

## Other ways a unit could be identified

- **Row counts in the dossier.** Found and fixed during the pilot. Dossiers
  for duplicates shown the other half of the nodes printed different node
  counts from their neighbours. Counts of graph facts are now taken over
  every node.
- **Fingerprints of shuffling.** A type-shuffled unit can show several nodes
  with exactly the same value, or a hard floor shared by about 1% of nodes.
  Two labellers noticed. This cannot be hidden without changing the control.
- **A shared labels directory.** Labellers can see the names of each other's
  label files. None reported opening one.

## What to do for the next pass

- Start labellers only while the coordinating session is out of auto mode.
- Keep commit subjects neutral while labelling runs.
- Have every labeller end its report by saying whether any user messages
  were in its starting context, and what commit subjects it was shown. The
  last three batches did this.
- Out of auto mode, a labeller's shell commands need approval. One project
  rule allowing `uv run label-tool` commands is enough for labelling.
